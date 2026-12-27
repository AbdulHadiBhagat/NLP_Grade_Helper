"""Compare graders against human scores.

    python -m antigravity.evaluate
    python -m antigravity.evaluate --questions q.json --answers a.csv --details

With --save-evidence the model outputs are written to a file, and --evidence
reads them back, so graders can be compared without running the models.

Anything tuned (thresholds, calibration) is tuned on the *other* questions, so
no answer influences how its own question is graded.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from statistics import correlation, fmean, median

from .baselines import (
    Similarity,
    best_matches,
    embedding_similarity,
    grade,
    tfidf_similarity,
)
from .combined import combined_grade, features, fit, is_unrelated
from .evidence import Evidence, collect, load, save
from .grader import NLI_MODEL, cross_encoder_nli, strict_grade
from .loader import load_answers, load_questions
from .models import Answer, GradeResult, Question, Verdict

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
THRESHOLDS = [step / 100 for step in range(5, 100, 5)]


def check_answers(answers: Sequence[Answer]) -> None:
    if any(a.human_score is None for a in answers):
        raise ValueError("evaluation needs a human_score on every answer")
    if len({a.question_id for a in answers}) < 2:
        raise ValueError("evaluation needs answers to at least two questions")


def cross_validated_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    similarity: Similarity,
) -> list[GradeResult]:
    """Grade by similarity, leaving each question out of threshold tuning."""
    matches = [best_matches(questions[a.question_id], a, similarity) for a in answers]
    return threshold_grades(questions, answers, matches)


def threshold_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    matches: Sequence[Sequence[tuple[float, str]]],
) -> list[GradeResult]:
    check_answers(answers)

    def run(index: int, threshold: float) -> GradeResult:
        answer = answers[index]
        return grade(questions[answer.question_id], answer, matches[index], threshold)

    def error(index: int, threshold: float) -> float:
        result = run(index, threshold)
        return abs(result.score - answers[index].human_score) / result.max_score

    thresholds = {}
    for held_out in {a.question_id for a in answers}:
        train = [i for i, a in enumerate(answers) if a.question_id != held_out]
        thresholds[held_out] = min(
            THRESHOLDS, key=lambda t: sum(error(i, t) for i in train)
        )
    return [run(i, thresholds[a.question_id]) for i, a in enumerate(answers)]


def combined_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    evidence: Sequence[Evidence],
    use_models: bool,
) -> list[GradeResult]:
    """Partial-credit grades, leaving each question out of calibration."""
    check_answers(answers)
    rows = [
        features(questions[a.question_id], e, use_models)
        for a, e in zip(answers, evidence)
    ]
    calibrations = {}
    for held_out in {a.question_id for a in answers}:
        # Unrelated answers always get zero, so they must not lower the base.
        train = [
            i
            for i, a in enumerate(answers)
            if a.question_id != held_out and not is_unrelated(evidence[i], use_models)
        ]
        calibrations[held_out] = fit(
            [rows[i] for i in train],
            [
                answers[i].human_score / questions[answers[i].question_id].max_score
                for i in train
            ],
        )
    return [
        combined_grade(
            questions[a.question_id], a, e, calibrations[a.question_id], use_models
        )
        for a, e in zip(answers, evidence)
    ]


def constant_grades(
    questions: dict[str, Question], answers: Sequence[Answer]
) -> list[GradeResult]:
    """Ignore the answer and give the median mark of the other questions."""
    check_answers(answers)
    results = []
    for answer in answers:
        question = questions[answer.question_id]
        share = median(
            a.human_score / questions[a.question_id].max_score
            for a in answers
            if a.question_id != answer.question_id
        )
        results.append(
            GradeResult(
                question.id, answer.student_id, share * question.max_score,
                question.max_score, (), 0.0, True,
            )
        )
    return results


def metrics(answers: Sequence[Answer], results: Sequence[GradeResult]) -> dict:
    # Scores are divided by the maximum so questions are comparable.
    human = [a.human_score / r.max_score for a, r in zip(answers, results)]
    model = [r.score / r.max_score for r in results]
    varies = len(set(human)) > 1 and len(set(model)) > 1

    contradicted = accepted = labelled = correct = 0
    for answer, result in zip(answers, results):
        for concept in result.concepts:
            label = answer.concept_labels.get(concept.concept_id)
            if label is None:
                continue
            labelled += 1
            correct += concept.verdict is label
            if label is Verdict.CONTRADICTED:
                contradicted += 1
                accepted += concept.verdict is Verdict.PRESENT

    return {
        "verdicts_correct": f"{correct}/{labelled}",
        "mae": fmean(abs(h - m) for h, m in zip(human, model)),
        "pearson": correlation(human, model) if varies else None,
        # Quadratic weighted kappa over five equal score bands.
        "qwk": quadratic_kappa(
            [round(h * 4) for h in human], [round(m * 4) for m in model]
        ),
        "contradicted_accepted": f"{accepted}/{contradicted}",
    }


def quadratic_kappa(first: Sequence[int], second: Sequence[int]) -> float:
    """Cohen's kappa with quadratic weights for two lists of integer ratings."""
    observed = sum((a - b) ** 2 for a, b in zip(first, second))
    expected = sum((a - b) ** 2 for a in first for b in second) / len(first)
    # No expected disagreement means both gave every answer the same rating.
    return 1 - observed / expected if expected else 1.0


def print_errors(answers: Sequence[Answer], results: Sequence[GradeResult]) -> None:
    """List every concept verdict that differs from its label."""
    for answer, result in zip(answers, results):
        for concept in result.concepts:
            label = answer.concept_labels.get(concept.concept_id)
            if label is not None and label is not concept.verdict:
                print(
                    f"  {answer.question_id} {answer.student_id} {concept.concept_id}: "
                    f"expected {label.value}, got {concept.verdict.value}"
                )


def print_details(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    graded: dict[str, Sequence[GradeResult]],
) -> None:
    """Average share of marks per question, human and by grader."""
    print("\naverage share of marks per question:")
    print(f"{'question':<9} {'human':>6} " + " ".join(f"{n:>13}" for n in graded))
    for question_id, question in questions.items():
        rows = [i for i, a in enumerate(answers) if a.question_id == question_id]
        if not rows:
            continue
        human = fmean(answers[i].human_score for i in rows) / question.max_score
        shares = [
            fmean(results[i].score for i in rows) / question.max_score
            for results in graded.values()
        ]
        print(f"{question_id:<9} {human:>6.2f} " + " ".join(f"{s:>13.2f}" for s in shares))


def gather(questions, answers, args) -> list[Evidence]:
    if args.evidence:
        return load(args.evidence, questions, answers)
    try:
        similarity, nli = embedding_similarity(), cross_encoder_nli(args.nli_model)
    except ImportError as error:
        print(f"model graders skipped: {error}")
        similarity = nli = None
    evidence = [
        collect(questions[a.question_id], a, similarity, nli) for a in answers
    ]
    if args.save_evidence:
        if nli is None:
            raise SystemExit("no evidence saved: the models could not be loaded")
        save(args.save_evidence, questions, answers, evidence, args.nli_model)
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=SAMPLE / "questions.json")
    parser.add_argument("--answers", default=SAMPLE / "answers.csv")
    parser.add_argument("--nli-model", default=NLI_MODEL)
    parser.add_argument("--save-evidence", metavar="FILE")
    parser.add_argument("--evidence", metavar="FILE", help="use saved model outputs")
    parser.add_argument("--show-errors", action="store_true")
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    answers = load_answers(args.answers, questions)
    evidence = gather(questions, answers, args)

    graded = {
        "constant": constant_grades(questions, answers),
        "tf-idf": cross_validated_grades(questions, answers, tfidf_similarity),
        "words": combined_grades(questions, answers, evidence, use_models=False),
    }
    if evidence[0].nli is not None:
        graded["embedding"] = threshold_grades(
            questions, answers, [e.similarity for e in evidence]
        )
        for name, field in (("nli", "nli_plain"), ("nli+question", "nli")):
            graded[name] = [
                strict_grade(questions[a.question_id], a, getattr(e, field))
                for a, e in zip(answers, evidence)
            ]
        graded["combined"] = combined_grades(
            questions, answers, evidence, use_models=True
        )

    print(f"{len(answers)} answers, {len(questions)} questions")
    print(
        f"{'grader':<13} {'MAE':>6} {'Pearson':>8} {'QWK':>6} "
        f"{'verdicts correct':>17} {'contradicted accepted':>22}"
    )
    for name, results in graded.items():
        m = metrics(answers, results)
        pearson = "n/a" if m["pearson"] is None else f"{m['pearson']:.2f}"
        print(
            f"{name:<13} {m['mae']:>6.3f} {pearson:>8} {m['qwk']:>6.2f} "
            f"{m['verdicts_correct']:>17} {m['contradicted_accepted']:>22}"
        )
    if args.details:
        print_details(questions, answers, graded)
    if args.show_errors and "nli+question" in graded:
        print("nli+question errors:")
        print_errors(answers, graded["nli+question"])


if __name__ == "__main__":
    main()
