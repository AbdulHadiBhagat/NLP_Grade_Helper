"""Compare graders against human scores.

    python -m antigravity.evaluate
    python -m antigravity.evaluate --questions q.json --answers a.csv --show-errors

Each baseline grades a question with a threshold tuned on the *other*
questions, so no answer influences the threshold used to grade it. The NLI
grader uses a fixed threshold of 0.5.
"""

import argparse
from collections.abc import Sequence
from pathlib import Path
from statistics import correlation, fmean

from .baselines import (
    Similarity,
    best_matches,
    embedding_similarity,
    grade,
    tfidf_similarity,
)
from .grader import NLI_MODEL, cross_encoder_nli, grade_answer
from .loader import load_answers, load_questions
from .models import Answer, GradeResult, Question, Verdict

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
THRESHOLDS = [step / 100 for step in range(5, 100, 5)]


def cross_validated_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    similarity: Similarity,
) -> list[GradeResult]:
    """Grade every answer, leaving its question out of threshold tuning."""
    if any(a.human_score is None for a in answers):
        raise ValueError("evaluation needs a human_score on every answer")
    if len({a.question_id for a in answers}) < 2:
        raise ValueError("evaluation needs answers to at least two questions")
    matches = [best_matches(questions[a.question_id], a, similarity) for a in answers]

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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", default=SAMPLE / "questions.json")
    parser.add_argument("--answers", default=SAMPLE / "answers.csv")
    parser.add_argument("--nli-model", default=NLI_MODEL)
    parser.add_argument("--show-errors", action="store_true")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    answers = load_answers(args.answers, questions)
    graded = {
        "tf-idf": cross_validated_grades(questions, answers, tfidf_similarity)
    }
    try:
        embedding = embedding_similarity()
        nli = cross_encoder_nli(args.nli_model)
    except ImportError as error:
        print(f"embedding and nli graders skipped: {error}")
    else:
        graded["embedding"] = cross_validated_grades(questions, answers, embedding)
        graded["nli"] = [
            grade_answer(questions[a.question_id], a, embedding, nli) for a in answers
        ]

    print(f"{len(answers)} answers, {len(questions)} questions")
    print(
        f"{'grader':<10} {'MAE':>6} {'Pearson':>8} {'QWK':>6} "
        f"{'verdicts correct':>17} {'contradicted accepted':>22}"
    )
    for name, results in graded.items():
        m = metrics(answers, results)
        pearson = "n/a" if m["pearson"] is None else f"{m['pearson']:.2f}"
        print(
            f"{name:<10} {m['mae']:>6.2f} {pearson:>8} {m['qwk']:>6.2f} "
            f"{m['verdicts_correct']:>17} {m['contradicted_accepted']:>22}"
        )
    if args.show_errors and "nli" in graded:
        print("nli errors:")
        print_errors(answers, graded["nli"])


if __name__ == "__main__":
    main()
