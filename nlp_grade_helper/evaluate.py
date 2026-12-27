"""Compare graders against human scores.

    python -m nlp_grade_helper.evaluate
    python -m nlp_grade_helper.evaluate --questions q.json --answers a.csv --details

With --save-evidence the model outputs are written to a file, and --evidence
reads them back, so graders can be compared without running the models.

Anything tuned (thresholds, calibration) is tuned on the *other* questions, so
no answer influences how its own question is graded. For the final test,
--save-settings tunes everything on dev once, and --settings applies that file
to the test answers unchanged.
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import correlation, fmean, median

from .baselines import (
    Similarity,
    best_matches,
    embedding_similarity,
    grade,
    tfidf_similarity,
)
from .combined import Calibration, combined_grade, features, fit, is_unrelated
from .evidence import Evidence, collect, load, model_used, save
from .grader import NLI_MODEL, cross_encoder_nli, strict_grade
from .loader import load_answers, load_questions
from .models import Answer, GradeResult, Question, Verdict
from .review import fit_confidence, is_close, with_review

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


def tune_threshold(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    matches: Sequence[Sequence[tuple[float, str]]],
) -> float:
    """The threshold with the lowest total error."""

    def error(threshold: float) -> float:
        total = 0.0
        for answer, match in zip(answers, matches):
            result = grade(questions[answer.question_id], answer, match, threshold)
            total += abs(result.score - answer.human_score) / result.max_score
        return total

    return min(THRESHOLDS, key=error)


def calibrate(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    evidence: Sequence[Evidence],
    use_models: bool,
) -> Calibration:
    # Unrelated answers always get zero, so they must not lower the base.
    pairs = [
        (a, e) for a, e in zip(answers, evidence) if not is_unrelated(e, use_models)
    ]
    return fit(
        [features(questions[a.question_id], e, use_models) for a, e in pairs],
        [a.human_score / questions[a.question_id].max_score for a, _ in pairs],
    )


def median_share(
    questions: dict[str, Question], answers: Sequence[Answer]
) -> float:
    return median(a.human_score / questions[a.question_id].max_score for a in answers)


def _per_question(answers: Sequence[Answer], fixed, tune) -> dict:
    """The fixed setting, or one tuned without each question in turn."""
    check_answers(answers)
    return {
        held_out: fixed
        if fixed is not None
        else tune([i for i, a in enumerate(answers) if a.question_id != held_out])
        for held_out in {a.question_id for a in answers}
    }


def threshold_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    matches: Sequence[Sequence[tuple[float, str]]],
    threshold: float | None = None,
) -> list[GradeResult]:
    chosen = _per_question(
        answers,
        threshold,
        lambda rows: tune_threshold(
            questions, [answers[i] for i in rows], [matches[i] for i in rows]
        ),
    )
    return [
        grade(questions[a.question_id], a, m, chosen[a.question_id])
        for a, m in zip(answers, matches)
    ]


def combined_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    evidence: Sequence[Evidence],
    use_models: bool,
    calibration: Calibration | None = None,
) -> list[GradeResult]:
    chosen = _per_question(
        answers,
        calibration,
        lambda rows: calibrate(
            questions,
            [answers[i] for i in rows],
            [evidence[i] for i in rows],
            use_models,
        ),
    )
    return [
        combined_grade(
            questions[a.question_id], a, e, chosen[a.question_id], use_models
        )
        for a, e in zip(answers, evidence)
    ]


def constant_grades(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    share: float | None = None,
) -> list[GradeResult]:
    """Ignore the answer and give everyone the median mark."""
    chosen = _per_question(
        answers, share, lambda rows: median_share(questions, [answers[i] for i in rows])
    )
    return [
        GradeResult(
            question_id=a.question_id,
            student_id=a.student_id,
            score=chosen[a.question_id] * questions[a.question_id].max_score,
            max_score=questions[a.question_id].max_score,
            concepts=(),
            confidence=0.0,
            needs_review=True,
        )
        for a in answers
    ]


def reviewed_grades(
    answers: Sequence[Answer],
    evidence: Sequence[Evidence],
    results: Sequence[GradeResult],
    confidence: dict[str, float] | None = None,
) -> list[GradeResult]:
    """Combined grades with review flags."""
    unrelated = [is_unrelated(e, True) for e in evidence]
    chosen = _per_question(
        answers,
        confidence,
        lambda rows: fit_confidence(
            [answers[i] for i in rows],
            [results[i] for i in rows],
            [unrelated[i] for i in rows],
        ),
    )
    return [
        with_review(r, u, chosen[a.question_id])
        for a, r, u in zip(answers, results, unrelated)
    ]


@dataclass(frozen=True)
class Settings:
    """Everything tuned on dev, saved so it can be applied unchanged to test."""

    nli_model: str
    median: float
    tfidf_threshold: float
    embedding_threshold: float
    words: Calibration
    combined: Calibration
    confidence: dict[str, float]  # by reason for review

    @classmethod
    def tune(cls, questions, answers, evidence, tfidf, model: str) -> "Settings":
        check_answers(answers)
        return cls(
            nli_model=model,
            median=median_share(questions, answers),
            tfidf_threshold=tune_threshold(questions, answers, tfidf),
            embedding_threshold=tune_threshold(
                questions, answers, [e.similarity for e in evidence]
            ),
            words=calibrate(questions, answers, evidence, False),
            combined=calibrate(questions, answers, evidence, True),
            confidence=fit_confidence(
                answers,
                combined_grades(questions, answers, evidence, True),
                [is_unrelated(e, True) for e in evidence],
            ),
        )

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), indent=2) + "\n"
        Path(path).write_text(text, encoding="utf-8")

    @classmethod
    def load(cls, path) -> "Settings":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        for name in ("words", "combined"):
            item = data[name]
            data[name] = Calibration(item["base"], tuple(item["weights"]))
        return cls(**data)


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


def print_review(answers: Sequence[Answer], results: Sequence[GradeResult]) -> None:
    """How well the review flags find marks far from the human mark."""

    def line(name, rows):
        if rows:
            close = fmean(is_close(a, r) for a, r in rows)
            stated = fmean(r.confidence for _, r in rows)
            m = fmean(abs(r.score - a.human_score) / r.max_score for a, r in rows)
            print(f"{name:<38} {len(rows):>7} {stated:>10.2f} {close:>13.2f} {m:>6.3f}")

    pairs = list(zip(answers, results))
    flagged = [(a, r) for a, r in pairs if r.needs_review]
    print("\nreview flags (combined):")
    print(f"{'':<38} {'answers':>7} {'confidence':>10} {'within 1 of 5':>13} {'MAE':>6}")
    for reason in sorted({r.review_reason for _, r in flagged}):
        line(reason, [(a, r) for a, r in flagged if r.review_reason == reason])
    line("all flagged", flagged)
    line("not flagged", [(a, r) for a, r in pairs if not r.needs_review])
    wrong = sum(not is_close(a, r) for a, r in pairs)
    caught = sum(not is_close(a, r) for a, r in flagged)
    print(
        f"{len(flagged)} of {len(pairs)} answers flagged, "
        f"with {caught} of the {wrong} marks that are further off"
    )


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
    parser.add_argument("--save-settings", metavar="FILE", help="tune on these answers")
    parser.add_argument("--settings", metavar="FILE", help="apply saved settings")
    args = parser.parse_args()
    if args.save_settings and args.settings:
        parser.error("use either --save-settings or --settings")

    questions = load_questions(args.questions)
    answers = load_answers(args.answers, questions)
    evidence = gather(questions, answers, args)

    has_models = evidence[0].nli is not None
    model = model_used(args.evidence) if args.evidence else args.nli_model
    tfidf = [best_matches(questions[a.question_id], a, tfidf_similarity) for a in answers]

    settings = Settings.load(args.settings) if args.settings else None
    if settings and has_models and settings.nli_model != model:
        raise SystemExit(f"settings are for {settings.nli_model}, not {model}")
    if args.save_settings:
        if not has_models:
            raise SystemExit("no settings saved: they need the model outputs")
        Settings.tune(questions, answers, evidence, tfidf, model).save(args.save_settings)

    def saved(name):
        return getattr(settings, name) if settings else None

    graded = {
        "constant": constant_grades(questions, answers, saved("median")),
        "tf-idf": threshold_grades(questions, answers, tfidf, saved("tfidf_threshold")),
        "words": combined_grades(questions, answers, evidence, False, saved("words")),
    }
    if has_models:
        graded["embedding"] = threshold_grades(
            questions,
            answers,
            [e.similarity for e in evidence],
            saved("embedding_threshold"),
        )
        for name, field in (("nli", "nli_plain"), ("nli+question", "nli")):
            graded[name] = [
                strict_grade(questions[a.question_id], a, getattr(e, field))
                for a, e in zip(answers, evidence)
            ]
        graded["combined"] = combined_grades(
            questions, answers, evidence, True, saved("combined")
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
    if has_models:
        print_review(
            answers,
            reviewed_grades(answers, evidence, graded["combined"], saved("confidence")),
        )
    if args.details:
        print_details(questions, answers, graded)
    if args.show_errors and "nli+question" in graded:
        print("nli+question errors:")
        print_errors(answers, graded["nli+question"])


if __name__ == "__main__":
    main()
