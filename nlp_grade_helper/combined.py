"""Partial-credit scoring, calibrated to how human graders mark.

    share of marks = base + sum(weight * feature)

Weights are never negative, so more evidence never lowers a score. The base
reflects that graders give some marks to most real attempts. Answers with no
visible link to the question get zero.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from statistics import fmean

from .evidence import Evidence
from .grader import judge
from .models import Answer, ConceptResult, GradeResult, Question, Verdict


# Below this the embedding model sees no link. Not tuned yet.
RELATED = 0.3


# The NLI model rates loosely worded but correct answers very low. Chosen on 64
# AI-labelled dev concepts with nli-deberta-v3-base. On 31 other concepts it
# agreed with a person on 21; see the README.
PRESENT_AT = 0.01


@dataclass(frozen=True)
class Calibration:
    base: float
    weights: tuple[float, ...]


def is_unrelated(item: Evidence, use_models: bool) -> bool:
    """No shared words and, if the models ran, no link in meaning either."""
    if not item.no_shared_words or not use_models:
        return item.no_shared_words
    closest = max([item.reference_similarity, *(s for s, _ in item.similarity)])
    return closest < RELATED and all(e.support < 0.5 for e in item.nli)


def features(question: Question, item: Evidence, use_models: bool) -> list[float]:
    """Each feature is between 0 and 1."""

    def coverage(values):
        pairs = zip(question.concepts, values, strict=True)
        return sum(c.weight * v for c, v in pairs) / question.max_score

    if not use_models:
        return [coverage(item.overlap), item.reference_overlap]
    # Similar wording earns nothing to the extent the answer contradicts the
    # concept. Concept word overlap added nothing on dev once models were used.
    allowed = [1 - e.against for e in item.nli]
    return [
        item.reference_overlap,
        coverage(max(0.0, s) * a for (s, _), a in zip(item.similarity, allowed)),
        max(0.0, item.reference_similarity),
        coverage(e.support for e in item.nli),
    ]


def fit(
    rows: Sequence[Sequence[float]], targets: Sequence[float], ridge: float = 1.0
) -> Calibration:
    """Least squares with non-negative weights, by coordinate descent."""
    count = len(rows[0])
    weights = [0.0] * count
    base = fmean(targets)
    for _ in range(300):
        for j in range(count):
            residual = [
                t - base - sum(weights[i] * row[i] for i in range(count) if i != j)
                for row, t in zip(rows, targets)
            ]
            numerator = sum(row[j] * r for row, r in zip(rows, residual))
            weights[j] = max(0.0, numerator / (sum(row[j] ** 2 for row in rows) + ridge))
        base = max(
            0.0,
            fmean(
                t - sum(w * x for w, x in zip(weights, row))
                for row, t in zip(rows, targets)
            ),
        )
    return Calibration(base, tuple(weights))


def combined_grade(
    question: Question,
    answer: Answer,
    item: Evidence,
    calibration: Calibration,
    use_models: bool,
) -> GradeResult:
    share = 0.0
    unrelated = is_unrelated(item, use_models)
    if not unrelated:
        values = features(question, item, use_models)
        share = calibration.base + sum(
            w * x for w, x in zip(calibration.weights, values, strict=True)
        )
    if unrelated:
        # NLI can call even "not answered" a contradiction.
        verdicts = [ConceptResult(c.id, Verdict.MISSING) for c in question.concepts]
    elif use_models:
        verdicts = [
            judge(c.id, e, present_at=PRESENT_AT)
            for c, e in zip(question.concepts, item.nli)
        ]
    else:
        verdicts = [
            ConceptResult(c.id, Verdict.PRESENT if o >= 0.5 else Verdict.MISSING)
            for c, o in zip(question.concepts, item.overlap)
        ]
    # review.py sets the confidence and decides who needs review.
    return GradeResult(
        question_id=question.id,
        student_id=answer.student_id,
        score=round(min(1.0, share) * question.max_score, 2),
        max_score=question.max_score,
        concepts=tuple(verdicts),
        confidence=0.0,
        needs_review=True,
    )
