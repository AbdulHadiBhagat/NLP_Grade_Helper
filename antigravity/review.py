"""Decides which marks a teacher should check, and says why.

Each graded answer falls into one group. Its confidence is the share of answers
in that group that were within TOLERANCE of the human mark on the tuning data,
so 0.9 means "about 9 in 10 marks like this one were close".

`contradicted` verdicts and how unsure the NLI model was are not used: on dev
they said little about whether the mark was right.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace

from .models import Answer, GradeResult, Verdict

TOLERANCE = 0.2  # share of full marks: 1 mark out of 5
LOW_SCORE = 0.7  # chosen on dev
REVIEW_BELOW = 0.8

UNRELATED = "no clear link to the question"
LOW = "low score"
MISMATCH = "good score but no rubric point found"
CLEAR = ""
GROUPS = (UNRELATED, LOW, MISMATCH, CLEAR)


def group(result: GradeResult, unrelated: bool) -> str:
    """The reason to review the mark, or CLEAR."""
    if unrelated:
        return UNRELATED
    if result.score / result.max_score < LOW_SCORE:
        return LOW
    if all(c.verdict is not Verdict.PRESENT for c in result.concepts):
        return MISMATCH
    return CLEAR


def is_close(answer: Answer, result: GradeResult) -> bool:
    error = abs(result.score - answer.human_score) / result.max_score
    return error <= TOLERANCE + 1e-9


def fit_confidence(
    answers: Sequence[Answer],
    results: Sequence[GradeResult],
    unrelated: Sequence[bool],
) -> dict[str, float]:
    """Confidence per group.

    The results must come from settings tuned on other questions, or the
    confidence will be too high. One imaginary close and one imaginary wrong
    mark per group keep small groups away from 0 and 1.
    """
    close = dict.fromkeys(GROUPS, 1)
    total = dict.fromkeys(GROUPS, 2)
    for answer, result, flag in zip(answers, results, unrelated, strict=True):
        name = group(result, flag)
        close[name] += is_close(answer, result)
        total[name] += 1
    return {name: round(close[name] / total[name], 3) for name in GROUPS}


def with_review(
    result: GradeResult,
    unrelated: bool,
    confidence: Mapping[str, float],
    review_below: float = REVIEW_BELOW,
) -> GradeResult:
    name = group(result, unrelated)
    # An answer the grader could not read as a reply always goes to a teacher.
    needs_review = unrelated or confidence[name] < review_below
    return replace(
        result,
        confidence=confidence[name],
        needs_review=needs_review,
        review_reason=name if needs_review else "",
    )
