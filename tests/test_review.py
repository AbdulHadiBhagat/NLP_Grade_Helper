import unittest

from nlp_grade_helper.models import Answer, ConceptResult, GradeResult, Verdict
from nlp_grade_helper.review import (
    CLEAR,
    LOW,
    MISMATCH,
    UNRELATED,
    fit_confidence,
    group,
    is_close,
    with_review,
)

CONFIDENCE = {UNRELATED: 0.9, LOW: 0.6, MISMATCH: 0.7, CLEAR: 0.9}


def result(score, verdict=Verdict.PRESENT):
    return GradeResult("q", "s", score, 5, (ConceptResult("c1", verdict),), 0, True)


def answer(human_score):
    return Answer("q", "s", "text", human_score=human_score)


class ReviewTests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(group(result(4), False), CLEAR)
        self.assertEqual(group(result(3.5), False), CLEAR)
        self.assertEqual(group(result(3.4), False), LOW)
        self.assertEqual(group(result(4, Verdict.MISSING), False), MISMATCH)
        self.assertEqual(group(result(4, Verdict.CONTRADICTED), False), MISMATCH)
        self.assertEqual(group(result(0), True), UNRELATED)

    def test_exactly_one_mark_away_is_close(self):
        self.assertTrue(is_close(answer(3), result(4)))
        self.assertTrue(is_close(answer(4.2), result(3.2)))
        self.assertFalse(is_close(answer(2.5), result(4)))

    def test_confidence_is_the_smoothed_share_of_close_marks(self):
        humans = (4, 4, 4, 1)
        fitted = fit_confidence(
            [answer(h) for h in humans], [result(4)] * 4, [False] * 4
        )
        self.assertEqual(fitted[CLEAR], round(4 / 6, 3))
        self.assertEqual(fitted[LOW], 0.5)  # no data

    def test_flag_gives_the_reason(self):
        flagged = with_review(result(2), False, CONFIDENCE)
        self.assertEqual(
            (flagged.needs_review, flagged.review_reason, flagged.confidence),
            (True, LOW, 0.6),
        )
        clear = with_review(result(5), False, CONFIDENCE)
        self.assertEqual((clear.needs_review, clear.review_reason), (False, ""))
        self.assertEqual(clear.score, 5)

    def test_teacher_can_review_fewer_but_never_skips_unrelated(self):
        self.assertFalse(with_review(result(2), False, CONFIDENCE, 0.5).needs_review)
        self.assertTrue(with_review(result(0), True, CONFIDENCE, 0.5).needs_review)


if __name__ == "__main__":
    unittest.main()
