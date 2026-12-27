import unittest

from nlp_grade_helper.labels import choose, rows, unused
from nlp_grade_helper.models import Answer, Concept, Question


def answers(count):
    return [
        Answer("q", f"s{n:02d}", f"text {n}", human_score=n % 6) for n in range(count)
    ]


class LabelSheetTests(unittest.TestCase):
    def test_choice_covers_low_and_high_marks(self):
        scores = sorted(a.human_score for a in choose(answers(24)))
        self.assertEqual(len(scores), 4)
        self.assertLessEqual(scores[0], 1)
        self.assertGreaterEqual(scores[-1], 4)

    def test_blank_and_repeated_answers_are_left_out(self):
        items = [Answer("q", f"s{n}", text, human_score=1) for n, text in
                 enumerate(["push", "Push", "", "pop"])]
        self.assertEqual({a.text.lower() for a in choose(items)}, {"push", "pop"})

    def test_check_sheet_has_different_answers(self):
        items = answers(24)
        first = {a.student_id for a in choose(items)}
        second = {a.student_id for a in choose(unused(items), 2)}
        self.assertEqual((len(second), first & second), (2, set()))

    def test_sheet_is_blank_and_hides_marks(self):
        question = Question("q", "Why?", "", (Concept("c1", "x", 3), Concept("c2", "y", 2)))
        table = rows({"q": question}, answers(24))
        self.assertEqual(len(table), 8)
        self.assertEqual(len({r["id"] for r in table}), 8)
        self.assertEqual({r["label"] + r["second_label"] for r in table}, {""})
        self.assertFalse({"human_score", "verdict"} & set(table[0]))


if __name__ == "__main__":
    unittest.main()
