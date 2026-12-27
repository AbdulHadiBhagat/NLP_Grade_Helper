import tempfile
import unittest
from pathlib import Path

from nlp_grade_helper.loader import DataError, load_answers, load_questions
from nlp_grade_helper.models import Verdict

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample"
HEADER = "question_id,student_id,answer,human_score,concept_labels\n"


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.questions = load_questions(SAMPLE / "questions.json")

    def load_csv(self, text, encoding="utf-8"):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "answers.csv"
            path.write_text(text, encoding=encoding)
            return load_answers(path, self.questions)

    def test_sample_data_loads(self):
        answers = load_answers(SAMPLE / "answers.csv", self.questions)
        self.assertEqual(len(self.questions), 3)
        self.assertEqual(len(answers), 12)
        self.assertEqual(self.questions["q1"].max_score, 5)

    def test_sample_scores_match_concept_labels(self):
        for answer in load_answers(SAMPLE / "answers.csv", self.questions):
            expected = sum(
                c.weight
                for c in self.questions[answer.question_id].concepts
                if answer.concept_labels[c.id] is Verdict.PRESENT
            )
            self.assertEqual(answer.human_score, expected, answer)

    def test_score_and_labels_are_optional(self):
        [answer] = self.load_csv("question_id,student_id,answer\nq1,s1,hello\n")
        self.assertIsNone(answer.human_score)
        self.assertEqual(answer.concept_labels, {})

    def test_excel_byte_order_mark_is_accepted(self):
        [answer] = self.load_csv(HEADER + "q1,s1,hello,,\n", encoding="utf-8-sig")
        self.assertEqual(answer.question_id, "q1")

    def test_bad_rows_are_rejected(self):
        cases = {
            "unknown question": "q9,s1,x,,\n",
            "duplicate answer": "q1,s1,x,,\nq1,s1,y,,\n",
            "score too high": "q1,s1,x,6,\n",
            "score not a number": "q1,s1,x,abc,\n",
            "unknown concept": "q1,s1,x,,c9=present\n",
            "unknown verdict": "q1,s1,x,,c1=maybe\n",
        }
        for name, rows in cases.items():
            with self.subTest(name), self.assertRaises(DataError):
                self.load_csv(HEADER + rows)

    def test_missing_column_is_rejected(self):
        with self.assertRaises(DataError):
            self.load_csv("question_id,answer\nq1,x\n")


if __name__ == "__main__":
    unittest.main()
