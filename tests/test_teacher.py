"""The teacher's decisions, and the dashboard itself if Streamlit is installed."""

import csv
import importlib.util
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from nlp_grade_helper import teacher
from nlp_grade_helper.combined import Calibration
from nlp_grade_helper.evaluate import Settings
from nlp_grade_helper.evidence import collect, save
from nlp_grade_helper.grader import NliScore
from nlp_grade_helper.loader import load_answers, load_questions
from nlp_grade_helper.review import CLEAR, LOW, MISMATCH, UNRELATED

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = [
    {
        "id": "q1",
        "text": "Which operation adds to a stack?",
        "model_answer": "push",
        "concepts": [{"id": "c1", "text": "Push adds an element.", "weight": 5}],
    }
]
ANSWERS = "question_id,student_id,answer,human_score\nq1,s1,push,1.25\nq1,s2,pop an element,1.25\n"


def similarity(left, right):
    return [[0.9 if "push" in b.lower() else 0.5 for b in right] for _ in left]


def nli(pairs):
    return [NliScore(0.9 if "push" in p.lower() else 0.0, 0.0) for p, _ in pairs]


class TeacherTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.decisions = self.folder / "new" / "decisions.json"
        self.files = {
            name: self.folder / file
            for name, file in (
                ("questions", "q.json"),
                ("answers", "a.csv"),
                ("evidence", "e.json"),
                ("settings", "s.json"),
                ("bank", "b.json"),
            )
        }
        self.files["questions"].write_text(json.dumps({"questions": QUESTIONS}), encoding="utf-8")
        self.files["answers"].write_text(ANSWERS, encoding="utf-8")
        questions = load_questions(self.files["questions"])
        answers = load_answers(self.files["answers"], questions)
        evidence = [collect(questions["q1"], a, similarity, nli) for a in answers]
        save(self.files["evidence"], questions, answers, evidence, "model")
        calibration = Calibration(0.2, (0.0, 0.0, 0.0, 0.8))
        confidence = {UNRELATED: 0.4, LOW: 0.6, MISMATCH: 0.7, CLEAR: 0.9}
        Settings("model", 0.8, 0.5, 0.5, calibration, calibration, confidence).save(
            self.files["settings"]
        )
        wording = {
            "concept": "Push adds an element.",
            "covered": "Well done, you explained that push adds an element.",
            "check": "Check whether your answer says that push adds an element.",
        }
        self.files["bank"].write_text(json.dumps({"q1": {"c1": wording}}), encoding="utf-8")
        self.items = teacher.load_items(*self.files.values())

    def exported(self):
        saved = teacher.current(self.items, teacher.load_decisions(self.decisions))
        text = teacher.export_csv(self.items, saved).decode("utf-8-sig")
        return {row["student_id"]: row for row in csv.DictReader(io.StringIO(text))}

    def test_flagged_first_and_human_marks_are_dropped(self):
        self.assertEqual([i.answer.student_id for i in self.items], ["s2", "s1"])
        self.assertEqual({i.answer.human_score for i in self.items}, {None})

    def test_export_before_and_after_review(self):
        before = self.exported()
        self.assertEqual(
            (before["s2"]["status"], before["s2"]["final_score"], before["s2"]["feedback"]),
            (teacher.WAITING, "", ""),
        )
        self.assertEqual(before["s1"]["status"], teacher.NOT_CHECKED)
        self.assertIn("Estimated score: 4.5", before["s1"]["feedback"])

        flagged = self.items[0]
        teacher.save_decision(self.decisions, flagged, 2.0, "Read about é.")
        after = self.exported()["s2"]
        self.assertEqual((after["status"], after["final_score"]), (teacher.CORRECTED, "2.0"))
        self.assertEqual(after["feedback"], "Score: 2 out of 5\n\nRead about é.")
        self.assertEqual(float(after["grader_score"]), flagged.result.score)

        teacher.save_decision(self.decisions, flagged, flagged.suggested, "Fine.")
        self.assertEqual(self.exported()["s2"]["status"], teacher.ACCEPTED)
        teacher.remove_decision(self.decisions, flagged)
        self.assertEqual(self.exported()["s2"]["status"], teacher.WAITING)

    def test_impossible_mark_is_refused(self):
        with self.assertRaises(ValueError):
            teacher.save_decision(self.decisions, self.items[0], 6, "")
        self.assertFalse(self.decisions.exists())

    def test_decision_is_not_used_after_the_answer_changes(self):
        item = self.items[0]
        teacher.save_decision(self.decisions, item, 2, "")
        changed = replace(item, answer=replace(item.answer, text="push"))
        self.assertEqual(teacher.current([changed], teacher.load_decisions(self.decisions)), {})

    @unittest.skipUnless(importlib.util.find_spec("streamlit"), "needs Streamlit")
    def test_dashboard_saves_corrects_and_undoes(self):
        from streamlit.testing.v1 import AppTest

        argv = ["dashboard.py", "--decisions", str(self.decisions)]
        for name, path in self.files.items():
            argv += [f"--{name}", str(path)]

        def button(label):
            return next(b for b in app.button if b.label == label)

        with patch("sys.argv", argv):
            app = AppTest.from_file(str(ROOT / "dashboard.py"), default_timeout=30).run()
            self.assertFalse(app.exception)
            shown = " ".join(str(e.value) for e in app.text)
            self.assertIn("pop an element", shown)
            self.assertNotIn("1.25", shown)  # the human mark

            app.number_input[0].set_value(2.0)
            button("Save").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(teacher.load_decisions(self.decisions)["q1/s2"].score, 2.0)
            self.assertTrue(any("No answers match" in i.value for i in app.info))

            app.selectbox[0].set_value("Reviewed").run()
            self.assertEqual(app.number_input[0].value, 2.0)
            button("Undo my decision").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(teacher.load_decisions(self.decisions), {})


if __name__ == "__main__":
    unittest.main()
