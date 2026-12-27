"""Settings tuned on one set must be applied unchanged to another."""

import tempfile
import unittest
from pathlib import Path

from nlp_grade_helper.baselines import best_matches, tfidf_similarity
from nlp_grade_helper.evaluate import Settings, combined_grades, constant_grades
from nlp_grade_helper.evidence import collect
from nlp_grade_helper.grader import NliScore
from nlp_grade_helper.models import Answer, Concept, Question

QUESTIONS = {
    q: Question(q, "Which?", word, (Concept("c1", word, 5),))
    for q, word in (("q1", "push"), ("q2", "queue"))
}


def answers(*scores):
    rows = [("q1", "push"), ("q1", "which"), ("q2", "queue"), ("q2", "which")]
    return [
        Answer(q, f"s{n}", text, human_score=score)
        for n, ((q, text), score) in enumerate(zip(rows, scores, strict=True))
    ]


def similarity(left, right):
    return [[0.9 if a == b else 0.1 for b in right] for a in left]


def evidence(items):
    def nli(pairs):
        return [NliScore(0.9 if p.endswith(h) else 0.1, 0.0) for p, h in pairs]

    return [collect(QUESTIONS[a.question_id], a, similarity, nli) for a in items]


class SettingsTests(unittest.TestCase):
    def setUp(self):
        dev = answers(5, 1, 4, 2)
        tfidf = [best_matches(QUESTIONS[a.question_id], a, tfidf_similarity) for a in dev]
        self.settings = Settings.tune(QUESTIONS, dev, evidence(dev), tfidf, "model")

    def test_file_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "settings.json"
            self.settings.save(path)
            self.assertEqual(Settings.load(path), self.settings)

    def test_test_marks_do_not_change_saved_settings_grades(self):
        def scores(marks):
            items = answers(*marks)
            graded = combined_grades(
                QUESTIONS, items, evidence(items), True, self.settings.combined
            )
            graded += constant_grades(QUESTIONS, items, self.settings.median)
            return [g.score for g in graded]

        self.assertEqual(scores((0, 0, 0, 0)), scores((5, 5, 5, 5)))


if __name__ == "__main__":
    unittest.main()
