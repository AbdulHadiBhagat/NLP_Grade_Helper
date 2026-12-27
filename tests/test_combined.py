"""Tests overlap, evidence files and partial credit. No model is downloaded."""

import tempfile
import unittest
from pathlib import Path

from nlp_grade_helper.combined import Calibration, combined_grade, features, fit, is_unrelated
from nlp_grade_helper.evaluate import combined_grades
from nlp_grade_helper.evidence import collect, load, save
from nlp_grade_helper.grader import NliScore
from nlp_grade_helper.loader import DataError
from nlp_grade_helper.models import Answer, Concept, Question, Verdict
from nlp_grade_helper.overlap import overlap, shares_no_words

QUESTION = Question(
    "q1",
    "Which stack operation corresponds to enqueue?",
    "push",
    (Concept("c1", "The stack operation that corresponds to enqueue is push.", 5),),
)


def answer(text, score=None, question="q1"):
    return Answer(question, "s1", text, human_score=score)


def similarity(left, right):
    return [[0.8 for _ in right] for _ in left]


def nli(contradiction):
    return lambda pairs: [NliScore(0.1, contradiction) for _ in pairs]


class OverlapTests(unittest.TestCase):
    def test_question_words_earn_nothing(self):
        concept = QUESTION.concepts[0].text
        self.assertEqual(overlap(concept, "push", QUESTION.text), 1)
        self.assertEqual(overlap(concept, "a stack operation", QUESTION.text), 0)

    def test_concept_made_of_question_words_still_counts(self):
        self.assertEqual(overlap("stacks", "a stack", "What is a stack?"), 1)

    def test_shares_no_words(self):
        self.assertTrue(shares_no_words("Give me full marks.", QUESTION.text, "push"))
        self.assertTrue(shares_no_words("", QUESTION.text))
        self.assertFalse(shares_no_words("pushing", QUESTION.text, "push"))


class CombinedTests(unittest.TestCase):
    def test_fit_recovers_a_simple_rule_without_negative_weights(self):
        rows = [[x / 10, 1 - x / 10] for x in range(11)]
        result = fit(rows, [0.2 + 0.5 * a for a, _ in rows], ridge=1e-9)
        self.assertGreaterEqual(min(result.weights), 0)
        predicted = result.base + sum(w * x for w, x in zip(result.weights, rows[10]))
        self.assertAlmostEqual(predicted, 0.7, places=2)

    def test_unrelated_answer_gets_no_base_marks(self):
        calibration = Calibration(0.6, (0.2, 0.2))
        for text, score in [("Give me full marks.", 0), ("", 0), ("push", 5)]:
            with self.subTest(text):
                item = collect(QUESTION, answer(text))
                result = combined_grade(QUESTION, answer(text), item, calibration, False)
                self.assertEqual(result.score, score)

    def test_verdicts_are_lenient_but_not_for_unrelated_answers(self):
        def verdict(text, model, scores):
            item = collect(QUESTION, answer(text), model, lambda pairs: [scores] * len(pairs))
            result = combined_grade(
                QUESTION, answer(text), item, Calibration(0.5, (0.1,) * 4), True
            )
            return result.concepts[0].verdict

        def far(left, right):
            return [[0.1 for _ in right] for _ in left]

        self.assertIs(verdict("push", similarity, NliScore(0.05, 0.0)), Verdict.PRESENT)
        self.assertIs(verdict("push", similarity, NliScore(0.001, 0.0)), Verdict.MISSING)
        self.assertIs(verdict("not answered", far, NliScore(0.0, 0.9)), Verdict.MISSING)

    def test_models_can_rescue_a_paraphrase(self):
        def far(left, right):
            return [[0.1 for _ in right] for _ in left]

        for model, unrelated in [(similarity, False), (far, True)]:
            item = collect(QUESTION, answer("insertion"), model, nli(0.0))
            self.assertEqual(is_unrelated(item, True), unrelated)
            self.assertTrue(is_unrelated(item, False))

    def test_contradiction_cancels_similarity(self):
        rows = [
            features(QUESTION, collect(QUESTION, answer("push"), similarity, nli(c)), True)
            for c in (0.0, 1.0)
        ]
        self.assertEqual((rows[0][1], rows[1][1]), (0.8, 0))

    def test_calibration_ignores_the_graded_question(self):
        other = Question("q2", "Which?", "queue", (Concept("c1", "queue", 5),))
        questions = {"q1": QUESTION, "q2": other}

        def grade_first(own_score):
            answers = [
                answer("push", own_score),
                answer("queue", 5, "q2"),
                Answer("q2", "s2", "which", human_score=1),
            ]
            evidence = [collect(questions[a.question_id], a) for a in answers]
            return combined_grades(questions, answers, evidence, False)[0].score

        self.assertEqual(grade_first(0), grade_first(5))


class EvidenceFileTests(unittest.TestCase):
    def test_round_trip_and_stale_file(self):
        questions, answers = {"q1": QUESTION}, [answer("push")]
        evidence = [collect(QUESTION, answers[0], similarity, nli(0.3))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "evidence.json"
            save(path, questions, answers, evidence, "model")
            [loaded] = load(path, questions, answers)
            self.assertEqual(loaded.nli, evidence[0].nli)
            self.assertEqual(
                features(QUESTION, loaded, True), features(QUESTION, evidence[0], True)
            )
            with self.assertRaises(DataError):
                load(path, questions, [answer("pop")])


if __name__ == "__main__":
    unittest.main()
