"""These tests use word overlap or a stand-in, so no model is downloaded."""

import unittest

from nlp_grade_helper.baselines import best_matches, grade, tfidf_similarity
from nlp_grade_helper.evaluate import cross_validated_grades, metrics, quadratic_kappa
from nlp_grade_helper.models import Answer, Concept, Question, Verdict
from nlp_grade_helper.text import split_sentences

QUESTION = Question(
    "q1",
    "question",
    "",
    (Concept("c1", "stacks are last in first out", 2), Concept("c2", "queues differ", 1)),
)


def answer(text, **extra):
    return Answer("q1", "s1", text, **extra)


class BaselineTests(unittest.TestCase):
    def test_split_sentences(self):
        self.assertEqual(split_sentences("One. Two?\nThree"), ["One.", "Two?", "Three"])
        self.assertEqual(split_sentences("  "), [])

    def test_matching_sentence_earns_the_weight(self):
        student = answer("Hello there. Stacks are last in first out.")
        matches = best_matches(QUESTION, student, tfidf_similarity)
        result = grade(QUESTION, student, matches, 0.5)
        self.assertEqual(result.score, 2)
        self.assertEqual(result.concepts[0].evidence, "Stacks are last in first out.")
        self.assertIs(result.concepts[1].verdict, Verdict.MISSING)

    def test_empty_answer_scores_zero_even_at_zero_threshold(self):
        matches = best_matches(QUESTION, answer(""), tfidf_similarity)
        self.assertEqual(grade(QUESTION, answer(""), matches, 0.0).score, 0)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        second = Question("q2", "question", "", (Concept("c1", "x", 1),))
        self.questions = {"q1": QUESTION, "q2": second}
        self.answers = [
            answer("good", human_score=3, concept_labels={"c1": Verdict.CONTRADICTED}),
            Answer("q2", "s1", "bad", human_score=0),
        ]

    @staticmethod
    def similarity(concepts, sentences):
        return [[0.9 if s == "good" else 0.1 for s in sentences] for _ in concepts]

    def test_threshold_comes_from_other_questions(self):
        first, second = cross_validated_grades(
            self.questions, self.answers, self.similarity
        )
        # q1 is graded with q2's threshold (0.15), q2 with q1's (0.05).
        self.assertEqual(first.score, 3)
        self.assertEqual(second.score, 1)

    def test_metrics(self):
        results = cross_validated_grades(self.questions, self.answers, self.similarity)
        values = metrics(self.answers, results)
        self.assertAlmostEqual(values["mae"], 0.5)
        self.assertEqual(values["contradicted_accepted"], "1/1")

    def test_quadratic_kappa(self):
        self.assertEqual(quadratic_kappa([0, 2, 4], [0, 2, 4]), 1)
        self.assertEqual(quadratic_kappa([0, 4], [4, 0]), -1)
        self.assertEqual(quadratic_kappa([0, 4], [2, 2]), 0)

    def test_missing_human_score_is_rejected(self):
        with self.assertRaises(ValueError):
            cross_validated_grades(self.questions, [answer("x")], self.similarity)


if __name__ == "__main__":
    unittest.main()
