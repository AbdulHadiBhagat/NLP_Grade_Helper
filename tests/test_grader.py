"""Tests the decision logic with stand-ins. No model is downloaded."""

import unittest

from nlp_grade_helper.grader import NliScore, nli_evidence, strict_grade
from nlp_grade_helper.models import Answer, Concept, Question, Verdict

QUESTION = Question("q1", "question", "", (Concept("c1", "the concept", 2),))

YES = NliScore(0.9, 0.05)
NO = NliScore(0.05, 0.9)
NEUTRAL = NliScore(0.1, 0.1)


def similarity(concepts, sentences):
    """Sentences containing 'close' rank first."""
    return [[1.0 if "close" in s else 0.0 for s in sentences] for _ in concepts]


def judge(text, scores, **options):
    """Grade text, giving each premise the score listed for it."""

    def nli(pairs):
        return [scores.get(premise, NEUTRAL) for premise, _ in pairs]

    options.setdefault("with_question", False)
    result = grade(text, similarity, nli, **options)
    return result.score, result.concepts[0]


def grade(text, similarity, nli, **options):
    answer = Answer("q1", "s1", text)
    evidence = nli_evidence(QUESTION, answer, similarity, nli, **options)
    return strict_grade(QUESTION, answer, evidence)


class GraderTests(unittest.TestCase):
    def test_supported_concept_earns_its_weight(self):
        score, concept = judge("Yes close.", {"Yes close.": YES})
        self.assertEqual(score, 2)
        self.assertIs(concept.verdict, Verdict.PRESENT)
        self.assertEqual(concept.evidence, "Yes close.")

    def test_contradiction_earns_nothing(self):
        score, concept = judge("Wrong close.", {"Wrong close.": NO})
        self.assertEqual(score, 0)
        self.assertIs(concept.verdict, Verdict.CONTRADICTED)

    def test_neutral_is_missing(self):
        score, concept = judge("Unrelated.", {})
        self.assertEqual(score, 0)
        self.assertIs(concept.verdict, Verdict.MISSING)

    def test_unrelated_sentence_cannot_contradict(self):
        _, concept = judge("Other. Near close.", {"Other.": NO})
        self.assertIs(concept.verdict, Verdict.MISSING)

    def test_whole_answer_can_support_a_concept(self):
        text = "First close. Second."
        score, concept = judge(text, {text: YES})
        self.assertEqual(score, 2)
        self.assertEqual(concept.evidence, text)

    def test_only_top_sentences_are_checked(self):
        _, concept = judge("A close. B.", {"B.": YES}, top_k=1)
        self.assertIs(concept.verdict, Verdict.MISSING)

    def test_question_is_added_to_the_premise_but_not_the_quote(self):
        premise = "Question: question Answer: Yes close."
        _, concept = judge("Yes close.", {premise: YES}, with_question=True)
        self.assertEqual(concept.evidence, "Yes close.")

    def test_empty_answer_is_missing_without_calling_models(self):
        def fail(*_):
            raise AssertionError("model called")

        result = grade("", fail, fail)
        self.assertEqual(result.score, 0)
        self.assertIs(result.concepts[0].verdict, Verdict.MISSING)


if __name__ == "__main__":
    unittest.main()
