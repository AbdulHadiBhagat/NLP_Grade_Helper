"""Feedback must follow the verdicts. The LLM is a stand-in."""

import json
import tempfile
import unittest
from pathlib import Path

from nlp_grade_helper.feedback import (
    ACCUSING,
    load_bank,
    make_bank,
    parse_wording,
    plain_wording,
    problem,
    save_bank,
    write_feedback,
)
from nlp_grade_helper.loader import DataError
from nlp_grade_helper.models import Concept, ConceptResult, GradeResult, Question, Verdict

PUSH = Concept("c1", "Push adds an element.", 3)
POP = Concept("c2", "Pop removes an element.", 2)
QUESTION = Question("q1", "What do stack operations do?", "", (PUSH, POP))
QUESTIONS = {"q1": QUESTION}


def reply(covered="Well done, you explained that push adds an element.",
          check="Check whether your answer says that push adds an element."):
    return json.dumps({"covered": covered, "check": check})


def result(first, second, quote=""):
    return GradeResult(
        "q1", "s1", 3.42, 5,
        (ConceptResult("c1", first, quote), ConceptResult("c2", second)), 0, True,
    )


class WriteTests(unittest.TestCase):
    def test_each_concept_goes_in_the_section_of_its_verdict(self):
        text = write_feedback(QUESTION, result(Verdict.PRESENT, Verdict.MISSING, "adds"), False)
        well, check = text.split("What to check:")
        self.assertIn(PUSH.text, well)
        self.assertIn('You wrote: "adds"', well)
        self.assertIn(POP.text, check)
        self.assertNotIn(PUSH.text, check)
        self.assertIn("Estimated score: 3.5 out of 5", well)

    def test_contradicted_reads_like_missing(self):
        missing = write_feedback(QUESTION, result(Verdict.PRESENT, Verdict.MISSING), False)
        contradicted = result(Verdict.PRESENT, Verdict.CONTRADICTED)
        self.assertEqual(write_feedback(QUESTION, contradicted, False), missing)
        self.assertIsNone(ACCUSING.search(missing))

    def test_unrelated_answer_is_sent_to_a_teacher(self):
        text = write_feedback(QUESTION, result(Verdict.MISSING, Verdict.MISSING), True)
        self.assertIn("teacher", text)
        self.assertNotIn("score", text)


class BankTests(unittest.TestCase):
    def issue(self, text):
        wording = parse_wording(text)
        return problem(wording, QUESTION, PUSH) if wording else "not JSON"

    def test_good_reply_is_used_even_with_text_around_it(self):
        self.assertIsNone(self.issue(f"Sure!\n```json\n{reply()}\n```"))

    def test_plain_wording_follows_the_rules(self):
        for concept in (PUSH, POP):
            self.assertIsNone(problem(plain_wording(concept), QUESTION, concept))

    def test_bad_replies_are_refused(self):
        cases = {
            "not json": "Well done!",
            "missing key": '{"covered": "You said push adds an element."}',
            "not text": '{"covered": 1, "check": 2}',
            "accusing": reply(check="Check whether you forgot that push adds an element."),
            "other topic": reply(covered="You explained recursion."),
            "too long": reply(covered="you push adds an element " * 30),
            "question": reply(covered="You said push adds an element, right?"),
            "other facts": reply(covered="You said push adds an element, using memory "
                                 "allocated by compilers during recursive function calls."),
            # Kinds of sentence that Qwen2.5-1.5B wrote in the first run.
            "not to the student": reply(covered="Push adds an element."),
            "first person": reply(check="I need to say that push adds an element."),
            "claims about the answer": reply(
                check="It seems you mentioned that push adds an element."),
        }
        for name, text in cases.items():
            with self.subTest(name):
                self.assertIsNotNone(self.issue(text))

    def test_second_try_is_told_what_was_wrong(self):
        prompts = []

        def llm(system, user):
            prompts.append(user)
            return "no" if len(prompts) == 1 else reply()

        only_push = {"q1": Question("q1", QUESTION.text, "", (PUSH,))}
        bank, notes = make_bank(only_push, llm)
        self.assertEqual((len(prompts), notes), (2, []))
        self.assertIn("broke a rule", prompts[1])
        self.assertIn("Well done", bank["q1"]["c1"].covered)

    def test_refused_concepts_keep_plain_wording(self):
        # The same reply is about push, so it is refused for pop.
        bank, notes = make_bank(QUESTIONS, lambda system, user: reply())
        self.assertEqual([n[:5] for n in notes], ["q1/c2"])
        self.assertEqual(bank["q1"]["c2"], plain_wording(POP))

    def test_file_round_trip_and_changed_rubric(self):
        bank, _ = make_bank(QUESTIONS, lambda system, user: reply())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "bank.json"
            save_bank(path, QUESTIONS, bank)
            self.assertEqual(load_bank(path, QUESTIONS), bank)
            edited = Question("q1", "", "", (Concept("c1", "New text.", 3), POP))
            with self.assertRaises(DataError):
                load_bank(path, {"q1": edited})


if __name__ == "__main__":
    unittest.main()
