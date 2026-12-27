"""Student feedback from the grader's results.

    python -m nlp_grade_helper.feedback --questions q.json --answers a.csv \\
        --evidence e.json --settings s.json --out feedback.csv [--bank bank.json]
    python -m nlp_grade_helper.feedback --questions q.json --make-bank bank.json

An LLM writes two sentences per rubric concept, kept in a "bank" that a teacher
can review and edit. It never sees student answers, so an answer cannot steer it
and nothing a student wrote is sent to it. Plain code then chooses sentences
from the grader's verdicts. Without a bank, plain wording is used.

`contradicted` verdicts are unreliable, so they are worded like missing ones.
"""

import argparse
import csv
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .combined import combined_grade, is_unrelated
from .evaluate import Settings
from .evidence import load, model_used
from .loader import DataError, load_answers, load_questions
from .models import Answer, Concept, GradeResult, Question, Verdict
from .overlap import content_words, overlap
from .review import REVIEW_BELOW, with_review

LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_LENGTH = 250
MAX_NEW_WORDS = 5  # content words that are in neither the concept nor the question
MAX_QUOTE = 140

# (system prompt, user prompt) -> reply
Llm = Callable[[str, str], str]

SYSTEM = """You write feedback sentences that a teacher sends to a student.
Reply with JSON only, in this form: {"covered": "...", "check": "..."}
"covered" is for a student whose answer included the key idea. Praise them for it.
"check" is for a student whose answer may not include it. Start with "Check whether".
Rules: one sentence each. Speak to the student as "you". Never write "I".
State the key idea in both sentences. Add no other facts and ask no questions.

Example
Question: At what temperature does water boil?
Key idea: Water boils at 100 degrees Celsius at sea level.
{"covered": "Well done, you explained that water boils at 100 degrees Celsius at sea level.", "check": "Check whether your answer says that water boils at 100 degrees Celsius at sea level."}"""

# The grader cannot prove a student wrong, so the feedback must not claim it.
ACCUSING = re.compile(
    r"\b(wrong|incorrect|mistaken|mistakes?|false|failed|fail|misunderst\w+|"
    r"you (did not|didn't|do not|don't|forgot|missed))\b",
    re.IGNORECASE,
)


FIRST_PERSON = re.compile(r"\b(I|I'm|I'll|me|my|we|our)\b")
YOU = re.compile(r"\byou(r|'ve)?\b", re.IGNORECASE)


@dataclass(frozen=True)
class Wording:
    covered: str
    check: str


Bank = dict[str, dict[str, Wording]]  # question id -> concept id -> wording


def plain_wording(concept: Concept) -> Wording:
    return Wording(
        covered=f"You covered this point: {concept.text}",
        check=f"Check whether you explained this point: {concept.text}",
    )


def problem(wording: Wording, question: Question, concept: Concept) -> str | None:
    """The rule the wording breaks, if any."""
    known = content_words(f"{concept.text} {question.text}")
    for name, text in (("covered", wording.covered), ("check", wording.check)):
        if not 0 < len(text) <= MAX_LENGTH:
            return f"{name} is empty or too long"
        if ACCUSING.search(text):
            return f"{name} says the student is wrong"
        if FIRST_PERSON.search(text) or not YOU.search(text):
            return f'{name} must speak to the student as "you", never "I"'
        if "?" in text:
            return f"{name} asks a question"
        if overlap(concept.text, text, question.text) < 0.5:
            return f"{name} does not state the key idea"
        if len(content_words(text) - known) > MAX_NEW_WORDS:
            return f"{name} adds other facts"
    # Anything else could claim something about an answer the LLM never saw.
    if not wording.check.startswith("Check whether "):
        return 'check must start with "Check whether"'
    return None


def parse_wording(reply: str) -> Wording | None:
    match = re.search(r"\{.*\}", reply, re.DOTALL)
    try:
        data = json.loads(match.group()) if match else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or set(data) != {"covered", "check"}:
        return None
    if not all(isinstance(text, str) for text in data.values()):
        return None
    return Wording(data["covered"].strip(), data["check"].strip())


def make_bank(questions: dict[str, Question], llm: Llm) -> tuple[Bank, list[str]]:
    """Wording for every concept, and notes on those that kept plain wording."""
    bank: Bank = {}
    notes = []
    for question in questions.values():
        bank[question.id] = {}
        for concept in question.concepts:
            wording, note = _ask(question, concept, llm)
            if note:
                notes.append(f"{question.id}/{concept.id}: {note}")
            bank[question.id][concept.id] = wording
    return bank, notes


def _ask(question: Question, concept: Concept, llm: Llm) -> tuple[Wording, str | None]:
    prompt = f"Question: {question.text}\nKey idea: {concept.text}"
    first, reply = prompt, ""
    for _ in range(2):
        reply = llm(SYSTEM, prompt)
        wording = parse_wording(reply)
        issue = (
            problem(wording, question, concept)
            if wording
            else 'reply must be JSON with "covered" and "check"'
        )
        if issue is None:
            return wording, None
        prompt = f"{first}\n\nYour last reply broke a rule: {issue}. Write it again."
    return plain_wording(concept), f"{issue}. Reply: {reply!r}"


def save_bank(path, questions: dict[str, Question], bank: Bank) -> None:
    """The concept is stored too, for review and to notice rubric changes."""
    data = {
        question.id: {
            c.id: {
                "concept": c.text,
                "covered": bank[question.id][c.id].covered,
                "check": bank[question.id][c.id].check,
            }
            for c in question.concepts
        }
        for question in questions.values()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    Path(path).write_text(text, encoding="utf-8")


def load_bank(path, questions: dict[str, Question]) -> Bank:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    bank: Bank = {}
    for question in questions.values():
        bank[question.id] = {}
        for concept in question.concepts:
            entry = data.get(question.id, {}).get(concept.id)
            if entry is None or entry["concept"] != concept.text:
                raise DataError(
                    f"{path}: no wording for the current text of "
                    f"{question.id}/{concept.id}; make the bank again"
                )
            wording = Wording(entry["covered"], entry["check"])
            issue = problem(wording, question, concept)
            if issue:
                raise DataError(f"{path}: {question.id}/{concept.id}: {issue}")
            bank[question.id][concept.id] = wording
    return bank


def rounded(score: float) -> float:
    """Half marks, like the human graders: finer steps would look too certain."""
    return round(score * 2) / 2


def feedback_body(question: Question, result: GradeResult, bank: Bank | None = None) -> str:
    """The points covered and the points to check, without the score."""
    covered, check = [], []
    for concept, item in zip(question.concepts, result.concepts, strict=True):
        wording = bank[question.id][concept.id] if bank else plain_wording(concept)
        if item.verdict is Verdict.PRESENT:
            line = f"- {wording.covered}"
            if item.evidence and "\n" not in item.evidence and len(item.evidence) <= MAX_QUOTE:
                line += f' (You wrote: "{item.evidence}")'
            covered.append(line)
        else:
            check.append(f"- {wording.check}")
    parts = []
    if covered:
        parts.append("What you did well:\n" + "\n".join(covered))
    if check:
        parts.append("What to check:\n" + "\n".join(check))
    else:
        parts.append("We found every key point in your answer.")
    return "\n\n".join(parts)


def write_feedback(
    question: Question, result: GradeResult, unrelated: bool, bank: Bank | None = None
) -> str:
    if unrelated:
        return (
            "We could not connect your answer to the question, so a teacher "
            "should look at it."
        )
    score = f"Estimated score: {rounded(result.score):g} out of {result.max_score:g}"
    return f"{score}\n\n{feedback_body(question, result, bank)}"


def local_llm(model_name: str = LLM_MODEL) -> Llm:
    """An open model run with transformers. Any function of the same shape works."""
    import torch
    from transformers import pipeline

    generate = pipeline(
        "text-generation",
        model=model_name,
        dtype="auto",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    def llm(system, user):
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        output = generate(messages, max_new_tokens=200, do_sample=False)
        return output[0]["generated_text"][-1]["content"]

    return llm


def feedback_rows(
    questions: dict[str, Question],
    answers: Sequence[Answer],
    evidence,
    settings: Settings,
    bank: Bank | None = None,
    review_below: float = REVIEW_BELOW,
) -> list[dict]:
    """One row per answer. The review columns are for the teacher."""
    rows = []
    for answer, item in zip(answers, evidence, strict=True):
        question = questions[answer.question_id]
        unrelated = is_unrelated(item, True)
        result = with_review(
            combined_grade(question, answer, item, settings.combined, True),
            unrelated,
            settings.confidence,
            review_below,
        )
        rows.append(
            {
                "question_id": question.id,
                "student_id": answer.student_id,
                "score": result.score,
                "max_score": result.max_score,
                "needs_review": "yes" if result.needs_review else "no",
                "review_reason": result.review_reason,
                "confidence": result.confidence,
                "feedback": write_feedback(question, result, unrelated, bank),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--questions", required=True)
    parser.add_argument("--make-bank", metavar="FILE", help="write wording with an LLM")
    parser.add_argument("--llm-model", default=LLM_MODEL)
    parser.add_argument("--answers")
    parser.add_argument("--evidence", help="saved model outputs for the answers")
    parser.add_argument("--settings", help="saved calibration")
    parser.add_argument("--bank", help="reviewed wording; plain wording if left out")
    parser.add_argument("--review-below", type=float, default=REVIEW_BELOW)
    parser.add_argument("--out", help="CSV file to write")
    args = parser.parse_args()
    questions = load_questions(args.questions)

    if args.make_bank:
        bank, notes = make_bank(questions, local_llm(args.llm_model))
        save_bank(args.make_bank, questions, bank)
        total = sum(len(concepts) for concepts in bank.values())
        print(f"{total - len(notes)} of {total} concepts worded by {args.llm_model}")
        for note in notes:
            print("plain wording kept for", note)
        return

    if not (args.answers and args.evidence and args.settings and args.out):
        parser.error("feedback needs --answers, --evidence, --settings and --out")
    settings = Settings.load(args.settings)
    if settings.nli_model != model_used(args.evidence):
        raise SystemExit("settings and evidence come from different NLI models")
    answers = load_answers(args.answers, questions)
    rows = feedback_rows(
        questions,
        answers,
        load(args.evidence, questions, answers),
        settings,
        load_bank(args.bank, questions) if args.bank else None,
        args.review_below,
    )
    # The byte order mark makes Excel read the file as UTF-8.
    with open(args.out, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    flagged = sum(row["needs_review"] == "yes" for row in rows)
    print(f"wrote feedback for {len(rows)} answers, {flagged} to review: {args.out}")


if __name__ == "__main__":
    main()
