"""Load and validate questions (JSON) and student answers (CSV)."""

import csv
import json
import math
from pathlib import Path

from .models import Answer, Concept, Question, Verdict

REQUIRED_COLUMNS = {"question_id", "student_id", "answer"}


class DataError(ValueError):
    """Raised when an input file breaks the format."""


def load_questions(path: str | Path) -> dict[str, Question]:
    """Return questions keyed by id."""
    raw = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    questions: dict[str, Question] = {}
    try:
        for item in raw["questions"]:
            concepts = tuple(
                Concept(c["id"], c["text"].strip(), float(c["weight"]))
                for c in item["concepts"]
            )
            question = Question(
                item["id"], item["text"], item.get("model_answer", ""), concepts
            )
            _check_question(question)
            if question.id in questions:
                raise DataError(f"duplicate question id: {question.id}")
            questions[question.id] = question
    except KeyError as missing:
        raise DataError(f"missing field in questions file: {missing}") from None
    return questions


def _check_question(question: Question) -> None:
    if not question.concepts:
        raise DataError(f"{question.id}: rubric has no concepts")
    ids = [c.id for c in question.concepts]
    if len(ids) != len(set(ids)):
        raise DataError(f"{question.id}: duplicate concept id")
    for concept in question.concepts:
        if not concept.text:
            raise DataError(f"{question.id}/{concept.id}: empty concept text")
        if not (math.isfinite(concept.weight) and concept.weight > 0):
            raise DataError(f"{question.id}/{concept.id}: weight must be positive")


def load_answers(path: str | Path, questions: dict[str, Question]) -> list[Answer]:
    """Return answers, checked against the loaded questions."""
    answers: list[Answer] = []
    seen: set[tuple[str, str]] = set()
    # utf-8-sig also accepts CSV files saved by Excel.
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = REQUIRED_COLUMNS - set(reader.fieldnames or [])
        if missing:
            raise DataError(f"answers file lacks columns: {sorted(missing)}")
        for number, row in enumerate(reader, start=1):
            where = f"answer row {number}"
            question = questions.get(row["question_id"])
            if question is None:
                raise DataError(f"{where}: unknown question {row['question_id']!r}")
            key = (question.id, row["student_id"])
            if key in seen:
                raise DataError(f"{where}: duplicate answer for {key}")
            seen.add(key)
            answers.append(
                Answer(
                    question_id=question.id,
                    student_id=row["student_id"],
                    text=(row["answer"] or "").strip(),
                    human_score=_parse_score(row.get("human_score"), question, where),
                    concept_labels=_parse_labels(
                        row.get("concept_labels"), question, where
                    ),
                )
            )
    return answers


def _parse_score(value: str | None, question: Question, where: str) -> float | None:
    if not value or not value.strip():
        return None
    try:
        score = float(value)
    except ValueError:
        raise DataError(f"{where}: human_score is not a number: {value!r}") from None
    if not 0 <= score <= question.max_score:
        raise DataError(f"{where}: human_score must be 0 to {question.max_score}")
    return score


def _parse_labels(
    value: str | None, question: Question, where: str
) -> dict[str, Verdict]:
    """Parse 'c1=present;c2=missing'."""
    labels: dict[str, Verdict] = {}
    known = {c.id for c in question.concepts}
    for part in filter(None, (p.strip() for p in (value or "").split(";"))):
        concept_id, _, verdict = part.partition("=")
        if concept_id not in known:
            raise DataError(f"{where}: unknown concept {concept_id!r}")
        try:
            labels[concept_id] = Verdict(verdict)
        except ValueError:
            raise DataError(f"{where}: unknown verdict {verdict!r}") from None
    return labels
