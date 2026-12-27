"""What the dashboard shows, and the teacher's decisions.

Decisions go to their own file, so the grader's marks are never overwritten.
Human marks in the answers file are dropped on loading: a teacher who saw them
would no longer be giving an independent mark.
"""

import csv
import hashlib
import io
import json
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

from .combined import combined_grade, is_unrelated
from .evaluate import Settings
from .evidence import load, model_used
from .feedback import Bank, feedback_body, load_bank, rounded
from .loader import DataError, load_answers, load_questions
from .models import Answer, GradeResult, Question
from .review import with_review

WAITING = "waiting for review"
NOT_CHECKED = "not checked"
ACCEPTED = "accepted"
CORRECTED = "corrected"


@dataclass(frozen=True)
class Item:
    question: Question
    answer: Answer
    result: GradeResult
    feedback: str  # suggested text, without the score line

    @property
    def key(self) -> str:
        return f"{self.question.id}/{self.answer.student_id}"

    @property
    def suggested(self) -> float:
        return rounded(self.result.score)

    @property
    def fingerprint(self) -> str:
        """Changes when the question, rubric or answer text changes."""
        content = json.dumps([asdict(self.question), self.answer.text])
        return hashlib.sha256(content.encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    score: float
    feedback: str
    suggested: float  # the grader's mark when the teacher decided
    fingerprint: str
    saved_at: str


def load_items(questions, answers, evidence, settings, bank=None) -> list[Item]:
    """Every answer, those that most need a teacher first."""
    question_map = load_questions(questions)
    answer_list = load_answers(answers, question_map)
    tuned = Settings.load(settings)
    if tuned.nli_model != model_used(evidence):
        raise DataError("settings and evidence come from different NLI models")
    wording: Bank | None = load_bank(bank, question_map) if bank else None
    items = []
    for answer, measured in zip(
        answer_list, load(evidence, question_map, answer_list), strict=True
    ):
        question = question_map[answer.question_id]
        result = with_review(
            combined_grade(question, answer, measured, tuned.combined, True),
            is_unrelated(measured, True),
            tuned.confidence,
        )
        items.append(
            Item(
                question,
                replace(answer, human_score=None, concept_labels={}),
                result,
                feedback_body(question, result, wording),
            )
        )
    # Sorting is stable, so answers to one question stay together.
    return sorted(items, key=lambda i: (not i.result.needs_review, i.result.confidence))


def load_decisions(path) -> dict[str, Decision]:
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {key: Decision(**entry) for key, entry in data.items()}


def _write(path, decisions: dict[str, Decision]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(
        {k: asdict(d) for k, d in decisions.items()}, indent=2, ensure_ascii=False
    )
    # Written to the side first, so a crash cannot leave half a file.
    side = path.with_suffix(path.suffix + ".tmp")
    side.write_text(text + "\n", encoding="utf-8")
    os.replace(side, path)


def save_decision(path, item: Item, score: float, feedback: str) -> None:
    if not 0 <= score <= item.question.max_score:
        raise ValueError(f"mark must be from 0 to {item.question.max_score:g}")
    decisions = load_decisions(path)
    decisions[item.key] = Decision(
        score=score,
        feedback=feedback.strip(),
        suggested=item.suggested,
        fingerprint=item.fingerprint,
        saved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    _write(path, decisions)


def remove_decision(path, item: Item) -> None:
    decisions = load_decisions(path)
    if decisions.pop(item.key, None):
        _write(path, decisions)


def current(items: Sequence[Item], decisions: dict[str, Decision]) -> dict[str, Decision]:
    """Decisions about answers and rubrics that have not changed since."""
    return {
        i.key: decisions[i.key]
        for i in items
        if i.key in decisions and decisions[i.key].fingerprint == i.fingerprint
    }


def status(item: Item, decision: Decision | None) -> str:
    if decision:
        return ACCEPTED if decision.score == decision.suggested else CORRECTED
    return WAITING if item.result.needs_review else NOT_CHECKED


def final_score(item: Item, decision: Decision | None) -> float | None:
    """None until a teacher has looked at a flagged answer."""
    if decision:
        return decision.score
    return None if item.result.needs_review else item.suggested


def export_csv(items: Sequence[Item], decisions: dict[str, Decision]) -> bytes:
    """Final marks. Flagged answers nobody has reviewed have no mark or feedback."""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(
        ["question_id", "student_id", "final_score", "max_score", "status",
         "grader_score", "review_reason", "confidence", "feedback"]
    )
    for item in sorted(items, key=lambda i: (i.question.id, i.answer.student_id)):
        decision = decisions.get(item.key)
        score = final_score(item, decision)
        text = ""
        if score is not None:
            label = "Score" if decision else "Estimated score"
            body = decision.feedback if decision else item.feedback
            text = f"{label}: {score:g} out of {item.question.max_score:g}\n\n{body}".strip()
        writer.writerow(
            [item.question.id, item.answer.student_id, "" if score is None else score,
             item.question.max_score, status(item, decision), item.result.score,
             item.result.review_reason, item.result.confidence, text]
        )
    # The byte order mark makes Excel read the file as UTF-8.
    return buffer.getvalue().encode("utf-8-sig")
