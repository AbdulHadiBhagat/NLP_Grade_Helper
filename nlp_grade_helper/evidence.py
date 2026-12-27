"""Everything the graders measure about an answer, in a form that can be saved.

The models run once, on Colab. Their outputs go to a file, so scoring can then
be changed and compared on a PC that cannot run the models.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .baselines import Similarity, best_matches
from .grader import Nli, NliEvidence, nli_evidence
from .loader import DataError
from .models import Answer, Question
from .overlap import overlap, shares_no_words


@dataclass(frozen=True)
class Evidence:
    """Lists have one entry per concept. Model fields are None without models."""

    overlap: list[float]
    reference_overlap: float
    no_shared_words: bool
    similarity: list[tuple[float, str]] | None = None
    reference_similarity: float | None = None
    nli_plain: list[NliEvidence] | None = None
    nli: list[NliEvidence] | None = None  # with the question as context


def collect(
    question: Question,
    answer: Answer,
    similarity: Similarity | None = None,
    nli: Nli | None = None,
) -> Evidence:
    concepts = [c.text for c in question.concepts]
    measured = {}
    if similarity and nli:
        measured = {
            "similarity": best_matches(question, answer, similarity),
            "reference_similarity": (
                float(similarity([question.model_answer], [answer.text])[0][0])
                if answer.text and question.model_answer
                else 0.0
            ),
            "nli_plain": nli_evidence(question, answer, similarity, nli, False),
            "nli": nli_evidence(question, answer, similarity, nli, True),
        }
    return Evidence(
        overlap=[overlap(c, answer.text, question.text) for c in concepts],
        reference_overlap=overlap(question.model_answer, answer.text, question.text),
        no_shared_words=shares_no_words(
            answer.text, question.text, question.model_answer, *concepts
        ),
        **measured,
    )


def _fingerprint(questions: dict[str, Question], answers: Sequence[Answer]) -> str:
    """Changes when a question, rubric or answer text changes."""
    content = [asdict(q) for q in questions.values()]
    content += [[a.question_id, a.student_id, a.text] for a in answers]
    return hashlib.sha256(json.dumps(content).encode()).hexdigest()


def save(path, questions, answers, evidence: Sequence[Evidence], model: str) -> None:
    data = {
        "fingerprint": _fingerprint(questions, answers),
        "nli_model": model,
        "evidence": [asdict(e) for e in evidence],
    }
    Path(path).write_text(json.dumps(data), encoding="utf-8")


def model_used(path) -> str:
    return json.loads(Path(path).read_text(encoding="utf-8"))["nli_model"]


def load(path, questions, answers) -> list[Evidence]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["fingerprint"] != _fingerprint(questions, answers):
        raise DataError(f"{path} was made from different questions, rubrics or answers")
    items = []
    for entry in data["evidence"]:
        for name in ("nli_plain", "nli"):
            if entry[name] is not None:
                entry[name] = [NliEvidence(**e) for e in entry[name]]
        items.append(Evidence(**entry))
    return items
