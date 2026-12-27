"""Shared data types. Every module reads and writes these."""

from dataclasses import dataclass, field
from enum import Enum


class Verdict(str, Enum):
    PRESENT = "present"
    MISSING = "missing"
    CONTRADICTED = "contradicted"


@dataclass(frozen=True)
class Concept:
    id: str
    text: str  # one checkable statement
    weight: float  # marks awarded when the concept is present


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    model_answer: str
    concepts: tuple[Concept, ...]

    @property
    def max_score(self) -> float:
        return sum(c.weight for c in self.concepts)


@dataclass(frozen=True)
class Answer:
    question_id: str
    student_id: str
    text: str
    human_score: float | None = None
    concept_labels: dict[str, Verdict] = field(default_factory=dict)


@dataclass(frozen=True)
class ConceptResult:
    concept_id: str
    verdict: Verdict
    evidence: str = ""  # sentence from the answer that led to the verdict


@dataclass(frozen=True)
class GradeResult:
    """Output of the grader, input to feedback and the dashboard."""

    question_id: str
    student_id: str
    score: float
    max_score: float
    concepts: tuple[ConceptResult, ...]
    confidence: float  # 0 to 1
    needs_review: bool
    feedback: str = ""
    review_reason: str = ""
