"""NLI verdicts: does the answer support or contradict each rubric concept?

For each concept, the most similar sentences (and the whole answer) are given
to an NLI model as premises, with the concept as the hypothesis. Students often
answer with a fragment such as "push", so the question is put in front of each
premise unless `with_question` is off.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .baselines import Similarity
from .models import Answer, ConceptResult, GradeResult, Question, Verdict
from .text import split_sentences

NLI_MODEL = "cross-encoder/nli-deberta-v3-base"


@dataclass(frozen=True)
class NliScore:
    entailment: float
    contradiction: float


# [(premise, hypothesis)] -> one score per pair
Nli = Callable[[Sequence[tuple[str, str]]], Sequence[NliScore]]


@dataclass(frozen=True)
class NliEvidence:
    support: float  # best entailment over all premises
    against: float  # contradiction by the closest sentence
    support_quote: str = ""
    against_quote: str = ""


def cross_encoder_nli(model_name: str = NLI_MODEL) -> Nli:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name)
    # Label order differs between NLI models, so read it from the model.
    index = {
        label.lower(): int(i) for i, label in model.model.config.id2label.items()
    }

    def nli(pairs):
        rows = model.predict(list(pairs), apply_softmax=True, show_progress_bar=False)
        return [
            NliScore(float(row[index["entailment"]]), float(row[index["contradiction"]]))
            for row in rows
        ]

    return nli


def nli_evidence(
    question: Question,
    answer: Answer,
    similarity: Similarity,
    nli: Nli,
    with_question: bool = True,
    top_k: int = 2,
) -> list[NliEvidence]:
    """One entry per concept."""
    sentences = split_sentences(answer.text)
    if not sentences:
        return [NliEvidence(0.0, 0.0)] * len(question.concepts)
    matrix = similarity([c.text for c in question.concepts], sentences)
    evidence = []
    for concept, row in zip(question.concepts, matrix, strict=True):
        ranked = sorted(range(len(sentences)), key=lambda i: -float(row[i]))
        quotes = [sentences[i] for i in ranked[:top_k]]
        # The whole answer catches ideas spread over sentences.
        if len(sentences) > 1:
            quotes.append(answer.text)
        prefix = f"Question: {question.text} Answer: " if with_question else ""
        scores = nli([(prefix + quote, concept.text) for quote in quotes])
        support, quote = max((s.entailment, q) for s, q in zip(scores, quotes))
        # Only the closest sentence may contradict: NLI models often call an
        # unrelated sentence a contradiction.
        evidence.append(
            NliEvidence(support, scores[0].contradiction, quote, quotes[0])
        )
    return evidence


def judge(
    concept_id: str,
    item: NliEvidence,
    present_at: float = 0.5,
    contradicted_at: float = 0.5,
) -> ConceptResult:
    if item.support >= present_at and item.support >= item.against:
        return ConceptResult(concept_id, Verdict.PRESENT, item.support_quote)
    if item.against >= contradicted_at:
        return ConceptResult(concept_id, Verdict.CONTRADICTED, item.against_quote)
    return ConceptResult(concept_id, Verdict.MISSING)


def strict_grade(
    question: Question, answer: Answer, evidence: Sequence[NliEvidence]
) -> GradeResult:
    """Full weight for each supported concept, nothing for the rest."""
    results = tuple(
        judge(c.id, e) for c, e in zip(question.concepts, evidence, strict=True)
    )
    score = sum(
        c.weight
        for c, r in zip(question.concepts, results)
        if r.verdict is Verdict.PRESENT
    )
    # This grader has no confidence estimate, so every result needs review.
    return GradeResult(
        question_id=question.id,
        student_id=answer.student_id,
        score=score,
        max_score=question.max_score,
        concepts=results,
        confidence=0.0,
        needs_review=True,
    )
