"""The core grader: retrieve sentences by similarity, then verify them with NLI.

For each rubric concept, the most similar sentences (and the whole answer) are
given to an NLI model as premises, with the concept as the hypothesis. Plain
code turns the probabilities into a verdict and adds up the weights.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .baselines import Similarity
from .models import Answer, ConceptResult, GradeResult, Question, Verdict
from .text import split_sentences

NLI_MODEL = "cross-encoder/nli-deberta-v3-small"


@dataclass(frozen=True)
class NliScore:
    entailment: float
    contradiction: float


# [(premise, hypothesis)] -> one score per pair
Nli = Callable[[Sequence[tuple[str, str]]], Sequence[NliScore]]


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


def grade_answer(
    question: Question,
    answer: Answer,
    similarity: Similarity,
    nli: Nli,
    top_k: int = 2,
    threshold: float = 0.5,
) -> GradeResult:
    sentences = split_sentences(answer.text)
    if sentences:
        matrix = similarity([c.text for c in question.concepts], sentences)
        results = tuple(
            _judge(concept, sentences, row, answer.text, nli, top_k, threshold)
            for concept, row in zip(question.concepts, matrix, strict=True)
        )
    else:
        results = tuple(
            ConceptResult(c.id, Verdict.MISSING) for c in question.concepts
        )
    score = sum(
        c.weight
        for c, r in zip(question.concepts, results)
        if r.verdict is Verdict.PRESENT
    )
    # Confidence arrives in Phase 4. Until then every result needs review.
    return GradeResult(
        question_id=question.id,
        student_id=answer.student_id,
        score=score,
        max_score=question.max_score,
        concepts=results,
        confidence=0.0,
        needs_review=True,
    )


def _judge(concept, sentences, similarities, whole, nli, top_k, threshold):
    ranked = sorted(range(len(sentences)), key=lambda i: -float(similarities[i]))
    premises = [sentences[i] for i in ranked[:top_k]]
    # The whole answer catches ideas spread over sentences, e.g. with pronouns.
    if len(sentences) > 1:
        premises.append(whole)
    scores = nli([(premise, concept.text) for premise in premises])

    support, evidence = max(
        (s.entailment, premise) for s, premise in zip(scores, premises)
    )
    # Only the closest sentence may contradict: NLI models often call an
    # unrelated sentence a contradiction.
    against = scores[0].contradiction

    if support >= threshold and support >= against:
        return ConceptResult(concept.id, Verdict.PRESENT, evidence)
    if against >= threshold:
        return ConceptResult(concept.id, Verdict.CONTRADICTED, premises[0])
    return ConceptResult(concept.id, Verdict.MISSING)
