"""Similarity-only graders that the real grader has to beat.

A concept counts as present when its most similar sentence in the answer
reaches a threshold. Neither baseline can detect a contradiction.
"""

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence

from .models import Answer, ConceptResult, GradeResult, Question, Verdict
from .text import split_sentences

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# (concept texts, sentences) -> one row per concept, one column per sentence
Similarity = Callable[[Sequence[str], Sequence[str]], Sequence[Sequence[float]]]


def tfidf_similarity(
    concepts: Sequence[str], sentences: Sequence[str]
) -> Sequence[Sequence[float]]:
    """Word-overlap similarity. Uses only this answer and the rubric."""
    documents = [_words(text) for text in (*concepts, *sentences)]
    frequency = Counter(word for words in documents for word in set(words))
    vectors = []
    for words in documents:
        weights = {
            word: count * (math.log((1 + len(documents)) / (1 + frequency[word])) + 1)
            for word, count in Counter(words).items()
        }
        length = math.hypot(*weights.values())
        vectors.append({word: w / length for word, w in weights.items()} if length else {})
    left, right = vectors[: len(concepts)], vectors[len(concepts) :]
    return [
        [sum(w * b.get(word, 0.0) for word, w in a.items()) for b in right]
        for a in left
    ]


def _words(text: str) -> list[str]:
    return re.findall(r"\b\w\w+\b", text.lower())


def embedding_similarity(model_name: str = EMBEDDING_MODEL) -> Similarity:
    """Cosine similarity between sentence embeddings."""
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)

    def similarity(concepts, sentences):
        left = model.encode(list(concepts), normalize_embeddings=True)
        right = model.encode(list(sentences), normalize_embeddings=True)
        return left @ right.T

    return similarity


def best_matches(
    question: Question, answer: Answer, similarity: Similarity
) -> list[tuple[float, str]]:
    """For each concept, the highest similarity and the sentence that gave it."""
    sentences = split_sentences(answer.text)
    if not sentences:
        return [(0.0, "")] * len(question.concepts)
    matrix = similarity([c.text for c in question.concepts], sentences)
    return [max(zip(map(float, row), sentences)) for row in matrix]


def grade(
    question: Question,
    answer: Answer,
    matches: Sequence[tuple[float, str]],
    threshold: float,
) -> GradeResult:
    results = []
    score = 0.0
    for concept, (value, sentence) in zip(question.concepts, matches, strict=True):
        present = bool(sentence) and value >= threshold
        if present:
            score += concept.weight
        results.append(
            ConceptResult(
                concept.id,
                Verdict.PRESENT if present else Verdict.MISSING,
                sentence if present else "",
            )
        )
    # Baselines have no confidence estimate, so every result needs review.
    return GradeResult(
        question_id=question.id,
        student_id=answer.student_id,
        score=score,
        max_score=question.max_score,
        concepts=tuple(results),
        confidence=0.0,
        needs_review=True,
    )
