"""Word overlap that gives no credit for repeating the question."""

import re

_STOP = frozenset(
    "a an and are as at be been by can could do does each for from has have if in "
    "into is it its not of on one only or so that the their them then there these "
    "they this to was were what when where which while who why will with you your".split()
)


def _stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def content_words(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"\w+", text.lower()) if w not in _STOP}


def overlap(target: str, answer: str, question: str) -> float:
    """Share of the target's words found in the answer, ignoring question words."""
    words = content_words(target)
    words = (words - content_words(question)) or words
    return len(words & content_words(answer)) / len(words) if words else 0.0


def shares_no_words(answer: str, *related: str) -> bool:
    """True when the answer shares no content word with any related text."""
    return not content_words(answer) & content_words(" ".join(related))
