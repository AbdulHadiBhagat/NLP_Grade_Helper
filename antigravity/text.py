"""Text preprocessing."""

import re

# Split after . ! ? followed by space, or at line breaks.
_BOUNDARY = re.compile(r"(?<=[.!?])\s+|[\r\n]+")


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in _BOUNDARY.split(text) if part.strip()]
