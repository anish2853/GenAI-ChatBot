from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class NormalizedQuery:
    text: str
    tokens: List[str]


class QueryNormalizer:
    """
    Normalizes the raw user query (case, punctuation, tokenization).
    """

    def normalize(self, query: str) -> NormalizedQuery:
        text = query.strip()
        lowered = text.lower()
        # Very simple tokenization; can be replaced with spaCy or similar.
        tokens = [t for t in lowered.replace("?", "").split() if t]
        return NormalizedQuery(text=lowered, tokens=tokens)

