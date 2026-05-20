from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .query_normalizer import NormalizedQuery


@dataclass
class QueryIntent:
    normalized_query: str
    tokens: List[str]
    value_tokens: List[str]
    entity_tokens: List[str]
    aggregation_hints: List[str]
    sort_hint: str
    limit: int


class EntityValueExtractor:
    STOPWORDS = {
        "the",
        "a",
        "an",
        "in",
        "on",
        "of",
        "for",
        "to",
        "which",
        "who",
        "show",
        "find",
        "get",
        "list",
        "me",
        "all",
        "with",
    }
    AGG_MAP = {
        "count": "count",
        "number": "count",
        "total": "sum",
        "sum": "sum",
        "average": "avg",
        "avg": "avg",
        "mean": "avg",
        "top": "top",
        "highest": "top",
        "best": "top",
        "latest": "latest",
        "recent": "latest",
        "newest": "latest",
    }

    def extract(self, normalized: NormalizedQuery) -> QueryIntent:
        agg_hints: List[str] = []
        entity_tokens: List[str] = []
        value_tokens: List[str] = []
        sort_hint = "relevance"
        limit = 20

        for t in normalized.tokens:
            mapped = self.AGG_MAP.get(t)
            if mapped:
                agg_hints.append(mapped)
                if mapped in {"top", "latest"}:
                    sort_hint = mapped
                continue

            if t.isdigit():
                value_tokens.append(t)
                maybe_limit = int(t)
                if 0 < maybe_limit <= 100:
                    limit = maybe_limit
                continue

            if t in self.STOPWORDS:
                continue

            if t.endswith("s") or t in {"customer", "order", "ticket", "product"}:
                entity_tokens.append(t)
            else:
                value_tokens.append(t)

        return QueryIntent(
            normalized_query=normalized.text,
            tokens=normalized.tokens,
            value_tokens=value_tokens,
            entity_tokens=entity_tokens,
            aggregation_hints=agg_hints,
            sort_hint=sort_hint,
            limit=limit,
        )

