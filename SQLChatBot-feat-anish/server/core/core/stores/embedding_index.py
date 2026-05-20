from __future__ import annotations

from collections import Counter
from math import sqrt
from typing import Dict, List, Tuple

from .schema_store import SchemaStore


class EmbeddingIndex:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store
        self.table_vectors: Dict[str, Counter[str]] = {}
        self.batch_size = 128

    def build(self) -> None:
        self.table_vectors.clear()
        tables = list(self.schema_store.tables.values())
        for batch_start in range(0, len(tables), self.batch_size):
            batch = tables[batch_start : batch_start + self.batch_size]
            for table in batch:
                text_parts: List[str] = [table.name, table.description]
                text_parts.extend(column.name for column in table.columns)
                text_parts.extend(table.value_tags)
                tokens = " ".join(text_parts).lower().replace("_", " ").split()
                self.table_vectors[table.name] = Counter(tokens)

    def search(self, tokens: List[str], top_k: int = 25) -> List[Tuple[str, float]]:
        query_counter = Counter(tokens)
        scores: Dict[str, float] = {}
        for table_name, table_counter in self.table_vectors.items():
            score = self._cosine_similarity(query_counter, table_counter)
            if score > 0:
                scores[table_name] = score
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def _cosine_similarity(
        self, left: Counter[str], right: Counter[str]
    ) -> float:
        if not left or not right:
            return 0.0
        common = set(left) & set(right)
        numerator = sum(left[token] * right[token] for token in common)
        left_norm = sqrt(sum(value * value for value in left.values()))
        right_norm = sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)

