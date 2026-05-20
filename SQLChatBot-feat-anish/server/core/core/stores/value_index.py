from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List

from .schema_store import SchemaStore


@dataclass
class ValueHit:
    table: str
    column: str
    value: str
    score: float


class ValueIndex:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store
        self.token_to_hits: Dict[str, List[ValueHit]] = {}
        self.sample_values_per_table = 50
        self.max_columns_per_table = 2

    def build(self) -> None:
        token_hits: Dict[str, List[ValueHit]] = defaultdict(list)
        for table in self.schema_store.tables.values():
            weighted_columns = self._guess_value_columns(table.name)
            for value in table.value_tags[: self.sample_values_per_table]:
                normalized_value = value.lower()
                for column_name, column_weight in weighted_columns:
                    token_hits[normalized_value].append(
                        ValueHit(
                            table=table.name,
                            column=column_name,
                            value=normalized_value,
                            score=column_weight,
                        )
                    )
        self.token_to_hits = dict(token_hits)

    def lookup(self, tokens: List[str], top_k: int = 25) -> List[ValueHit]:
        merged_scores: Dict[tuple[str, str, str], ValueHit] = {}
        for token in tokens:
            for hit in self.token_to_hits.get(token.lower(), []):
                key = (hit.table, hit.column, hit.value)
                if key not in merged_scores:
                    merged_scores[key] = ValueHit(
                        table=hit.table,
                        column=hit.column,
                        value=hit.value,
                        score=hit.score,
                    )
                else:
                    merged_scores[key].score += hit.score
        return sorted(
            merged_scores.values(), key=lambda item: item.score, reverse=True
        )[:top_k]

    def _guess_value_columns(self, table_name: str) -> List[tuple[str, float]]:
        weights = {
            "status": 1.3,
            "category": 1.2,
            "type": 1.2,
            "country": 1.1,
            "segment": 1.0,
            "name": 0.9,
        }
        columns = self.schema_store.get_column_names(table_name)
        ranked_columns: List[tuple[str, float]] = []
        for column in columns:
            ranked_columns.append((column, weights.get(column, 0.7)))
        ranked_columns.sort(key=lambda item: item[1], reverse=True)
        return ranked_columns[: self.max_columns_per_table]

