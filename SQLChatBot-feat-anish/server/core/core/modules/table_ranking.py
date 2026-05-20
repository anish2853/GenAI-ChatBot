from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from ..stores.schema_store import SchemaStore, TableMeta
from .entity_value_extractor import QueryIntent
from .hybrid_retrieval import RetrievalResults


@dataclass
class TableSelection:
    candidate_tables: List[str]
    candidate_columns_by_table: Dict[str, List[str]]
    table_scores: Dict[str, float]
    matched_value_columns: Dict[str, List[str]]


class TableRankingEngine:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store
        self.max_candidate_tables = 5

    def rank(
        self, intent: QueryIntent, results: RetrievalResults
    ) -> TableSelection:
        fused_scores: Dict[str, float] = {table_name: 0.0 for table_name in self.schema_store.tables}
        matched_value_columns: Dict[str, List[str]] = {}

        bm25_map = self._normalize(results.bm25_candidates)
        dense_map = self._normalize(results.dense_candidates)

        value_map: Dict[str, float] = {}
        for hit in results.value_candidates:
            value_map[hit.table] = value_map.get(hit.table, 0.0) + hit.score
            matched_value_columns.setdefault(hit.table, [])
            if hit.column not in matched_value_columns[hit.table]:
                matched_value_columns[hit.table].append(hit.column)
        value_map = self._normalize(list(value_map.items()))

        for table_name, table in self.schema_store.tables.items():
            entity_score = self._entity_match_score(table_name, intent)
            semantic_score = dense_map.get(table_name, 0.0)
            keyword_score = bm25_map.get(table_name, 0.0)
            value_score = value_map.get(table_name, 0.0)
            penalty = self._penalty_score(table_name, table)
            fused_scores[table_name] = (
                0.35 * value_score
                + 0.25 * entity_score
                + 0.20 * semantic_score
                + 0.15 * keyword_score
                + 0.05 * self._joinability_score(table_name)
                - penalty
            )

        ranked_tables = sorted(
            fused_scores.items(), key=lambda item: item[1], reverse=True
        )
        candidate_limit = self._candidate_limit(intent)
        top_tables = [table_name for table_name, _ in ranked_tables[:candidate_limit]]
        candidate_columns: Dict[str, List[str]] = {}
        for table_name in top_tables:
            table: TableMeta = self.schema_store.tables[table_name]
            preferred_columns = matched_value_columns.get(table_name, [])
            remaining = [
                column.name for column in table.columns if column.name not in preferred_columns
            ]
            candidate_columns[table_name] = preferred_columns + remaining

        return TableSelection(
            candidate_tables=top_tables,
            candidate_columns_by_table=candidate_columns,
            table_scores=fused_scores,
            matched_value_columns=matched_value_columns,
        )

    def _candidate_limit(self, intent: QueryIntent) -> int:
        if intent.value_tokens:
            return min(4, self.max_candidate_tables)
        if intent.entity_tokens:
            return self.max_candidate_tables
        return min(3, self.max_candidate_tables)

    def _normalize(self, scores: List[Tuple[str, float]]) -> Dict[str, float]:
        if not scores:
            return {}
        values = [score for _, score in scores]
        min_value = min(values)
        max_value = max(values)
        if max_value == min_value:
            return {name: 1.0 for name, _ in scores}
        return {
            name: (score - min_value) / (max_value - min_value)
            for name, score in scores
        }

    def _entity_match_score(self, table_name: str, intent: QueryIntent) -> float:
        table = self.schema_store.get_table(table_name)
        if not table:
            return 0.0
        tokens = {table_name.lower().replace("_", " ")}
        tokens.update(column.name.lower() for column in table.columns)
        score = 0.0
        for entity in intent.entity_tokens + intent.value_tokens:
            if entity in tokens:
                score += 1.0
            elif entity.rstrip("s") in table_name:
                score += 0.75
        return min(score / max(len(intent.entity_tokens) + len(intent.value_tokens), 1), 1.0)

    def _joinability_score(self, table_name: str) -> float:
        relation_count = len(self.schema_store.get_foreign_keys_for_table(table_name))
        return min(relation_count / 3.0, 1.0)

    def _penalty_score(self, table_name: str, table: TableMeta) -> float:
        lower_name = table_name.lower()
        history_penalty = 0.25 if any(
            token in lower_name for token in ("log", "logs", "history", "audit", "event")
        ) else 0.0
        low_signal_penalty = 0.10 if len(table.columns) <= 2 else 0.0
        oversized_bridge_penalty = 0.10 if (
            table.row_count_estimate > 500000 and len(table.columns) <= 4
        ) else 0.0
        return history_penalty + low_signal_penalty + oversized_bridge_penalty

