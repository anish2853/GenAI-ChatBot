from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from math import sqrt
from typing import Any, Dict, List
import re

from .db import DatabaseService
from .models import IndexStatus, SchemaColumn, ValueSample


class IndexingService:
    def __init__(self, db_service: DatabaseService) -> None:
        self.db_service = db_service
        self.schema_columns: List[SchemaColumn] = []
        self.schema_by_table: Dict[str, List[SchemaColumn]] = {}
        self.value_index: Dict[str, List[ValueSample]] = defaultdict(list)
        self.embedding_index: Dict[str, Counter[str]] = {}
        self.foreign_keys: List[Dict[str, Any]] = []
        self.index_status = IndexStatus()

    def refresh_schema(self) -> IndexStatus:
        schema_rows = self.db_service.fetch_schema()
        self.foreign_keys = self.db_service.fetch_foreign_keys()
        self.schema_columns = [
            SchemaColumn(
                table_name=row["table_name"],
                column_name=row["column_name"],
                data_type=row["data_type"],
            )
            for row in schema_rows
        ]
        grouped: Dict[str, List[SchemaColumn]] = defaultdict(list)
        for column in self.schema_columns:
            grouped[column.table_name].append(column)
        self.schema_by_table = dict(grouped)
        self.index_status = IndexStatus.from_counts(
            total_tables=len(self.schema_by_table),
            indexed_tables=0,
            rows_indexed=0,
        )
        return self.index_status

    def build_indices(self, sample_limit: int = 50) -> IndexStatus:
        rows_indexed = 0
        self.value_index = defaultdict(list)
        self.embedding_index = {}
        max_workers = min(8, max(len(self.schema_by_table), 1))
        futures = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for table_name, columns in self.schema_by_table.items():
                futures.append(
                    executor.submit(
                        self._build_table_index,
                        table_name,
                        columns,
                        sample_limit,
                    )
                )
            for future in as_completed(futures):
                try:
                    table_name, table_value_map, token_counter, sampled_count = future.result()
                except Exception:
                    # Skip failed table indexing and continue with others.
                    continue
                rows_indexed += sampled_count
                self.embedding_index[table_name] = token_counter
                for normalized_value, value_samples in table_value_map.items():
                    self.value_index[normalized_value].extend(value_samples)

        self.index_status = IndexStatus.from_counts(
            total_tables=len(self.schema_by_table),
            indexed_tables=len(self.embedding_index),
            rows_indexed=rows_indexed,
        )
        return self.index_status

    def get_schema_summary(self, table_name: str) -> str:
        columns = self.schema_by_table.get(table_name, [])
        column_names = ", ".join(column.column_name for column in columns[:20])
        return f"Table {table_name} columns: {column_names}"

    def lexical_search(self, query_tokens: List[str], top_k: int = 15) -> List[tuple[str, float]]:
        scores: Dict[str, float] = {}
        normalized_query_tokens = self._expand_tokens(query_tokens)
        for table_name, columns in self.schema_by_table.items():
            table_terms = self._tokenize_identifier(table_name)
            column_terms = set()
            for column in columns:
                column_terms.update(self._tokenize_identifier(column.column_name))
            score = 0.0
            for token in normalized_query_tokens:
                if token in table_terms:
                    score += 2.0
                if token in column_terms:
                    score += 1.0
            if score > 0:
                scores[table_name] = score
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def semantic_search(self, query_tokens: List[str], top_k: int = 15) -> List[tuple[str, float]]:
        query_vector = Counter(self._expand_tokens(query_tokens))
        scores: Dict[str, float] = {}
        for table_name, table_vector in self.embedding_index.items():
            similarity = self._cosine_similarity(query_vector, table_vector)
            if similarity > 0:
                scores[table_name] = similarity
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def _build_table_index(
        self,
        table_name: str,
        columns: List[SchemaColumn],
        sample_limit: int,
    ) -> tuple[str, Dict[str, List[ValueSample]], Counter[str], int]:
        sampled_count = 0
        table_value_map: Dict[str, List[ValueSample]] = defaultdict(list)
        document_tokens: List[str] = [table_name.lower().replace("_", " ")]
        document_tokens.extend(column.column_name.lower().replace("_", " ") for column in columns)
        sampled_columns = self._select_value_columns(columns)
        for column in sampled_columns:
            try:
                values = self.db_service.sample_distinct_values(
                    table_name=table_name,
                    column_name=column.column_name,
                    limit=sample_limit,
                )
            except Exception:
                continue
            sampled_count += len(values)
            value_sample = ValueSample(
                table_name=table_name,
                column_name=column.column_name,
                sample_values=values,
            )
            for value in values:
                normalized = value.strip().lower()
                if not normalized:
                    continue
                table_value_map[normalized].append(value_sample)
                document_tokens.extend(normalized.replace("_", " ").split())
        tokenized_document = self._expand_tokens(" ".join(document_tokens).split())
        return table_name, table_value_map, Counter(tokenized_document), sampled_count

    def search_values(self, values: List[str], top_k: int = 15) -> List[tuple[str, float]]:
        scores: Dict[str, float] = defaultdict(float)
        for value in values:
            normalized = value.lower()
            for hit in self.value_index.get(normalized, []):
                scores[hit.table_name] += 1.5
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]

    def get_join_graph(self) -> Dict[str, List[Dict[str, str]]]:
        graph: Dict[str, List[Dict[str, str]]] = defaultdict(list)
        for foreign_key in self.foreign_keys:
            left = foreign_key["table_name"]
            right = foreign_key["referenced_table_name"]
            condition = (
                f"`{left}`.`{foreign_key['column_name']}` = "
                f"`{right}`.`{foreign_key['referenced_column_name']}`"
            )
            graph[left].append({"table": right, "condition": condition})
            graph[right].append({"table": left, "condition": condition})
        return dict(graph)

    def _select_value_columns(self, columns: List[SchemaColumn]) -> List[SchemaColumn]:
        """
        Schema-agnostic value column selection.
        Prioritizes filter-friendly columns by type + generic naming cues, not domain lists.
        """
        scored: List[tuple[float, SchemaColumn]] = []
        for column in columns:
            name = column.column_name.lower()
            dtype = column.data_type.lower()
            score = 0.0

            if dtype in {"varchar", "text", "char", "enum"}:
                score += 2.0
            elif any(token in dtype for token in ("bool", "boolean", "tinyint", "bit")):
                score += 1.5
            elif any(token in dtype for token in ("int", "decimal", "float", "double", "numeric")):
                score += 0.5

            # Generic, schema-wide filter cues.
            if any(token in name for token in ("status", "state", "type", "category", "name", "code")):
                score += 1.5

            # De-prioritize technical identifiers for value matching.
            if name == "id" or name.endswith("_id"):
                score -= 2.5

            if score > 0:
                scored.append((score, column))

        if not scored:
            return []

        scored.sort(key=lambda item: item[0], reverse=True)
        selected: List[SchemaColumn] = []
        seen: set[str] = set()
        for _, column in scored:
            if column.column_name in seen:
                continue
            selected.append(column)
            seen.add(column.column_name)
            if len(selected) >= 8:
                break
        return selected

    def _cosine_similarity(self, left: Counter[str], right: Counter[str]) -> float:
        if not left or not right:
            return 0.0
        overlap = set(left) & set(right)
        numerator = sum(left[token] * right[token] for token in overlap)
        left_norm = sqrt(sum(value * value for value in left.values()))
        right_norm = sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)

    def _tokenize_identifier(self, value: str) -> List[str]:
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", " ", value.lower())
        raw_tokens = [token for token in cleaned.replace("_", " ").split() if token]
        return self._expand_tokens(raw_tokens)

    def _expand_tokens(self, tokens: List[str]) -> List[str]:
        expanded = set()
        for token in tokens:
            normalized = token.strip().lower()
            if not normalized:
                continue
            expanded.add(normalized)
            singular = self._singularize(normalized)
            plural = self._pluralize(normalized)
            expanded.add(singular)
            expanded.add(plural)
        return list(expanded)

    def _singularize(self, token: str) -> str:
        if token.endswith("ies") and len(token) > 3:
            return token[:-3] + "y"
        if token.endswith("ses") and len(token) > 3:
            return token[:-2]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 2:
            return token[:-1]
        return token

    def _pluralize(self, token: str) -> str:
        if token.endswith("y") and len(token) > 1:
            return token[:-1] + "ies"
        if token.endswith("s"):
            return token
        return token + "s"

