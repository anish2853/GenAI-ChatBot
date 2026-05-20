"""
Schema linker for complex queries.

Maps business intent plan items (entities, metrics, dimensions, filters)
to actual tables and columns in the database schema.

Uses:
- Table/column name similarity
- Semantic embedding similarity
- Sample values from the value index
- Foreign key relationships
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..stores.schema_store import SchemaStore, ColumnMeta


@dataclass
class LinkedEntity:
    """A business entity linked to a table."""

    entity_name: str  # "employee", "department"
    table_name: str  # "employees", "depts"
    confidence: float  # 0.0-1.0


@dataclass
class LinkedMetric:
    """A business metric linked to a column."""

    metric_name: str  # "total_revenue"
    table_name: str
    column_name: str
    aggregation: str  # "sum", "count", "avg", "max", "min"
    confidence: float


@dataclass
class LinkedDimension:
    """A business dimension linked to a column."""

    dimension_name: str  # "department"
    table_name: str
    column_name: str
    confidence: float


@dataclass
class SchemaLinkingResult:
    """Result of schema linking."""

    entities: list[LinkedEntity]
    metrics: list[LinkedMetric]
    dimensions: list[LinkedDimension]
    filters: dict[str, tuple[str, str, str]]  # filter_name -> (table, column, operator)
    join_hints: list[tuple[str, str]]  # (table1, table2) pairs to join


class SchemaLinker:
    """Links business concepts to database schema."""

    def __init__(self, schema_store: SchemaStore, embedding_index=None):
        self.schema_store = schema_store
        self.embedding_index = embedding_index

    def link(
        self,
        subject_entities: list[str],
        metrics: list[str],
        dimensions: list[str],
        filters: dict[str, str],
    ) -> SchemaLinkingResult:
        """
        Link business concepts to schema.

        Args:
            subject_entities: List of entities (e.g., ['employee', 'department'])
            metrics: List of metric names (e.g., ['count', 'sum'])
            dimensions: List of dimension names (e.g., ['department', 'date'])
            filters: Dict of filter conditions (e.g., {'status': 'active'})

        Returns:
            SchemaLinkingResult with mapped tables/columns
        """

        # Link entities to tables
        linked_entities = [
            self._link_entity(entity) for entity in subject_entities
        ]

        # Link metrics to columns
        linked_metrics = [
            self._link_metric(metric) for metric in metrics
        ]

        # Link dimensions to columns
        linked_dimensions = [
            self._link_dimension(dim) for dim in dimensions
        ]

        # Link filters to columns
        linked_filters = self._link_filters(filters)

        # Generate join hints from entities
        join_hints = self._generate_join_hints(linked_entities)

        return SchemaLinkingResult(
            entities=linked_entities,
            metrics=linked_metrics,
            dimensions=linked_dimensions,
            filters=linked_filters,
            join_hints=join_hints,
        )

    def _link_entity(self, entity: str) -> LinkedEntity:
        """Link an entity to a table."""
        entity_lower = entity.lower()

        # Try exact match first
        for table_name in self.schema_store.tables.keys():
            if entity_lower == table_name.lower():
                return LinkedEntity(entity, table_name, 1.0)

        # Try partial match (entity in table name or vice versa)
        best_match = None
        best_score = 0.0
        for table_name in self.schema_store.tables.keys():
            score = self._string_similarity(entity_lower, table_name.lower())
            if score > best_score:
                best_score = score
                best_match = table_name

        if best_match and best_score > 0.5:
            return LinkedEntity(entity, best_match, best_score)

        # If no good match, return the entity as-is (might fail later)
        return LinkedEntity(entity, entity, 0.3)

    def _link_metric(self, metric: str) -> LinkedMetric:
        """Link a metric to a column."""
        metric_lower = metric.lower()

        # Map metric names to aggregations and column patterns
        metric_map = {
            "count": ("count", ["id", "count"]),
            "total": ("sum", ["total", "sum", "amount"]),
            "sum": ("sum", ["total", "sum", "amount"]),
            "average": ("avg", ["average", "avg", "mean"]),
            "avg": ("avg", ["average", "avg", "mean"]),
            "max": ("max", ["max", "maximum"]),
            "min": ("min", ["min", "minimum"]),
            "revenue": ("sum", ["revenue"]),
            "cost": ("sum", ["cost"]),
            "sales": ("sum", ["sales"]),
        }

        aggregation, col_patterns = metric_map.get(metric_lower, ("count", ["id"]))

        # Find best column in any table
        best_match = None
        best_score = 0.0
        best_table = None

        for table_name, table in self.schema_store.tables.items():
            for column in table.columns:
                col_lower = column.name.lower()
                score = self._string_similarity(metric_lower, col_lower)
                if score > best_score:
                    best_score = score
                    best_match = column.name
                    best_table = table_name

        if best_match and best_table and best_score > 0.4:
            return LinkedMetric(metric, best_table, best_match, aggregation, best_score)

        # Fallback: use first ID column found
        for table_name, table in self.schema_store.tables.items():
            for column in table.columns:
                if column.name.lower() == "id":
                    return LinkedMetric(metric, table_name, column.name, aggregation, 0.3)

        # Last resort
        return LinkedMetric(metric, "unknown", "id", aggregation, 0.1)

    def _link_dimension(self, dimension: str) -> LinkedDimension:
        """Link a dimension to a column."""
        dim_lower = dimension.lower()

        # Search for best matching column
        best_match = None
        best_score = 0.0
        best_table = None

        for table_name, table in self.schema_store.tables.items():
            for column in table.columns:
                col_lower = column.name.lower()
                score = self._string_similarity(dim_lower, col_lower)
                if score > best_score:
                    best_score = score
                    best_match = column.name
                    best_table = table_name

        if best_match and best_table and best_score > 0.4:
            return LinkedDimension(dimension, best_table, best_match, best_score)

        # Fallback: use first non-ID column
        for table_name, table in self.schema_store.tables.items():
            for column in table.columns:
                if column.name.lower() != "id":
                    return LinkedDimension(dimension, table_name, column.name, 0.3)

        return LinkedDimension(dimension, "unknown", dimension, 0.1)

    def _link_filters(self, filters: dict[str, str]) -> dict[str, tuple[str, str, str]]:
        """Link filter conditions to columns and operators."""
        linked = {}

        for filter_name, filter_value in filters.items():
            # Try to find column that matches filter name
            best_table = None
            best_column = None
            best_score = 0.0

            for table_name, table in self.schema_store.tables.items():
                for column in table.columns:
                    score = self._string_similarity(filter_name.lower(), column.name.lower())
                    if score > best_score:
                        best_score = score
                        best_table = table_name
                        best_column = column.name

            if best_table and best_column:
                operator = "="  # Default to equality; could infer from filter_value
                linked[filter_name] = (best_table, best_column, operator)

        return linked

    def _generate_join_hints(self, linked_entities: list[LinkedEntity]) -> list[tuple[str, str]]:
        """Generate join hints from linked entities."""
        join_hints = []

        if len(linked_entities) <= 1:
            return join_hints

        # Sort entities by table name for consistent ordering
        tables = sorted([e.table_name for e in linked_entities if e.confidence > 0.3])

        # Create pairs for joining
        for i in range(len(tables) - 1):
            join_hints.append((tables[i], tables[i + 1]))

        return join_hints

    def _string_similarity(self, s1: str, s2: str) -> float:
        """Simple string similarity score (0.0-1.0)."""
        # Exact match
        if s1 == s2:
            return 1.0

        # Substring match
        if s1 in s2 or s2 in s1:
            return 0.8

        # Common prefix
        common_prefix = 0
        for i, (c1, c2) in enumerate(zip(s1, s2)):
            if c1 == c2:
                common_prefix += 1
            else:
                break

        if common_prefix > 0:
            return common_prefix / max(len(s1), len(s2))

        # No match
        return 0.0
