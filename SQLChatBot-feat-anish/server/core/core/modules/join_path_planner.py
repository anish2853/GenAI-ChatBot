"""
Join path planner for complex queries.

Resolves join paths between tables using:
1. Foreign key relationships
2. Shared ID column patterns
3. Semantic similarity of column names
4. Shortest path algorithm

Supports:
- INNER JOIN for detail/transaction tables
- LEFT JOIN for entity/reporting tables
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ..stores.schema_store import SchemaStore


@dataclass
class JoinPath:
    """A join path between two tables."""

    from_table: str
    to_table: str
    from_column: str
    to_column: str
    join_type: str  # "INNER" or "LEFT"


@dataclass
class JoinPathPlan:
    """Complete join plan for a complex query."""

    primary_table: str
    join_paths: list[JoinPath]
    all_tables: list[str]
    join_graph: dict[str, list[tuple[str, str, str]]]  # table -> [(other_table, from_col, to_col)]


class JoinPathPlanner:
    """Plans join paths between tables."""

    def __init__(self, schema_store: SchemaStore):
        self.schema_store = schema_store

    def plan(
        self,
        primary_table: str,
        target_tables: list[str],
        join_hints: list[tuple[str, str]] = None,
    ) -> JoinPathPlan:
        """
        Plan join paths from primary table to target tables.

        Args:
            primary_table: Starting table
            target_tables: Tables to join with
            join_hints: Optional hints for join order/direction

        Returns:
            JoinPathPlan with join paths and join graph
        """

        if not target_tables:
            return JoinPathPlan(
                primary_table=primary_table,
                join_paths=[],
                all_tables=[primary_table],
                join_graph={},
            )

        # Ensure primary table is included
        all_tables = [primary_table]
        for table in target_tables:
            if table not in all_tables:
                all_tables.append(table)

        # Build join graph
        join_graph = self._build_join_graph()

        # Find join paths
        join_paths = []
        for target_table in target_tables:
            if target_table == primary_table:
                continue

            path = self._find_join_path(primary_table, target_table, join_graph)
            if path:
                join_paths.append(path)

        return JoinPathPlan(
            primary_table=primary_table,
            join_paths=join_paths,
            all_tables=all_tables,
            join_graph=join_graph,
        )

    def _build_join_graph(self) -> dict[str, list[tuple[str, str, str]]]:
        """Build join graph from schema."""
        graph = {}

        for table_name, table in self.schema_store.tables.items():
            graph[table_name] = []

            # 1. Foreign key relationships
            for column in table.columns:
                if column.foreign_key:
                    fk_table, fk_column = column.foreign_key
                    graph[table_name].append((fk_table, column.name, fk_column))

            # 2. Shared ID patterns (fallback)
            for other_table_name in self.schema_store.tables.keys():
                if other_table_name == table_name:
                    continue

                # Check for shared _id columns
                for col1 in table.columns:
                    for col2 in self.schema_store.tables[other_table_name].columns:
                        if col1.name == col2.name and col1.name.endswith("_id"):
                            # Only add if not already in FKs
                            if not any(
                                path[0] == other_table_name
                                for path in graph[table_name]
                            ):
                                graph[table_name].append(
                                    (other_table_name, col1.name, col2.name)
                                )

        return graph

    def _find_join_path(
        self,
        from_table: str,
        to_table: str,
        join_graph: dict[str, list[tuple[str, str, str]]],
    ) -> Optional[JoinPath]:
        """Find join path between two tables using BFS."""
        if from_table not in join_graph or to_table not in join_graph:
            return None

        # BFS to find shortest path
        queue = [(from_table, None, None, None)]
        visited = {from_table}

        while queue:
            current_table, prev_table, from_col, to_col = queue.pop(0)

            if current_table == to_table:
                # Found target
                if prev_table is None:
                    return None
                join_type = self._infer_join_type(prev_table, current_table)
                return JoinPath(
                    from_table=prev_table,
                    to_table=current_table,
                    from_column=from_col,
                    to_column=to_col,
                    join_type=join_type,
                )

            # Explore neighbors
            for next_table, from_col_name, to_col_name in join_graph.get(current_table, []):
                if next_table not in visited:
                    visited.add(next_table)
                    queue.append((next_table, current_table, from_col_name, to_col_name))

        return None

    def _infer_join_type(self, from_table: str, to_table: str) -> str:
        """Infer join type: INNER or LEFT."""
        # Detail tables (transactions, logs, details) -> INNER JOIN
        detail_suffixes = (
            "_details",
            "_items",
            "_lines",
            "_entries",
            "_transactions",
            "_logs",
            "_history",
        )

        # If from_table is detail, use INNER (match details to entities)
        # If to_table is detail, use INNER (add details to entities)
        # Otherwise use LEFT (preserve entities with no related records)

        from_is_detail = any(
            from_table.lower().endswith(suffix) for suffix in detail_suffixes
        )
        to_is_detail = any(
            to_table.lower().endswith(suffix) for suffix in detail_suffixes
        )

        if from_is_detail or to_is_detail:
            return "INNER"

        return "LEFT"
