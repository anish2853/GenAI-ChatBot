from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

from ..stores.schema_store import SchemaStore
from .table_ranking import TableSelection


@dataclass
class JoinPlan:
    tables: List[str]
    joins: List[str]
    join_edges: List[Dict[str, str]]
    primary_table: str


class JoinResolver:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store

    def resolve(self, selection: TableSelection) -> JoinPlan:
        if not selection.candidate_tables:
            tables = list(self.schema_store.tables.keys())[:1]
            return JoinPlan(tables=tables, joins=[], join_edges=[], primary_table=tables[0])

        primary_table = selection.candidate_tables[0]
        final_tables: Set[str] = {primary_table}
        join_edges: List[Dict[str, str]] = []

        for candidate in selection.candidate_tables[1:3]:
            path = self.schema_store.shortest_join_path(primary_table, candidate)
            for foreign_key in path:
                condition = (
                    f"`{foreign_key.source_table}`.`{foreign_key.source_column}` = "
                    f"`{foreign_key.target_table}`.`{foreign_key.target_column}`"
                )
                edge = {
                    "left_table": foreign_key.source_table,
                    "right_table": foreign_key.target_table,
                    "condition": condition,
                }
                if edge not in join_edges:
                    join_edges.append(edge)
                    final_tables.add(foreign_key.source_table)
                    final_tables.add(foreign_key.target_table)

        ordered_tables = [primary_table] + [
            table for table in selection.candidate_tables if table in final_tables and table != primary_table
        ]
        joins = [edge["condition"] for edge in join_edges]
        return JoinPlan(
            tables=ordered_tables,
            joins=joins,
            join_edges=join_edges,
            primary_table=primary_table,
        )

