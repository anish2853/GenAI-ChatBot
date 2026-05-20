from __future__ import annotations

from dataclasses import dataclass
from typing import List

from ..stores.schema_store import SchemaStore
from .entity_value_extractor import QueryIntent
from .table_ranking import TableSelection
from .join_resolver import JoinPlan


@dataclass
class GeneratedSQL:
    sql_text: str
    description: str
    selected_table: str
    selected_columns: List[str]


class SQLGenerator:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store

    def generate(
        self,
        intent: QueryIntent,
        selection: TableSelection,
        join_plan: JoinPlan,
    ) -> GeneratedSQL:
        table = join_plan.primary_table if join_plan.tables else next(iter(self.schema_store.tables))
        select_columns = self._build_select_columns(table, intent, selection)
        join_clauses = self._build_join_clauses(join_plan)
        where_clauses = self._build_where_clauses(intent, selection, join_plan)
        group_by = self._build_group_by(intent, table, select_columns)
        order_by = self._build_order_by(intent, table, select_columns)
        limit = max(1, min(intent.limit, 100))

        sql_parts = [
            f"SELECT {', '.join(select_columns)}",
            f"FROM `{table}`",
        ]
        sql_parts.extend(join_clauses)
        if where_clauses:
            sql_parts.append("WHERE " + " AND ".join(where_clauses))
        if group_by:
            sql_parts.append(group_by)
        if order_by:
            sql_parts.append(order_by)
        sql_parts.append(f"LIMIT {limit}")

        return GeneratedSQL(
            sql_text="\n".join(sql_parts) + ";",
            description=f"Generated SQL over `{table}` with constrained joins and filters.",
            selected_table=table,
            selected_columns=select_columns,
        )

    def _build_select_columns(
        self,
        table_name: str,
        intent: QueryIntent,
        selection: TableSelection,
    ) -> List[str]:
        if "count" in intent.aggregation_hints:
            return [f"COUNT(*) AS `row_count`"]
        if "sum" in intent.aggregation_hints:
            metric = self.schema_store.get_metric_column(table_name) or "id"
            if self.schema_store.has_column(table_name, "status"):
                return [
                    f"`{table_name}`.`status`",
                    f"SUM(`{table_name}`.`{metric}`) AS `total_{metric}`",
                ]
            return [f"SUM(`{table_name}`.`{metric}`) AS `total_{metric}`"]
        if "avg" in intent.aggregation_hints:
            metric = self.schema_store.get_metric_column(table_name) or "id"
            if self.schema_store.has_column(table_name, "status"):
                return [
                    f"`{table_name}`.`status`",
                    f"AVG(`{table_name}`.`{metric}`) AS `avg_{metric}`",
                ]
            return [f"AVG(`{table_name}`.`{metric}`) AS `avg_{metric}`"]

        columns = selection.candidate_columns_by_table.get(table_name, [])
        if not columns:
            columns = self.schema_store.get_column_names(table_name)
        return [f"`{table_name}`.`{column}`" for column in columns[:5]]

    def _build_join_clauses(self, join_plan: JoinPlan) -> List[str]:
        clauses: List[str] = []
        added_tables = {join_plan.primary_table}
        for edge in join_plan.join_edges:
            if edge["left_table"] in added_tables and edge["right_table"] not in added_tables:
                join_table = edge["right_table"]
            elif edge["right_table"] in added_tables and edge["left_table"] not in added_tables:
                join_table = edge["left_table"]
            else:
                join_table = edge["right_table"]
            if join_table not in added_tables:
                clauses.append(f"JOIN `{join_table}` ON {edge['condition']}")
                added_tables.add(join_table)
        return clauses

    def _build_where_clauses(
        self, intent: QueryIntent, selection: TableSelection, join_plan: JoinPlan
    ) -> List[str]:
        clauses: List[str] = []
        prioritized_tables = [join_plan.primary_table] + [
            table_name for table_name in join_plan.tables if table_name != join_plan.primary_table
        ]
        for table_name in prioritized_tables:
            columns = selection.matched_value_columns.get(table_name, [])
            if table_name not in join_plan.tables:
                continue
            for token in intent.value_tokens:
                for column_name in columns[:2]:
                    clauses.append(
                        f"LOWER(`{table_name}`.`{column_name}`) = '{token.lower()}'"
                    )
                    break
                if clauses:
                    return clauses[:3]
        return clauses

    def _build_group_by(
        self, intent: QueryIntent, table_name: str, select_columns: List[str]
    ) -> str:
        if any(hint in intent.aggregation_hints for hint in ("sum", "avg")):
            if self.schema_store.has_column(table_name, "status"):
                return f"GROUP BY `{table_name}`.`status`"
        return ""

    def _build_order_by(
        self, intent: QueryIntent, table_name: str, select_columns: List[str]
    ) -> str:
        if intent.sort_hint == "latest":
            date_column = self.schema_store.get_preferred_date_column(table_name)
            if date_column:
                return f"ORDER BY `{table_name}`.`{date_column}` DESC"
        if "top" in intent.aggregation_hints or "sum" in intent.aggregation_hints:
            alias = ""
            for column in reversed(select_columns):
                if " AS " in column:
                    alias = column.split(" AS ")[-1]
                    break
            if alias:
                return f"ORDER BY {alias} DESC"
        date_column = self.schema_store.get_preferred_date_column(table_name)
        if date_column:
            return f"ORDER BY `{table_name}`.`{date_column}` DESC"
        return ""

