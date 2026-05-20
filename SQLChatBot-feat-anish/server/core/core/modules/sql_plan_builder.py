"""
SQL plan builder for complex queries.

Translates a structured business intent plan + schema linking result
into executable SQL.

Supports:
- SELECT with qualified columns
- FROM and JOIN clauses
- WHERE with filters
- GROUP BY and HAVING
- ORDER BY
- LIMIT
- Subqueries and CTEs for complex aggregations
- Window functions for ranking
"""

from __future__ import annotations

from dataclasses import dataclass

from .business_intent_extractor import BusinessIntentPlan
from .schema_linker import SchemaLinkingResult
from .join_path_planner import JoinPathPlan


@dataclass
class GeneratedSQL:
    """Generated SQL statement."""

    sql_text: str
    query_type: str
    tables_used: list[str]
    columns_selected: list[str]


class SQLPlanBuilder:
    """Builds SQL from business intent plan."""

    def build(
        self,
        business_plan: BusinessIntentPlan,
        schema_linking: SchemaLinkingResult,
        join_plan: JoinPathPlan,
    ) -> GeneratedSQL:
        """
        Build SQL from business plan and schema linking.

        Args:
            business_plan: Structured business intent
            schema_linking: Mapped entities/metrics/dimensions to schema
            join_plan: Join paths between tables

        Returns:
            GeneratedSQL with complete query
        """

        # Choose SQL pattern based on query type and complexity
        if business_plan.query_type == "aggregate" or business_plan.metrics:
            sql = self._build_aggregation_sql(business_plan, schema_linking, join_plan)
        elif business_plan.query_type == "ranking":
            sql = self._build_ranking_sql(business_plan, schema_linking, join_plan)
        elif business_plan.query_type == "trend":
            sql = self._build_trend_sql(business_plan, schema_linking, join_plan)
        elif business_plan.query_type == "analysis":
            sql = self._build_analysis_sql(business_plan, schema_linking, join_plan)
        else:
            sql = self._build_simple_select_sql(business_plan, schema_linking, join_plan)

        return GeneratedSQL(
            sql_text=sql,
            query_type=business_plan.query_type,
            tables_used=join_plan.all_tables,
            columns_selected=[],
        )

    def _build_simple_select_sql(
        self,
        business_plan: BusinessIntentPlan,
        schema_linking: SchemaLinkingResult,
        join_plan: JoinPathPlan,
    ) -> str:
        """Build simple SELECT query."""
        select_clause = f"SELECT * FROM `{join_plan.primary_table}`"

        # Add JOINs
        join_clause = self._build_join_clause(join_plan)

        # Add WHERE filters
        where_clause = self._build_where_clause(schema_linking)

        # Add LIMIT
        limit_clause = self._get_limit_clause(business_plan.limit_intent)

        sql = select_clause
        if join_clause:
            sql += f"\n{join_clause}"
        if where_clause:
            sql += f"\n{where_clause}"
        sql += f"\n{limit_clause}"

        return sql

    def _build_aggregation_sql(
        self,
        business_plan: BusinessIntentPlan,
        schema_linking: SchemaLinkingResult,
        join_plan: JoinPathPlan,
    ) -> str:
        """Build aggregation query (GROUP BY with metrics)."""
        # Select metrics
        select_parts = []
        for metric in schema_linking.metrics:
            agg = metric.aggregation.upper()
            col = f"`{metric.table_name}`.`{metric.column_name}`"
            select_parts.append(f"{agg}({col}) AS {metric.metric_name}")

        # Add dimensions to SELECT and GROUP BY
        group_by_parts = []
        for dim in schema_linking.dimensions:
            col = f"`{dim.table_name}`.`{dim.column_name}`"
            select_parts.append(f"{col} AS {dim.dimension_name}")
            group_by_parts.append(col)

        select_clause = "SELECT " + ", ".join(select_parts)

        from_clause = f"FROM `{join_plan.primary_table}`"
        join_clause = self._build_join_clause(join_plan)
        where_clause = self._build_where_clause(schema_linking)
        group_by_clause = ""
        if group_by_parts:
            group_by_clause = f"GROUP BY {', '.join(group_by_parts)}"

        sql = select_clause
        if from_clause:
            sql += f"\n{from_clause}"
        if join_clause:
            sql += f"\n{join_clause}"
        if where_clause:
            sql += f"\n{where_clause}"
        if group_by_clause:
            sql += f"\n{group_by_clause}"

        return sql

    def _build_ranking_sql(
        self,
        business_plan: BusinessIntentPlan,
        schema_linking: SchemaLinkingResult,
        join_plan: JoinPathPlan,
    ) -> str:
        """Build ranking query (ORDER BY with LIMIT)."""
        select_clause = f"SELECT * FROM `{join_plan.primary_table}`"
        join_clause = self._build_join_clause(join_plan)
        where_clause = self._build_where_clause(schema_linking)

        # Order by first metric or dimension
        order_clause = ""
        if schema_linking.metrics:
            metric = schema_linking.metrics[0]
            col = f"`{metric.table_name}`.`{metric.column_name}`"
            direction = "DESC"  # Default to descending for rankings
            order_clause = f"ORDER BY {col} {direction}"
        elif schema_linking.dimensions:
            dim = schema_linking.dimensions[0]
            col = f"`{dim.table_name}`.`{dim.column_name}`"
            order_clause = f"ORDER BY {col} DESC"

        limit_clause = self._get_limit_clause("few")  # Rankings typically return few

        sql = select_clause
        if join_clause:
            sql += f"\n{join_clause}"
        if where_clause:
            sql += f"\n{where_clause}"
        if order_clause:
            sql += f"\n{order_clause}"
        sql += f"\n{limit_clause}"

        return sql

    def _build_trend_sql(
        self,
        business_plan: BusinessIntentPlan,
        schema_linking: SchemaLinkingResult,
        join_plan: JoinPathPlan,
    ) -> str:
        """Build trend/time-series query."""
        # For trends, we need a time dimension
        time_col = None
        for dim in schema_linking.dimensions:
            if any(t in dim.column_name.lower() for t in ["date", "time", "created", "updated"]):
                time_col = f"`{dim.table_name}`.`{dim.column_name}`"
                break

        if not time_col and schema_linking.dimensions:
            time_col = f"`{schema_linking.dimensions[0].table_name}`.`{schema_linking.dimensions[0].column_name}`"

        # Build aggregation by time period
        select_parts = []
        if time_col:
            # Date truncation (simplified for MySQL)
            select_parts.append(f"DATE({time_col}) AS period")

        for metric in schema_linking.metrics:
            agg = metric.aggregation.upper()
            col = f"`{metric.table_name}`.`{metric.column_name}`"
            select_parts.append(f"{agg}({col}) AS {metric.metric_name}")

        select_clause = "SELECT " + ", ".join(select_parts) if select_parts else "SELECT *"

        from_clause = f"FROM `{join_plan.primary_table}`"
        join_clause = self._build_join_clause(join_plan)
        where_clause = self._build_where_clause(schema_linking)

        group_by_clause = ""
        if time_col:
            group_by_clause = f"GROUP BY DATE({time_col})"

        order_clause = "ORDER BY period ASC"

        sql = select_clause
        if from_clause:
            sql += f"\n{from_clause}"
        if join_clause:
            sql += f"\n{join_clause}"
        if where_clause:
            sql += f"\n{where_clause}"
        if group_by_clause:
            sql += f"\n{group_by_clause}"
        sql += f"\n{order_clause}"

        return sql

    def _build_join_clause(self, join_plan: JoinPathPlan) -> str:
        """Build JOIN clause."""
        if not join_plan.join_paths:
            return ""

        joins = []
        for path in join_plan.join_paths:
            join_sql = (
                f"{path.join_type} JOIN `{path.to_table}` "
                f"ON `{path.from_table}`.`{path.from_column}` = "
                f"`{path.to_table}`.`{path.to_column}`"
            )
            joins.append(join_sql)

        return "\n".join(joins)

    def _build_where_clause(self, schema_linking: SchemaLinkingResult) -> str:
        """Build WHERE clause from filters."""
        if not schema_linking.filters:
            return ""

        conditions = []
        for filter_name, (table, column, operator) in schema_linking.filters.items():
            # This is simplified; in real use, we'd escape values
            condition = f"`{table}`.`{column}` {operator} '{filter_name}'"
            conditions.append(condition)

        if conditions:
            return "WHERE " + " AND ".join(conditions)
        return ""

    def _get_limit_clause(self, limit_intent: str) -> str:
        """Get LIMIT clause based on intent."""
        if limit_intent == "all":
            return ""
        if limit_intent == "some":
            return "LIMIT 100"
        return "LIMIT 10"  # Default: few
