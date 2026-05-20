from __future__ import annotations

from typing import Any, Dict

from .entity_value_extractor import QueryIntent
from .table_ranking import TableSelection
from .join_resolver import JoinPlan
from .sql_generator import GeneratedSQL
from .executor import ExecutionResult


class ResultFormatter:
    def format(
        self,
        intent: QueryIntent,
        selection: TableSelection,
        join_plan: JoinPlan,
        generated_sql: GeneratedSQL,
        execution_result: ExecutionResult,
    ) -> Dict[str, Any]:
        table_name = join_plan.tables[0] if join_plan.tables else "demo_table"
        explanation = (
            f"Queried `{table_name}`"
            f" and returned {len(execution_result.rows)} rows."
        )

        return {
            "columns": execution_result.columns,
            "rows": execution_result.rows,
            "explanation": explanation,
            "sql": generated_sql.sql_text,
        }

