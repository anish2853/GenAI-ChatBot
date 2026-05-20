from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass
class SQLValidationResult:
    is_valid: bool
    sql: str
    reason: str = ""


class SQLGuardrails:
    FORBIDDEN_KEYWORDS = (
        "insert",
        "update",
        "delete",
        "drop",
        "alter",
        "truncate",
        "grant",
        "revoke",
        "create",
    )

    def __init__(self, schema_by_table: Dict[str, List[object]]) -> None:
        self.schema_by_table = schema_by_table
        self.allowed_tables = set(schema_by_table.keys())
        self.allowed_columns = {
            table_name: {column.column_name for column in columns}
            for table_name, columns in schema_by_table.items()
        }

    def validate(
        self,
        sql: str,
        max_limit: int = 100,
        enforce_limit: bool = True,
    ) -> SQLValidationResult:
        cleaned_sql = self._normalize_sql(sql)
        lowered = cleaned_sql.lower()

        if not lowered.startswith("select"):
            return SQLValidationResult(False, cleaned_sql, "Only SELECT queries are allowed.")

        for keyword in self.FORBIDDEN_KEYWORDS:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                return SQLValidationResult(False, cleaned_sql, "Unsafe SQL keyword detected.")

        tables = self._extract_tables(cleaned_sql)
        for table_name in tables:
            if table_name not in self.allowed_tables:
                return SQLValidationResult(False, cleaned_sql, f"Unknown table: {table_name}")

        for table_name, column_name in self._extract_qualified_columns(cleaned_sql):
            if table_name not in self.allowed_columns:
                return SQLValidationResult(False, cleaned_sql, f"Unknown table reference: {table_name}")
            if column_name not in self.allowed_columns[table_name]:
                return SQLValidationResult(False, cleaned_sql, f"Unknown column: {table_name}.{column_name}")

        enforced = (
            self._enforce_limit(cleaned_sql, max_limit=max_limit)
            if enforce_limit
            else cleaned_sql
        )
        return SQLValidationResult(True, enforced, "")

    def repair(self, sql: str, fallback_table: str, max_limit: int = 100) -> str:
        cleaned = self._normalize_sql(sql)
        if not cleaned.lower().startswith("select"):
            return f"SELECT * FROM `{fallback_table}` LIMIT {max_limit};"
        repaired = self._enforce_limit(cleaned, max_limit=max_limit)
        return repaired

    def _normalize_sql(self, sql: str) -> str:
        return sql.strip().rstrip(";") + ";"

    def _extract_tables(self, sql: str) -> Set[str]:
        pattern = r"(?:FROM|JOIN)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?"
        return set(re.findall(pattern, sql, flags=re.IGNORECASE))

    def _extract_qualified_columns(self, sql: str) -> List[tuple[str, str]]:
        pattern = r"`([a-zA-Z_][a-zA-Z0-9_]*)`\.`([a-zA-Z_][a-zA-Z0-9_]*)`"
        return re.findall(pattern, sql)

    def _enforce_limit(self, sql: str, max_limit: int = 100) -> str:
        match = re.search(r"\bLIMIT\s+(\d+)\b", sql, flags=re.IGNORECASE)
        if not match:
            return sql[:-1] + f"\nLIMIT {max_limit};"
        current = int(match.group(1))
        if current <= max_limit:
            return sql
        return re.sub(
            r"\bLIMIT\s+\d+\b",
            f"LIMIT {max_limit}",
            sql,
            flags=re.IGNORECASE,
        )

