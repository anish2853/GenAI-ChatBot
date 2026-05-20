from __future__ import annotations

from dataclasses import dataclass
import re
from typing import List, Set

from .sql_generator import GeneratedSQL
from ..stores.schema_store import SchemaStore


@dataclass
class ValidatedSQL:
    sql_text: str


class SQLValidator:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store

    def validate(self, generated: GeneratedSQL) -> ValidatedSQL:
        sql = generated.sql_text.strip().rstrip(";") + ";"
        if not sql.lower().startswith("select"):
            raise ValueError("Only SELECT queries are allowed.")
        self._validate_tables(sql)
        self._validate_columns(sql)
        if not re.search(r"\bLIMIT\s+\d+\b", sql, flags=re.IGNORECASE):
            sql = sql[:-1] + "\nLIMIT 20;"
        return ValidatedSQL(sql_text=sql)

    def repair(self, generated: GeneratedSQL, fallback_table: str) -> GeneratedSQL:
        fallback_sql = f"SELECT * FROM `{fallback_table}` LIMIT 20;"
        return GeneratedSQL(
            sql_text=fallback_sql,
            description="Fallback SQL generated after validation failure.",
            selected_table=fallback_table,
            selected_columns=["*"],
        )

    def _validate_tables(self, sql: str) -> None:
        referenced_tables = set(re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`\.", sql))
        from_tables = set(re.findall(r"(?:FROM|JOIN)\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?", sql, flags=re.IGNORECASE))
        all_tables: Set[str] = referenced_tables | from_tables
        for table_name in all_tables:
            if not self.schema_store.has_table(table_name):
                raise ValueError(f"Unknown table referenced: {table_name}")

    def _validate_columns(self, sql: str) -> None:
        qualified_columns: List[tuple[str, str]] = re.findall(
            r"`([a-zA-Z_][a-zA-Z0-9_]*)`\.`([a-zA-Z_][a-zA-Z0-9_]*)`", sql
        )
        for table_name, column_name in qualified_columns:
            if not self.schema_store.has_column(table_name, column_name):
                raise ValueError(
                    f"Unknown column referenced: {table_name}.{column_name}"
                )

