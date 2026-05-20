from __future__ import annotations

from typing import Any

from .db import DatabaseService


class ValueIndex:
    def __init__(self, schema_loader: Any, db_service: DatabaseService, sample_limit: int = 50):
        self.schema_loader = schema_loader
        self.db_service = db_service
        self.sample_limit = sample_limit
        self.index: list[dict[str, str]] = []
        self._build_index()

    def _build_index(self) -> None:
        for table in self.schema_loader.get_tables():
            for column in self.schema_loader.get_columns(table):
                try:
                    values = self.db_service.sample_distinct_values(
                        table_name=table,
                        column_name=column,
                        limit=self.sample_limit,
                    )
                    for value in values:
                        self.index.append(
                            {
                                "value": str(value),
                                "table": table,
                                "column": column,
                            }
                        )
                except Exception:
                    continue

    def find(self, value: str) -> list[dict[str, str]]:
        return [item for item in self.index if item["value"] == value]

    def get_index(self) -> list[dict[str, str]]:
        return self.index
