from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any, Dict, List

from ..runtime.cache import TTLCache
from ..stores.schema_store import SchemaStore
from .validator import ValidatedSQL


@dataclass
class ExecutionResult:
    columns: List[str]
    rows: List[Dict[str, Any]]


class SQLExecutor:
    def __init__(self, schema_store: SchemaStore) -> None:
        self.schema_store = schema_store
        self.result_cache: TTLCache[str, ExecutionResult] = TTLCache(
            max_size=256, ttl_seconds=120
        )

    def execute(self, validated: ValidatedSQL) -> ExecutionResult:
        cached_result = self.result_cache.get(validated.sql_text)
        if cached_result is not None:
            return cached_result

        table_match = re.search(r"FROM\s+`?([a-zA-Z_][a-zA-Z0-9_]*)`?", validated.sql_text, re.IGNORECASE)
        table_name = table_match.group(1) if table_match else next(iter(self.schema_store.tables))
        table = self.schema_store.get_table(table_name)
        columns = [column.name for column in table.columns[:5]] if table else ["id", "name"]
        rows = self._mock_rows(table_name, columns)
        result = ExecutionResult(columns=columns, rows=rows)
        self.result_cache.set(validated.sql_text, result)
        return result

    def _mock_rows(self, table_name: str, columns: List[str]) -> List[Dict[str, Any]]:
        presets: Dict[str, List[Dict[str, Any]]] = {
            "orders": [
                {
                    "id": 101,
                    "customer_id": 1,
                    "status": "damaged",
                    "order_date": "2026-04-28 10:00:00",
                    "amount": 499.0,
                },
                {
                    "id": 102,
                    "customer_id": 2,
                    "status": "shipped",
                    "order_date": "2026-04-27 09:30:00",
                    "amount": 1299.0,
                },
            ],
            "customers": [
                {
                    "id": 1,
                    "name": "Acme Corp",
                    "email": "ops@acme.example",
                    "country": "Germany",
                    "segment": "enterprise",
                },
                {
                    "id": 2,
                    "name": "Globex",
                    "email": "sales@globex.example",
                    "country": "India",
                    "segment": "medium",
                },
            ],
            "tickets": [
                {
                    "id": 5001,
                    "customer_id": 1,
                    "category": "javascript",
                    "status": "open",
                    "created_at": "2026-04-29 11:15:00",
                },
                {
                    "id": 5002,
                    "customer_id": 2,
                    "category": "python",
                    "status": "closed",
                    "created_at": "2026-04-28 14:45:00",
                },
            ],
        }
        source_rows = presets.get(table_name, [{"id": 1}])
        return [{column: row.get(column) for column in columns} for row in source_rows]

