from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List


@dataclass
class SchemaColumn:
    table_name: str
    column_name: str
    data_type: str


@dataclass
class ValueSample:
    table_name: str
    column_name: str
    sample_values: List[str] = field(default_factory=list)


@dataclass
class IndexStatus:
    total_tables: int = 0
    indexed_tables: int = 0
    rows_indexed: int = 0
    last_updated: str = "Never"

    @classmethod
    def from_counts(cls, total_tables: int, indexed_tables: int, rows_indexed: int) -> "IndexStatus":
        return cls(
            total_tables=total_tables,
            indexed_tables=indexed_tables,
            rows_indexed=rows_indexed,
            last_updated=datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC"),
        )


@dataclass
class QueryResponse:
    columns: List[str]
    data: List[List[Any]]
    explanation: str
    sql: str = ""
    debug: Dict[str, Any] = field(default_factory=dict)

