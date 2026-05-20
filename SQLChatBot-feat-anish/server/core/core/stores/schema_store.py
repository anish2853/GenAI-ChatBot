from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple


@dataclass
class ColumnMeta:
    name: str
    data_type: str = "text"
    nullable: bool = True
    is_primary: bool = False
    is_foreign: bool = False
    foreign_key: tuple | None = None  # (target_table, target_column)


@dataclass
class TableMeta:
    name: str
    columns: List[ColumnMeta]
    description: str = ""
    value_tags: List[str] = field(default_factory=list)
    row_count_estimate: int = 0


@dataclass(frozen=True)
class ForeignKeyMeta:
    source_table: str
    source_column: str
    target_table: str
    target_column: str


class SchemaStore:
    def __init__(self) -> None:
        self.tables: Dict[str, TableMeta] = {}
        self.foreign_keys: List[ForeignKeyMeta] = []
        self._join_graph: Dict[str, List[ForeignKeyMeta]] = defaultdict(list)

    def load(self) -> None:
        self.tables = {
            "orders": TableMeta(
                name="orders",
                columns=[
                    ColumnMeta("id", data_type="int", nullable=False, is_primary=True),
                    ColumnMeta("customer_id", data_type="int", nullable=False, is_foreign=True),
                    ColumnMeta("status"),
                    ColumnMeta("order_date", data_type="datetime"),
                    ColumnMeta("amount", data_type="decimal"),
                ],
                description="Customer orders, including status and amount.",
                value_tags=["pending", "shipped", "delivered", "damaged"],
                row_count_estimate=120000,
            ),
            "customers": TableMeta(
                name="customers",
                columns=[
                    ColumnMeta("id", data_type="int", nullable=False, is_primary=True),
                    ColumnMeta("name"),
                    ColumnMeta("email"),
                    ColumnMeta("country"),
                    ColumnMeta("segment"),
                ],
                description="Customers and their basic attributes.",
                value_tags=["enterprise", "small", "medium"],
                row_count_estimate=12000,
            ),
            "tickets": TableMeta(
                name="tickets",
                columns=[
                    ColumnMeta("id", data_type="int", nullable=False, is_primary=True),
                    ColumnMeta("customer_id", data_type="int", nullable=False, is_foreign=True),
                    ColumnMeta("category"),
                    ColumnMeta("status"),
                    ColumnMeta("created_at", data_type="datetime"),
                ],
                description="Support tickets raised by customers.",
                value_tags=["bug", "feature", "question", "javascript", "python"],
                row_count_estimate=8000,
            ),
            "order_history": TableMeta(
                name="order_history",
                columns=[
                    ColumnMeta("id", data_type="int", nullable=False, is_primary=True),
                    ColumnMeta("order_id", data_type="int", nullable=False, is_foreign=True),
                    ColumnMeta("status"),
                    ColumnMeta("changed_at", data_type="datetime"),
                ],
                description="Historical status changes for orders.",
                value_tags=["pending", "shipped", "delivered", "damaged"],
                row_count_estimate=900000,
            ),
        }
        self.foreign_keys = [
            ForeignKeyMeta("orders", "customer_id", "customers", "id"),
            ForeignKeyMeta("tickets", "customer_id", "customers", "id"),
            ForeignKeyMeta("order_history", "order_id", "orders", "id"),
        ]
        self._rebuild_join_graph()

    def _rebuild_join_graph(self) -> None:
        self._join_graph = defaultdict(list)
        for foreign_key in self.foreign_keys:
            self._join_graph[foreign_key.source_table].append(foreign_key)
            self._join_graph[foreign_key.target_table].append(foreign_key)

    def has_table(self, table_name: str) -> bool:
        return table_name in self.tables

    def get_table(self, table_name: str) -> Optional[TableMeta]:
        return self.tables.get(table_name)

    def get_column_names(self, table_name: str) -> List[str]:
        table = self.get_table(table_name)
        return [column.name for column in table.columns] if table else []

    def has_column(self, table_name: str, column_name: str) -> bool:
        return column_name in self.get_column_names(table_name)

    def get_primary_columns(self, table_name: str) -> List[str]:
        table = self.get_table(table_name)
        if not table:
            return []
        return [column.name for column in table.columns if column.is_primary]

    def get_foreign_keys_for_table(self, table_name: str) -> List[ForeignKeyMeta]:
        return [
            foreign_key
            for foreign_key in self.foreign_keys
            if foreign_key.source_table == table_name or foreign_key.target_table == table_name
        ]

    def get_join_neighbors(self, table_name: str) -> Iterable[Tuple[str, ForeignKeyMeta]]:
        for foreign_key in self._join_graph.get(table_name, []):
            if foreign_key.source_table == table_name:
                yield foreign_key.target_table, foreign_key
            else:
                yield foreign_key.source_table, foreign_key

    def shortest_join_path(
        self, source_table: str, target_table: str
    ) -> List[ForeignKeyMeta]:
        if source_table == target_table:
            return []

        queue: List[Tuple[str, List[ForeignKeyMeta]]] = [(source_table, [])]
        visited: Set[str] = {source_table}

        while queue:
            current_table, path = queue.pop(0)
            for neighbor, foreign_key in self.get_join_neighbors(current_table):
                if neighbor in visited:
                    continue
                new_path = path + [foreign_key]
                if neighbor == target_table:
                    return new_path
                visited.add(neighbor)
                queue.append((neighbor, new_path))
        return []

    def get_preferred_date_column(self, table_name: str) -> Optional[str]:
        table = self.get_table(table_name)
        if not table:
            return None
        preferred = ("created_at", "updated_at", "order_date", "changed_at", "date")
        column_names = {column.name for column in table.columns}
        for name in preferred:
            if name in column_names:
                return name
        for column in table.columns:
            if "date" in column.name or "time" in column.name:
                return column.name
        return None

    def get_metric_column(self, table_name: str) -> Optional[str]:
        table = self.get_table(table_name)
        if not table:
            return None
        preferred = ("amount", "total", "price", "cost", "value")
        column_names = {column.name for column in table.columns}
        for name in preferred:
            if name in column_names:
                return name
        return None

