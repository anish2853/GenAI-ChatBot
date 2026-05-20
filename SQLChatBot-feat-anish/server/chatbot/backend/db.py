from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, Generator, List

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
import sqlparse

from .config import DatabaseConfig


class DatabaseService:
    def __init__(self) -> None:
        self.engine: Engine | None = None
        self.config: DatabaseConfig | None = None

    def connect(self, config: DatabaseConfig) -> Dict[str, Any]:
        provided_database = config.database
        self.config = config
        self.engine = self._create_engine(config)
        try:
            with self.engine.connect() as connection:
                connection.execute(text("SELECT 1"))
                if not self.config.database:
                    self.config.database = self._detect_database(connection)
            # Recreate engine with detected database selected by default.
            if self.config.database and not provided_database:
                self.engine = self._create_engine(self.config)
        except Exception as error:
            self.engine = None
            raise ValueError(f"MySQL connection failed: {error}") from error
        tables = self.get_table_names()
        return {
            "connected": True,
            "tables": len(tables),
            "database": self.config.database or "",
        }

    @contextmanager
    def get_connection(self) -> Generator[Any, None, None]:
        if self.engine is None:
            raise ValueError("Database is not connected.")
        with self.engine.connect() as connection:
            # Ensure session always has the selected database.
            if self.config and self.config.database:
                safe_database = self.config.database.replace("`", "``")
                connection.execute(text(f"USE `{safe_database}`"))
            yield connection

    def is_connected(self) -> bool:
        return self.engine is not None

    def get_table_names(self) -> List[str]:
        if not self.config:
            return []
        if not self.config.database:
            return []
        query = text(
            """
            SELECT table_name
            FROM information_schema.tables
            WHERE table_schema = :database_name
            ORDER BY table_name
            """
        )
        with self.get_connection() as connection:
            rows = connection.execute(query, {"database_name": self.config.database}).mappings().all()
        return [
            str(self._row_get(row, "table_name"))
            for row in rows
            if self._row_get(row, "table_name") is not None
        ]

    def get_table_overview(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.config or not self.config.database:
            return []
        query = text(
            """
            SELECT
                table_name,
                table_rows
            FROM information_schema.tables
            WHERE table_schema = :database_name
            ORDER BY table_rows DESC, table_name
            LIMIT :limit_value
            """
        )
        with self.get_connection() as connection:
            rows = connection.execute(
                query,
                {"database_name": self.config.database, "limit_value": int(limit)},
            ).mappings().all()
        normalized: List[Dict[str, Any]] = []
        for row in rows:
            table_name = self._row_get(row, "table_name")
            if table_name is None:
                continue
            table_rows = self._row_get(row, "table_rows")
            normalized.append(
                {
                    "table_name": str(table_name),
                    "table_rows": int(table_rows) if table_rows is not None else 0,
                }
            )
        return normalized

    def fetch_schema(self) -> List[Dict[str, Any]]:
        if not self.config:
            return []
        if not self.config.database:
            return []
        query = text(
            """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_schema = :database_name
            ORDER BY table_name, ordinal_position
            """
        )
        with self.get_connection() as connection:
            rows = connection.execute(query, {"database_name": self.config.database}).mappings().all()
        normalized: List[Dict[str, Any]] = []
        for row in rows:
            table_name = self._row_get(row, "table_name")
            column_name = self._row_get(row, "column_name")
            data_type = self._row_get(row, "data_type")
            if table_name is None or column_name is None or data_type is None:
                continue
            normalized.append(
                {
                    "table_name": str(table_name),
                    "column_name": str(column_name),
                    "data_type": str(data_type),
                }
            )
        return normalized

    def fetch_foreign_keys(self) -> List[Dict[str, Any]]:
        if not self.config:
            return []
        if not self.config.database:
            return []
        query = text(
            """
            SELECT
                table_name,
                column_name,
                referenced_table_name,
                referenced_column_name
            FROM information_schema.key_column_usage
            WHERE table_schema = :database_name
              AND referenced_table_name IS NOT NULL
            """
        )
        with self.get_connection() as connection:
            rows = connection.execute(query, {"database_name": self.config.database}).mappings().all()
        normalized: List[Dict[str, Any]] = []
        for row in rows:
            table_name = self._row_get(row, "table_name")
            column_name = self._row_get(row, "column_name")
            referenced_table_name = self._row_get(row, "referenced_table_name")
            referenced_column_name = self._row_get(row, "referenced_column_name")
            if (
                table_name is None
                or column_name is None
                or referenced_table_name is None
                or referenced_column_name is None
            ):
                continue
            normalized.append(
                {
                    "table_name": str(table_name),
                    "column_name": str(column_name),
                    "referenced_table_name": str(referenced_table_name),
                    "referenced_column_name": str(referenced_column_name),
                }
            )
        return normalized

    def sample_distinct_values(
        self, table_name: str, column_name: str, limit: int = 50
    ) -> List[str]:
        if not self.config or not self.config.database:
            return []
        safe_database = self.config.database.replace("`", "``")
        safe_table = table_name.replace("`", "``")
        safe_column = column_name.replace("`", "``")
        sql = text(
            f"""
            SELECT DISTINCT `{safe_column}` AS sample_value
            FROM `{safe_database}`.`{safe_table}`
            WHERE `{safe_column}` IS NOT NULL
            LIMIT {int(limit)}
            """
        )
        with self.get_connection() as connection:
            rows = connection.execute(sql).mappings().all()
        output: List[str] = []
        for row in rows:
            value = self._row_get(row, "sample_value")
            if value is not None:
                output.append(str(value))
        return output

    def execute_sql_script(self, sql_script: str) -> None:
        statements = [statement.strip() for statement in sqlparse.split(sql_script) if statement.strip()]
        with self.get_connection() as connection:
            transaction = connection.begin()
            try:
                for statement in statements:
                    connection.execute(text(statement))
                transaction.commit()
            except Exception:
                transaction.rollback()
                raise

    def run_query(self, sql: str) -> Dict[str, Any]:
        with self.get_connection() as connection:
            result = connection.execute(text(sql))
            rows = result.fetchall()
            columns = list(result.keys())
        return {
            "columns": columns,
            "data": [list(row) for row in rows],
        }

    def _create_engine(self, config: DatabaseConfig) -> Engine:
        return create_engine(
            config.sqlalchemy_uri,
            pool_pre_ping=True,
            pool_recycle=3600,
        )

    def _detect_database(self, connection: Any) -> str:
        current = connection.execute(text("SELECT DATABASE() AS db")).mappings().first()
        if current:
            current_db = self._row_get(current, "db")
            if current_db:
                return str(current_db)
        query = text(
            """
            SELECT
                table_schema AS database_name,
                COUNT(*) AS table_count
            FROM information_schema.tables
            WHERE table_schema NOT IN ('information_schema', 'mysql', 'performance_schema', 'sys')
            GROUP BY table_schema
            ORDER BY table_count DESC, database_name
            """
        )
        rows = connection.execute(query).mappings().all()
        if rows:
            database_name = self._row_get(rows[0], "database_name")
            if database_name:
                return str(database_name)
        raise ValueError("No user database found for this MySQL account.")

    def _row_get(self, row: Any, key: str) -> Any:
        if key in row:
            return row[key]
        key_lower = key.lower()
        for existing_key in row.keys():
            if str(existing_key).lower() == key_lower:
                return row[existing_key]
        return None

