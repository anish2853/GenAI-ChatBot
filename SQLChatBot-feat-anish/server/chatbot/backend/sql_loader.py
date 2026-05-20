from __future__ import annotations

from pathlib import Path

import sqlparse

from .db import DatabaseService


class SQLFileLoader:
    def __init__(self, db_service: DatabaseService) -> None:
        self.db_service = db_service

    def load(self, file_path: str) -> dict:
        normalized_path = file_path.strip().strip('"').strip("'")
        path = Path(normalized_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"SQL file not found: {normalized_path}")
        sql_content = path.read_text(encoding="utf-8")
        return self.load_content(sql_content)

    def load_content(self, sql_content: str) -> dict:
        statements = [statement.strip() for statement in sqlparse.split(sql_content) if statement.strip()]
        self.db_service.execute_sql_script(";\n".join(statements))
        return {"loaded": True, "statements": len(statements)}

