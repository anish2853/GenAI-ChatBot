from sqlalchemy import create_engine, inspect
from config import config

class DatabaseManager:
    def __init__(self):
        self.engine = create_engine(config.SQLALCHEMY_DATABASE_URI)
        self.inspector = inspect(self.engine)

    def get_schema(self):
        """Fetches all table and column metadata."""
        schema = {}
        for table_name in self.inspector.get_table_names():
            columns = []
            for column in self.inspector.get_columns(table_name):
                columns.append({
                    "name": column["name"],
                    "type": str(column["type"]),
                    "nullable": column["nullable"],
                    "default": column["default"]
                })
            schema[table_name] = columns
        return schema

    def execute_query(self, sql):
        """Executes a SQL query and returns results as a list of dicts."""
        with self.engine.connect() as connection:
            result = connection.execute(sql)
            return [dict(row) for row in result]
