import json
from pathlib import Path
from shared.config.config import config

class SchemaLoader:
    def __init__(self, schema_path=None):
        # Use config path if not provided
        if schema_path is None:
            schema_path = config.SCHEMA_PATH
        self.schema_path = Path(schema_path)
        self.tables = []
        self.columns = {}
        self.relations = {}
        self._load()

    def _load(self):
        with self.schema_path.open('r', encoding='utf-8') as f:
            schema = json.load(f)
        self.tables = [t['name'] for t in schema.get('tables', [])]
        self.columns = {t['name']: [c['name'] for c in t.get('columns', [])] for t in schema.get('tables', [])}
        self.relations = schema.get('foreign_keys', {})

    def get_tables(self):
        return self.tables

    def get_columns(self, table):
        return self.columns.get(table, [])

    def get_relations(self):
        return self.relations
