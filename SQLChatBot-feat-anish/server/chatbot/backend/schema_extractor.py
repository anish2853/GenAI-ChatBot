"""Dynamic SQL schema extractor.

Parses MySQL dump files to extract schema structure dynamically:
- CREATE TABLE statements → tables, columns, types, comments, foreign keys
- INSERT INTO statements → sample row data
- DOMAIN headers → group organization

No hardcoded table names, column names, or assumptions.
Output matches schema.json format used by SchemaStore.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Regex patterns for MySQL CREATE TABLE parsing
# ---------------------------------------------------------------------------

# Matches: CREATE TABLE `table_name` ( ... )
CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?`?(?P<table>[A-Za-z0-9_]+)`?\s*\(",
    re.IGNORECASE,
)

# Matches: `column_name` TYPE(...) ... COMMENT '...'
COLUMN_DEF_RE = re.compile(
    r"`(?P<column>[^`]+)`\s+(?P<type>[A-Z]+(?:\([^)]+\))?)(?P<rest>.*?)(?:,|\n|\r|$)",
    re.IGNORECASE,
)

# Matches: COMMENT 'value' (handles escaped quotes)
COLUMN_COMMENT_RE = re.compile(
    r"COMMENT\s+'(?P<comment>(?:\\'|[^'])*)'",
    re.IGNORECASE,
)

# Matches: FOREIGN KEY (`col`) REFERENCES `table` (`col`)
FOREIGN_KEY_RE = re.compile(
    r"FOREIGN\s+KEY\s*\(`(?P<column>[^`]+)`\)\s+REFERENCES\s+`?(?P<ref_table>[^`\s(]+)`?\s*\(`(?P<ref_column>[^`]+)`\)",
    re.IGNORECASE,
)

# Matches: PRIMARY KEY (`col1`, `col2`)
PRIMARY_KEY_RE = re.compile(
    r"PRIMARY\s+KEY\s*\((?P<columns>[^)]+)\)",
    re.IGNORECASE,
)

# Matches: UNIQUE KEY `name` (`col`)
UNIQUE_KEY_RE = re.compile(
    r"UNIQUE\s+(?:KEY\s+`?[^`\s]*`?\s+)?\((?P<columns>[^)]+)\)",
    re.IGNORECASE,
)

# Matches: KEY `name` (`col`) — non-unique index (ignore for schema)
INDEX_KEY_RE = re.compile(
    r"(?:CONSTRAINT\s+`?[^`\s]*`?\s+)?(?:FOREIGN|PRIMARY|UNIQUE)"  # negative lookahead handled separately
)

# Matches domain headers like: -- DOMAIN 1: HR Core (15 tables)
DOMAIN_HEADER_RE = re.compile(
    r"^--\s+DOMAIN\s+\d+:\s+(?P<name>.+?)(?:\s+\(\d+\s+tables\)|\s*\(additional\s+tables\))?\s*$",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ColumnInfo:
    name: str
    data_type: str
    nullable: bool = True
    is_primary: bool = False
    is_foreign: bool = False
    comment: str = ""
    default: str = ""


@dataclass
class TableInfo:
    name: str
    group_name: str = ""
    columns: List[ColumnInfo] = field(default_factory=list)
    foreign_keys: List[Tuple[str, str, str]] = field(default_factory=list)
    primary_key_columns: List[str] = field(default_factory=list)
    sample_rows: List[Dict[str, Any]] = field(default_factory=list)
    create_sql: str = ""


# ---------------------------------------------------------------------------
# Parsing functions
# ---------------------------------------------------------------------------

def extract_schema_from_sql(sql_text: str, max_rows_per_table: int = 50) -> Dict[str, Any]:
    """Parse a MySQL dump and return schema.json-compatible dict.

    Dynamically extracts:
    - All table names from CREATE TABLE
    - All columns with types, nullability, comments
    - Primary keys and foreign keys
    - Domain group organization from -- DOMAIN headers
    - Sample rows from INSERT INTO (up to max_rows_per_table per table)
    """
    tables: Dict[str, TableInfo] = {}
    current_group = ""

    # Phase 1: extract CREATE TABLE blocks and domain headers
    lines = sql_text.splitlines()
    in_create_table = False
    current_table_name: Optional[str] = None
    create_lines: List[str] = []

    for line in lines:
        stripped = line.strip()

        # Detect domain header
        domain_match = DOMAIN_HEADER_RE.match(stripped)
        if domain_match:
            current_group = _normalize_group_name(domain_match.group("name"))
            continue

        # Detect CREATE TABLE start
        create_match = CREATE_TABLE_RE.search(line)
        if create_match and not in_create_table:
            in_create_table = True
            current_table_name = create_match.group("table")
            create_lines = [stripped]
            continue

        if in_create_table:
            create_lines.append(stripped)
            # End of CREATE TABLE
            if stripped.rstrip().endswith(";") and not stripped.rstrip().endswith("(),;"):
                # Check it's not just a sub-statement ending
                create_sql = "\n".join(create_lines)
                if _is_create_table_complete(create_sql):
                    table = _parse_create_table(create_sql, current_table_name or "", current_group)
                    tables[table.name] = table
                    in_create_table = False
                    current_table_name = None
                    create_lines = []

    # Phase 2: extract INSERT INTO rows
    _extract_insert_rows(sql_text, tables, max_rows_per_table)

    # Build schema.json output
    schema_tables: List[Dict[str, Any]] = []
    foreign_keys: List[Dict[str, str]] = []

    for table in tables.values():
        schema_tables.append({
            "name": table.name,
            "description": f"Table in group '{table.group_name}'" if table.group_name else "",
            "columns": [
                {
                    "name": col.name,
                    "data_type": col.data_type,
                    "nullable": col.nullable,
                    "is_primary": col.is_primary,
                    "is_foreign": col.is_foreign,
                    "comment": col.comment,
                }
                for col in table.columns
            ],
            "exclude_from_default_selection": _is_history_table(table.name),
            "row_count_estimate": len(table.sample_rows),
        })

        for col, ref_table, ref_col in table.foreign_keys:
            foreign_keys.append({
                "source_table": table.name,
                "source_column": col,
                "target_table": ref_table,
                "target_column": ref_col,
            })

    return {
        "tables": schema_tables,
        "foreign_keys": foreign_keys,
    }


def _normalize_group_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")


def _is_history_table(table_name: str) -> bool:
    """Dynamically detect likely history/log tables by naming patterns."""
    lower = table_name.lower()
    return any(
        suffix in lower
        for suffix in ("_history", "_log", "_audit", "_backup", "_archive", "_temp")
    ) or lower.startswith(("log_", "audit_", "history_", "temp_", "backup_", "archive_"))


def _is_create_table_complete(sql: str) -> bool:
    """Heuristic: check if we have a complete CREATE TABLE statement."""
    lower = sql.lower()
    return "create table" in lower and sql.rstrip().endswith(";")


def _parse_create_table(create_sql: str, table_name: str, group_name: str) -> TableInfo:
    """Parse a single CREATE TABLE block into TableInfo."""
    table = TableInfo(name=table_name, group_name=group_name, create_sql=create_sql)

    # Split into lines/segments between commas at top level
    segments = _split_create_table_body(create_sql)

    primary_key_cols: set[str] = set()
    unique_cols: set[str] = set()
    foreign_keys: List[Tuple[str, str, str]] = []

    for segment in segments:
        segment = segment.strip()
        if not segment or segment.startswith(")"):
            continue

        # PRIMARY KEY
        pk_match = PRIMARY_KEY_RE.search(segment)
        if pk_match:
            cols = _extract_backtick_columns(pk_match.group("columns"))
            primary_key_cols.update(cols)
            continue

        # FOREIGN KEY
        fk_match = FOREIGN_KEY_RE.search(segment)
        if fk_match:
            foreign_keys.append((
                fk_match.group("column"),
                fk_match.group("ref_table"),
                fk_match.group("ref_column"),
            ))
            continue

        # UNIQUE KEY
        uk_match = UNIQUE_KEY_RE.search(segment)
        if uk_match:
            cols = _extract_backtick_columns(uk_match.group("columns"))
            unique_cols.update(cols)
            continue

        # Column definition
        col_match = COLUMN_DEF_RE.match(segment)
        if col_match:
            col_name = col_match.group("column")
            data_type = col_match.group("type")
            rest = col_match.group("rest") or ""
            rest_lower = rest.lower()

            nullable = "not null" not in rest_lower
            comment_match = COLUMN_COMMENT_RE.search(rest)
            comment = comment_match.group("comment") if comment_match else ""
            # Unescape SQL comment quotes
            comment = comment.replace("\\'", "'")

            # Detect default
            default_match = re.search(r"DEFAULT\s+('[^']*'|NULL|CURRENT_TIMESTAMP|\d+|\d+\.\d+)", rest, re.IGNORECASE)
            default_val = default_match.group(1) if default_match else ""

            table.columns.append(ColumnInfo(
                name=col_name,
                data_type=data_type,
                nullable=nullable,
                comment=comment,
                default=default_val,
            ))

    # Mark primary/foreign key columns
    for col in table.columns:
        if col.name in primary_key_cols:
            col.is_primary = True
        for fk_col, ref_table, ref_col in foreign_keys:
            if col.name == fk_col:
                col.is_foreign = True

    table.primary_key_columns = list(primary_key_cols)
    table.foreign_keys = foreign_keys

    return table


def _split_create_table_body(create_sql: str) -> List[str]:
    """Split CREATE TABLE (...) body into comma-separated segments."""
    # Remove CREATE TABLE header and trailing )
    body_match = re.search(r"\((.*)\)\s*(?:ENGINE|CHARSET|COMMENT|;|$)", create_sql, re.DOTALL | re.IGNORECASE)
    if not body_match:
        return []

    body = body_match.group(1)
    segments: List[str] = []
    current: List[str] = []
    depth = 0
    in_string = False
    escape_next = False

    for char in body:
        if in_string:
            current.append(char)
            if escape_next:
                escape_next = False
            elif char == "\\":
                escape_next = True
            elif char == "'":
                in_string = False
            continue

        if char == "'":
            in_string = True
            current.append(char)
            continue

        if char == "(":
            depth += 1
            current.append(char)
            continue

        if char == ")":
            depth -= 1
            current.append(char)
            continue

        if char == "," and depth == 0 and not in_string:
            segments.append("".join(current))
            current = []
            continue

        current.append(char)

    if current:
        segments.append("".join(current))

    return segments


def _extract_backtick_columns(columns_str: str) -> List[str]:
    """Extract column names from `col1`, `col2` string."""
    return re.findall(r"`([^`]+)`", columns_str)


def _extract_insert_rows(
    sql_text: str,
    tables: Dict[str, TableInfo],
    max_rows_per_table: int,
) -> None:
    """Parse INSERT INTO statements and populate sample_rows for each table."""
    insert_re = re.compile(
        r"INSERT\s+INTO\s+`?(?P<table>[A-Za-z0-9_]+)`?\s*\((?P<columns>[^)]+)\)\s*VALUES\s*(?P<values>.*?);",
        re.IGNORECASE | re.DOTALL,
    )

    for match in insert_re.finditer(sql_text):
        table_name = match.group("table")
        if table_name not in tables:
            continue

        table = tables[table_name]
        if len(table.sample_rows) >= max_rows_per_table:
            continue

        raw_columns = match.group("columns")
        columns = [c.strip().strip("`'") for c in raw_columns.split(",")]

        raw_values = match.group("values")
        rows = _parse_values_block(raw_values, columns)

        for row in rows:
            if len(table.sample_rows) >= max_rows_per_table:
                break
            table.sample_rows.append(row)


def _parse_values_block(values_text: str, columns: List[str]) -> List[Dict[str, Any]]:
    """Parse VALUES (...), (...), (...) into list of row dicts."""
    values_text = re.sub(r"(?m)--.*?$", "", values_text)

    tuples: List[List[Any]] = []
    current_tuple: Optional[List[Any]] = None
    current_value: List[str] = []
    in_string = False
    escape_next = False
    tuple_depth = 0

    def flush_value() -> None:
        if current_tuple is None:
            return
        raw = "".join(current_value).strip()
        current_tuple.append(_convert_sql_value(raw))
        current_value.clear()

    for char in values_text:
        if in_string:
            current_value.append(char)
            if escape_next:
                escape_next = False
            elif char == "\\":
                escape_next = True
            elif char == "'":
                in_string = False
            continue

        if char == "'":
            in_string = True
            current_value.append(char)
            continue

        if char == "(":
            if tuple_depth == 0:
                current_tuple = []
                current_value.clear()
            else:
                current_value.append(char)
            tuple_depth += 1
            continue

        if char == ")":
            if tuple_depth > 1:
                current_value.append(char)
            tuple_depth -= 1
            if tuple_depth == 0 and current_tuple is not None:
                flush_value()
                tuples.append(current_tuple)
                current_tuple = None
            continue

        if char == "," and tuple_depth == 1:
            flush_value()
            continue

        if tuple_depth >= 1:
            current_value.append(char)

    rows: List[Dict[str, Any]] = []
    for values in tuples:
        item = {
            columns[i]: values[i] if i < len(values) else None
            for i in range(len(columns))
        }
        rows.append(item)

    return rows


def _convert_sql_value(raw: str) -> Any:
    """Convert a SQL value string to a Python type."""
    if not raw or raw.upper() == "NULL":
        return None

    upper_raw = raw.upper()
    if upper_raw == "TRUE":
        return True
    if upper_raw == "FALSE":
        return False

    # String literal
    if raw.startswith("'") and raw.endswith("'"):
        value = raw[1:-1]
        value = value.replace("\\'", "'").replace("\\n", " ").replace("\\r", " ")
        value = value.replace("\\t", " ").replace("\\\\", "\\")
        return value

    # Number
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def _normalize_path(raw_path: str) -> str:
    p = raw_path.strip()
    if (p.startswith('"') and p.endswith('"')) or (p.startswith("'") and p.endswith("'")):
        p = p[1:-1]
    p = p.replace("\\\\", "\\")
    return p.strip()


def extract_schema_from_file(file_path: str, max_rows_per_table: int = 50) -> Dict[str, Any]:
    """Convenience: read SQL file and extract schema."""
    file_path = _normalize_path(file_path)
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"SQL file not found: {file_path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    return extract_schema_from_sql(text, max_rows_per_table)


# ---------------------------------------------------------------------------
# Sample row value index builder
# ---------------------------------------------------------------------------

def build_value_index_from_schema(schema: Dict[str, Any]) -> Dict[str, List[Dict[str, str]]]:
    """Build an in-memory value index from schema sample rows.

    Returns: {normalized_value: [{table, column, value}, ...]}
    """
    from collections import defaultdict

    index: Dict[str, List[Dict[str, str]]] = defaultdict(list)

    for table in schema.get("tables", []):
        table_name = table["name"]
        # Note: sample_rows are stored separately, not in schema.json
        # This function would need the TableInfo objects with sample_rows

    return dict(index)


# ---------------------------------------------------------------------------
# Main entrypoint for CLI/testing
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python schema_extractor.py <sql_dump_file> [output_json]")
        sys.exit(1)

    sql_path = sys.argv[1]
    output_path = sys.argv[2] if len(sys.argv) > 2 else "schema.json"

    schema = extract_schema_from_file(sql_path, max_rows_per_table=20)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)

    print(f"Extracted {len(schema['tables'])} tables, {len(schema['foreign_keys'])} foreign keys")
    print(f"Written to {output_path}")
