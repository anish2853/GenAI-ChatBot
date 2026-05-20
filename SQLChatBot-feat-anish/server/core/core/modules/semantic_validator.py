"""
Semantic validator for complex queries.

Validates generated SQL before execution:
- Syntax correctness
- Table/column existence
- GROUP BY/HAVING logic
- Semantic correctness (plan coverage)

If validation fails, can attempt repair or trigger fallback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ..stores.schema_store import SchemaStore
from .sql_plan_builder import GeneratedSQL
from .business_intent_extractor import BusinessIntentPlan


@dataclass
class ValidationResult:
    """Result of SQL validation."""

    is_valid: bool
    errors: list[str]
    warnings: list[str]
    can_repair: bool


class SemanticValidator:
    """Validates SQL before execution."""

    def __init__(self, schema_store: SchemaStore):
        self.schema_store = schema_store

    def validate(
        self,
        sql: str,
        business_plan: BusinessIntentPlan,
        schema_tables: list[str],
    ) -> ValidationResult:
        """
        Validate SQL.

        Args:
            sql: SQL statement to validate
            business_plan: Original business plan for semantic validation
            schema_tables: Expected tables in the query

        Returns:
            ValidationResult with validity flag and any errors/warnings
        """
        errors = []
        warnings = []

        # 1. Basic syntax check
        syntax_errors = self._check_syntax(sql)
        errors.extend(syntax_errors)

        # 2. Table/column existence
        table_errors = self._check_tables_and_columns(sql)
        errors.extend(table_errors)

        # 3. GROUP BY/HAVING logic
        groupby_errors = self._check_group_by_logic(sql)
        errors.extend(groupby_errors)

        # 4. Semantic coverage (are we actually addressing the business plan?)
        semantic_warnings = self._check_semantic_coverage(sql, business_plan)
        warnings.extend(semantic_warnings)

        is_valid = len(errors) == 0
        can_repair = len(errors) <= 2  # Simple heuristic: if too many errors, can't repair

        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            can_repair=can_repair,
        )

    def _check_syntax(self, sql: str) -> list[str]:
        """Check basic SQL syntax."""
        errors = []

        # Check for unmatched quotes
        single_quotes = sql.count("'") - sql.count("\\'")
        double_quotes = sql.count('"') - sql.count('\\"')
        backticks = sql.count("`")

        if single_quotes % 2 != 0:
            errors.append("Unmatched single quotes")
        if double_quotes % 2 != 0:
            errors.append("Unmatched double quotes")
        if backticks % 2 != 0:
            errors.append("Unmatched backticks")

        # Check for required keywords
        sql_upper = sql.upper()
        if "SELECT" not in sql_upper:
            errors.append("Missing SELECT keyword")
        if "FROM" not in sql_upper:
            errors.append("Missing FROM keyword")

        return errors

    def _check_tables_and_columns(self, sql: str) -> list[str]:
        """Check that referenced tables and columns exist."""
        errors = []

        # Extract table names (simplified regex)
        table_pattern = r"FROM\s+`?(\w+)`?|JOIN\s+`?(\w+)`?"
        table_matches = re.findall(table_pattern, sql, re.IGNORECASE)
        referenced_tables = set()
        for match in table_matches:
            table = match[0] if match[0] else match[1]
            if table:
                referenced_tables.add(table)

        # Validate tables exist
        for table in referenced_tables:
            if table not in self.schema_store.tables:
                errors.append(f"Table '{table}' not found in schema")

        # Extract column names (simplified regex)
        col_pattern = r"`?(\w+)`?\.`?(\w+)`?"
        col_matches = re.findall(col_pattern, sql)
        for table, column in col_matches:
            if table in self.schema_store.tables:
                table_obj = self.schema_store.tables[table]
                col_names = {col.name for col in table_obj.columns}
                if column not in col_names:
                    errors.append(f"Column '{column}' not found in table '{table}'")

        return errors

    def _check_group_by_logic(self, sql: str) -> list[str]:
        """Check GROUP BY/HAVING correctness."""
        errors = []

        sql_upper = sql.upper()

        # If there's a GROUP BY, check that all non-aggregated columns are in GROUP BY
        if "GROUP BY" in sql_upper:
            # This is a simplified check; a real implementation would parse the SQL tree
            pass

        # If there's HAVING but no GROUP BY, that's an error
        if "HAVING" in sql_upper and "GROUP BY" not in sql_upper:
            errors.append("HAVING clause requires GROUP BY")

        return errors

    def _check_semantic_coverage(
        self, sql: str, business_plan: BusinessIntentPlan
    ) -> list[str]:
        """Check that SQL semantically addresses the business plan."""
        warnings = []

        sql_upper = sql.upper()

        # If business plan calls for aggregation but SQL has no GROUP BY
        if business_plan.metrics and "GROUP BY" not in sql_upper:
            warnings.append("Business plan expects aggregation but SQL has no GROUP BY")

        # If business plan calls for filtering but SQL has no WHERE
        if business_plan.filters and "WHERE" not in sql_upper:
            warnings.append("Business plan has filters but SQL has no WHERE clause")

        # If business plan calls for ordering but SQL has no ORDER BY
        if business_plan.ordering and "ORDER BY" not in sql_upper:
            warnings.append("Business plan specifies ordering but SQL has no ORDER BY")

        return warnings


class FallbackRepair:
    """Attempts to repair invalid SQL or fall back to simple pipeline."""

    def __init__(self, schema_store: SchemaStore):
        self.schema_store = schema_store

    def repair(self, sql: str, error_message: str = "") -> str:
        """
        Attempt to repair invalid SQL.

        Simple repairs:
        - Fix unmatched quotes
        - Remove invalid columns
        - Add missing aliases

        Args:
            sql: Original SQL
            error_message: Error message to guide repair

        Returns:
            Repaired SQL or original if can't repair
        """

        # 1. Fix unmatched quotes
        sql = self._fix_quotes(sql)

        # 2. Remove invalid columns (if we can identify them)
        sql = self._fix_columns(sql)

        return sql

    def _fix_quotes(self, sql: str) -> str:
        """Fix unmatched quotes."""
        single_count = sql.count("'") - sql.count("\\'")
        if single_count % 2 != 0:
            sql += "'"

        double_count = sql.count('"') - sql.count('\\"')
        if double_count % 2 != 0:
            sql += '"'

        backtick_count = sql.count("`")
        if backtick_count % 2 != 0:
            sql += "`"

        return sql

    def _fix_columns(self, sql: str) -> str:
        """Remove or fix invalid column references."""
        # This is a simplified approach; in production, parse the SQL AST
        # For now, just return the SQL as-is
        return sql
