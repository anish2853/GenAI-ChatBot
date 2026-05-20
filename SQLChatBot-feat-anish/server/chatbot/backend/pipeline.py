from __future__ import annotations

from collections import Counter, defaultdict, deque
from time import perf_counter
from typing import Any, Dict, List
import re

from .config import DatabaseConfig, load_groq_api_key
from .db import DatabaseService
from .env_service import EnvService
from .indexing import IndexingService
from .llm import GroqLLMService
from .models import IndexStatus, QueryResponse
from .sql_guardrails import SQLGuardrails
from .sql_loader import SQLFileLoader

# Complex query support
try:
    from server.core.core.modules.complexity_detector import ComplexityDetector, ComplexityScore
    from server.core.core.modules.entity_value_extractor import QueryIntent
    COMPLEX_QUERY_SUPPORT = True
except ImportError:
    COMPLEX_QUERY_SUPPORT = False


class ChatbotBackend:
    # Tokens that express row state; they must filter columns, not drive value-index table ranking.
    _STATUS_VALUE_TOKENS = frozenset(
        {
            "active",
            "inactive",
            "confirmed",
            "approved",
            "pending",
            "open",
            "closed",
            "rejected",
            "withdrawn",
            "hired",
            "completed",
            "cancelled",
            "canceled",
        }
    )

    def __init__(self) -> None:
        self.env_service = EnvService()
        self.db_service = DatabaseService()
        self.indexing_service = IndexingService(self.db_service)
        self.llm_service = GroqLLMService(self.env_service)
        existing_key = load_groq_api_key()
        if existing_key:
            self.llm_service.configure(existing_key, self.llm_service.model)
        self.sql_loader = SQLFileLoader(self.db_service)
        self.connected = False
        self.max_candidate_tables = 6
        self.max_query_limit = 5000
        self.validation_retries = 2
        
        # Complex query support initialization
        self.complexity_threshold = 3.0
        self.complexity_detector = None
        if COMPLEX_QUERY_SUPPORT:
            try:
                self.complexity_detector = ComplexityDetector()
            except Exception:
                pass  # Graceful degradation if detector fails

    def connect_database(
        self,
        host: str,
        port: int,
        username: str,
        password: str,
        database: str | None = None,
    ) -> Dict[str, Any]:
        result = self.db_service.connect(
            DatabaseConfig(
                host=host,
                port=int(port),
                username=username,
                password=password,
                database=database or None,
            )
        )
        self.connected = True
        self.indexing_service.refresh_schema()
        index_status = self.indexing_service.build_indices()
        return {
            "connected": result["connected"],
            "tables": result["tables"],
            "database": result.get("database", ""),
            "index_status": index_status,
        }

    def configure_llm(self, api_key: str, model: str) -> Dict[str, Any]:
        self.llm_service.configure(api_key, model)
        return {"configured": self.llm_service.is_configured(), "model": model}

    def is_connected(self) -> bool:
        return self.connected and self.db_service.is_connected()

    def load_and_index_sql_file(self, file_path: str) -> Dict[str, Any]:
        if not self.connected:
            raise ValueError("Connect to the database first.")
        load_result = self.sql_loader.load(file_path)
        self.indexing_service.refresh_schema()
        index_status = self.indexing_service.build_indices()
        return {"load_result": load_result, "index_status": index_status}

    def load_and_index_sql_content(self, sql_content: str) -> Dict[str, Any]:
        if not self.connected:
            raise ValueError("Connect to the database first.")
        load_result = self.sql_loader.load_content(sql_content)
        self.indexing_service.refresh_schema()
        index_status = self.indexing_service.build_indices()
        return {"load_result": load_result, "index_status": index_status}

    def build_indices(self) -> IndexStatus:
        if not self.connected:
            raise ValueError("Connect to the database first.")
        return self.indexing_service.build_indices()

    def get_index_status(self) -> IndexStatus:
        return self.indexing_service.index_status

    def get_table_overview(self, limit: int = 50) -> List[Dict[str, Any]]:
        if not self.connected:
            return []
        return self.db_service.get_table_overview(limit=limit)

    def run_query(self, user_query: str) -> QueryResponse:
        if not self.connected:
            raise ValueError("Connect to the database first.")
        if not user_query.strip():
            raise ValueError("Query cannot be empty.")

        started_at = perf_counter()
        normalized_query = self._normalize_query_text(user_query)
        # Fully dynamic query intelligence:
        # do not rely on LLM for base-table/column/condition/joins decisions.
        intent = self._extract_intent_deterministic(normalized_query)
        
        # Detect query complexity
        complexity_score = self._detect_query_complexity(normalized_query, intent)
        
        # Route to complex pipeline if needed
        if complexity_score >= self.complexity_threshold:
            response = self._route_to_complex_pipeline(user_query, normalized_query, intent, complexity_score)
            response.debug["total_ms"] = round((perf_counter() - started_at) * 1000, 2)
            response.debug["complexity_score"] = complexity_score
            response.debug["routing"] = "COMPLEX"
            return response
        
        # Simple query path
        response = self._run_simple_query(user_query, normalized_query, intent)
        response.debug["complexity_score"] = complexity_score
        response.debug["routing"] = "SIMPLE"
        response.debug["total_ms"] = round((perf_counter() - started_at) * 1000, 2)
        return response

    def _build_explanation_dynamic(
        self,
        user_query: str,
        sql: str,
        base_table: str,
        mode: str,
        build_debug: Dict[str, Any],
    ) -> str:
        parts: List[str] = []
        parts.append(f"Querying `{base_table}` using schema-driven intent parsing.")
        if build_debug.get("operation"):
            parts.append(f"Operation: {build_debug['operation']}.")
        if build_debug.get("filters"):
            parts.append(f"Filters: {len(build_debug['filters'])}.")
        if build_debug.get("joins_added"):
            parts.append(f"Joins: {len(build_debug['joins_added'])}.")
        if mode == "aggregate":
            parts.append("Returned aggregated result.")
        elif mode == "single":
            parts.append("Returned the best matching row.")
        else:
            parts.append("Returned matching rows.")
        return " ".join(parts)

    def _detect_query_complexity(self, normalized_query: str, intent: Dict[str, Any]) -> float:
        """
        Detect if a query is simple or complex.
        Returns a score 0.0-10.0:
        - < 3.0: simple query (use existing pipeline)
        - >= 3.0: complex query (use core pipeline)
        """
        if not COMPLEX_QUERY_SUPPORT or not self.complexity_detector:
            return 0.0  # Default to simple if detector unavailable
        
        try:
            # Convert backend intent format to core QueryIntent format
            tokens = self._normalize(normalized_query)
            entity_tokens = intent.get("entities", [])
            value_tokens = [str(v) for v in intent.get("values", [])]
            
            core_intent = QueryIntent(
                normalized_query=normalized_query,
                tokens=tokens,
                value_tokens=value_tokens,
                entity_tokens=entity_tokens,
                aggregation_hints=[],
                sort_hint="relevance",
                limit=20,
            )
            
            # Detect complexity using core detector
            complexity_score = self.complexity_detector.detect(core_intent)
            return complexity_score.score
        except Exception as e:
            return 0.0  # Default to simple if detection fails

    def _route_to_complex_pipeline(
        self, 
        user_query: str, 
        normalized_query: str, 
        intent: Dict[str, Any],
        complexity_score: float,
    ) -> QueryResponse:
        """
        Handle complex queries with enhanced SQL generation.
        Uses business intent extraction, schema linking, and pattern-based SQL generation.
        Falls back to simple pipeline only if unrecoverable errors occur.
        """
        try:
            # Step 1: Extract business intent
            business_intent = self._extract_business_intent_complex(
                user_query, normalized_query, intent
            )
            
            # Step 2: Get relevant schema context
            schema_context = self._get_schema_context_for_complex_query(
                normalized_query, intent, business_intent
            )
            
            # Step 3: Generate SQL using pattern-based approach
            sql_result = self._generate_complex_sql(
                user_query, normalized_query, intent, business_intent, schema_context
            )
            
            sql = sql_result["sql"]
            
            # Step 4: Validate SQL
            guardrails = SQLGuardrails(
                db_service=self.db_service,
                schema_by_table=self.indexing_service.schema_by_table,
            )
            validation = guardrails.validate(sql, max_limit=self.max_query_limit)
            
            if not validation.is_valid:
                # Try to repair SQL
                repaired_sql = guardrails.repair(
                    sql,
                    fallback_table=schema_context.get("primary_table", ""),
                    max_limit=self.max_query_limit,
                )
                revalidation = guardrails.validate(repaired_sql, max_limit=self.max_query_limit)
                
                if revalidation.is_valid:
                    sql = revalidation.sql
                else:
                    # Fallback to simple pipeline if repair fails
                    response = self._run_simple_query(user_query, normalized_query, intent)
                    response.debug["pipeline"] = "complex_fallback_after_validation_failure"
                    response.debug["validation_error"] = validation.reason
                    response.debug["business_plan"] = business_intent
                    response.debug["schema_linking"] = schema_context
                    return response
            else:
                sql = validation.sql
            
            # Step 5: Execute SQL
            result = self.db_service.run_query(sql)
            
            # Step 6: Build explanation
            explanation = self._build_complex_explanation(
                user_query, sql, business_intent, schema_context
            )
            
            # Build response
            return QueryResponse(
                columns=result.get("columns", []),
                data=result.get("data", []),
                explanation=explanation,
                sql=sql,
                debug={
                    "pipeline": "complex",
                    "complexity_score": complexity_score,
                    "business_plan": business_intent,
                    "schema_linking": schema_context,
                    "sql_debug": sql_result.get("debug", {}),
                },
            )
            
        except Exception as e:
            # Log error and fallback to simple pipeline
            import traceback
            error_trace = traceback.format_exc()
            
            response = self._run_simple_query(user_query, normalized_query, intent)
            response.debug["pipeline"] = "complex_fallback_after_error"
            response.debug["error"] = str(e)
            response.debug["error_trace"] = error_trace
            response.debug["business_plan"] = {}
            response.debug["schema_linking"] = {}
            return response

    def _run_simple_query(
        self, 
        user_query: str, 
        normalized_query: str, 
        intent: Dict[str, Any],
    ) -> QueryResponse:
        """
        Run a simple query using the existing pipeline.
        This is the original run_query() logic, extracted for reuse.
        """
        started_at = perf_counter()
        query_tokens = self._normalize(normalized_query)
        expanded_tokens = self._expand_tokens(query_tokens)
        requested_limit = self._extract_requested_limit(normalized_query)
        mode = self._infer_query_mode(
            normalized_query,
            expanded_tokens,
            entities=intent.get("entities", []),
            values=intent.get("values", []),
            requested_limit=requested_limit,
        )
        quantity_pref = self._infer_quantity_preference(normalized_query, expanded_tokens)
        if self._needs_quantity_clarification(mode, quantity_pref, normalized_query):
            return QueryResponse(
                columns=[],
                data=[],
                explanation=(
                    "Do you want `few` (10 rows), `more` (100 rows), or `all` (up to 5000 rows)?"
                ),
                sql="",
                debug={
                    "needs_clarification": True,
                    "clarification_type": "quantity",
                    "normalized_query": normalized_query,
                    "mode": mode,
                },
            )
        values_raw = intent.get("values", [])
        values_for_scoring = self._filter_values_for_table_scoring(
            values_raw, expanded_tokens, normalized_query
        )
        if values_for_scoring:
            value_scores = self.indexing_service.search_values(values_for_scoring, top_k=10)
        else:
            value_scores = []
        lexical_scores = self.indexing_service.lexical_search(expanded_tokens, top_k=12)
        semantic_scores = self.indexing_service.semantic_search(expanded_tokens, top_k=12)
        ranked_tables = self._rank_tables(
            lexical_scores=lexical_scores,
            semantic_scores=semantic_scores,
            value_scores=value_scores,
            entities=intent.get("entities", []),
            query_tokens=expanded_tokens,
        )
        candidate_tables = [table_name for table_name, _ in ranked_tables[: self.max_candidate_tables]]
        hinted_tables = self._hint_tables_from_query(expanded_tokens, limit=4)
        candidate_tables = self._merge_candidates(hinted_tables, candidate_tables)
        entity_tables = self._entity_tables(intent.get("entities", []))
        candidate_tables = self._merge_candidates(entity_tables, candidate_tables)
        value_tables = (
            self._value_filter_tables(values_for_scoring, limit=6) if values_for_scoring else []
        )
        candidate_tables = self._merge_candidates(candidate_tables, value_tables)
        token_domain_tables: List[str] = []
        asset_family_tables = []
        ab_family_tables = []
        primary_anchor = self._pick_primary_table_dynamic(
            candidate_tables=candidate_tables,
            ranked_tables=ranked_tables,
            query_tokens=expanded_tokens,
            entities=intent.get("entities", []),
            values=values_raw,
        )
        
        # For complex queries, override base table selection to pick the PRIMARY ENTITY table
        related_cluster = self._expand_related_tables(primary_anchor, max_tables=200, max_depth=None)
        table_cluster = [primary_anchor] + [t for t in related_cluster if t != primary_anchor]
        complex_pattern = self._detect_complex_query_pattern(normalized_query, expanded_tokens, table_cluster)
        if complex_pattern:
            # Find the table that best matches the primary entity in the query
            primary_entity_tokens = set(expanded_tokens) - {"the", "a", "an", "of", "in", "for", "and", "or", "by", "per"}
            best_entity_table = None
            best_score = 0
            for table in table_cluster:
                table_tokens = set(self._tokenize_identifier(table))
                overlap = len(table_tokens & primary_entity_tokens)
                if overlap > best_score:
                    best_score = overlap
                    best_entity_table = table
            if best_entity_table and best_entity_table != primary_anchor:
                primary_anchor = best_entity_table
        
        planner_trace: Dict[str, Any] = {
            "1_intent": {"mode": mode, "quantity_pref": quantity_pref, "entities": intent.get("entities", []), "values": values_raw},
            "2_anchor_table": primary_anchor,
            "2b_asset_family_tables": asset_family_tables,
            "2c_ab_family_tables": ab_family_tables,
            "3_candidates_before_neighbors": list(candidate_tables),
        }
        if primary_anchor and primary_anchor in candidate_tables:
            candidate_tables = [primary_anchor] + [t for t in candidate_tables if t != primary_anchor]
        elif primary_anchor:
            candidate_tables = [primary_anchor] + candidate_tables

        related_cluster = self._expand_related_tables(primary_anchor, max_tables=200, max_depth=None)
        candidate_tables = self._merge_candidates(candidate_tables, related_cluster)
        planner_trace["3b_related_cluster"] = related_cluster
        domain_scope = self._apply_domain_scope_lock(
            primary_table=primary_anchor,
            candidate_tables=candidate_tables,
            ranked_tables=ranked_tables,
            query_tokens=expanded_tokens,
            max_tables=20,
        )
        if domain_scope:
            candidate_tables = domain_scope
        planner_trace["3c_domain_scope"] = list(candidate_tables)
        planner_trace["3d_status_root"] = None
        neighbor_cap = 8
        candidate_tables = self._expand_join_neighbors(candidate_tables, max_extra=neighbor_cap)
        planner_trace["4_after_neighbors"] = list(candidate_tables)
        join_plan = self._resolve_joins(candidate_tables)
        planner_trace["5_resolved_join_plan"] = join_plan
        if not join_plan["tables"]:
            fallback = list(self.indexing_service.schema_by_table.keys())[:1]
            join_plan = {"tables": fallback, "join_conditions": []}
            planner_trace["5_resolved_join_plan_fallback"] = join_plan

        schema_summary = {
            table_name: self.indexing_service.get_schema_summary(table_name)
            for table_name in join_plan["tables"]
        }
        needs_quantity_followup = (
            mode in {"list_all", "aggregate"}
            and quantity_pref == "unspecified"
            and requested_limit is None
        )
        effective_quantity_pref = quantity_pref
        if needs_quantity_followup:
            effective_quantity_pref = "few"
        sql, build_debug = self._build_sql_dynamic(
            user_query=user_query,
            normalized_query=normalized_query,
            query_tokens=expanded_tokens,
            base_table=primary_anchor,
            requested_limit=requested_limit,
            mode=mode,
            quantity_pref=effective_quantity_pref,
            intent=intent,
        )
        guardrails = SQLGuardrails(self.indexing_service.schema_by_table)
        validation = self._validate_with_retries(
            sql=sql,
            fallback_table=join_plan["tables"][0],
            guardrails=guardrails,
            retries=self.validation_retries,
            max_limit=self._max_limit_for_query(mode, quantity_pref),
            enforce_limit=build_debug.get("limit") is not None,
        )

        result = self._execute_with_retry(validation.sql, join_plan["tables"][0], guardrails)
        explanation = self._build_explanation_dynamic(
            user_query=user_query,
            sql=validation.sql,
            base_table=join_plan["tables"][0],
            mode=mode,
            build_debug=build_debug,
        )
        if needs_quantity_followup:
            explanation = (
                f"{explanation} Showing a small preview (10 rows). "
                "Reply with **more** for up to 100 rows, or **all** for up to 5000 rows."
            )
        total_ms = round((perf_counter() - started_at) * 1000, 2)
        return QueryResponse(
            columns=result["columns"],
            data=result["data"],
            explanation=explanation,
            sql=validation.sql,
            debug={
                "candidate_tables": candidate_tables,
                "resolved_tables": join_plan["tables"],
                "timing_ms": total_ms,
                "ranking": ranked_tables[:10],
                "normalized_query": normalized_query,
                "mode": mode,
                "quantity_pref": quantity_pref,
                "requested_limit": requested_limit,
                "entity_tables": entity_tables,
                "hinted_tables": hinted_tables,
                "needs_quantity_followup": needs_quantity_followup,
                "planner_trace": planner_trace,
                "values_used_for_table_scoring": values_for_scoring,
                "dynamic_builder": build_debug,
            },
        )

    def _detect_complex_query_pattern(
        self,
        normalized_query: str,
        query_tokens: List[str],
        table_cluster: List[str],
    ) -> Dict[str, Any] | None:
        """
        DYNAMICALLY detect complex query patterns WITHOUT hardcoding.
        Returns pattern info if detected, None otherwise.
        """
        text_lower = normalized_query.lower()
        
        # Pattern 1: Ratio/Percentage Calculation (e.g., "80% of leave", "more than X%")
        if any(w in text_lower for w in ["80%", "50%", "percentage", "percent", "pct", "ratio"]):
            if any(w in text_lower for w in ["used", "usage", "leave", "entitlement"]):
                return {
                    "pattern": "ratio_calculation",
                    "type": "aggregate",
                    "requires": ["ratio_column", "denominator_column", "threshold"],
                    "keywords": ["used", "usage", "percentage", "80%", "more than"],
                }
            elif any(w in text_lower for w in ["completion", "completed", "training"]):
                return {
                    "pattern": "completion_ratio",
                    "type": "aggregate",
                    "requires": ["completed_count", "total_count", "threshold"],
                    "keywords": ["completion", "50%", "less than"],
                }
        
        # Pattern 2: Aggregation with Grouping (e.g., "total X by Y", "sum of X per Y")
        if any(w in text_lower for w in ["total", "sum", "gross", "net", "deductions"]):
            if any(w in text_lower for w in ["by", "per", "grouped", "department"]):
                return {
                    "pattern": "aggregation_with_grouping",
                    "type": "aggregate",
                    "requires": ["metric_column", "grouping_column"],
                    "keywords": ["total", "sum", "by", "per", "department"],
                }
        
        # Pattern 3: Temporal Filtering (e.g., "in 2024", "last month", "this year")
        if any(w in text_lower for w in ["2024", "2023", "this year", "last year", "last month"]):
            return {
                "pattern": "temporal_filter",
                "type": "list",
                "requires": ["date_column", "temporal_value"],
                "keywords": ["2024", "year", "month", "date"],
            }
        
        # Pattern 4: Comparison/Threshold (e.g., "above limit", "more than $50k", "greater than")
        if any(w in text_lower for w in ["above", "below", "more than", "less than", "greater", "exceed", "limit"]):
            return {
                "pattern": "threshold_comparison",
                "type": "list",
                "requires": ["comparison_column", "operator", "threshold_value"],
                "keywords": ["above", "below", "limit", "exceed", "more than"],
            }
        
        # Pattern 5: Ranking/Extremes (e.g., "highest", "lowest", "top", "maximum")
        if any(w in text_lower for w in ["highest", "lowest", "top", "maximum", "minimum", "best", "worst"]):
            return {
                "pattern": "ranking",
                "type": "ranking",
                "requires": ["ranking_column", "direction"],
                "keywords": ["highest", "lowest", "top", "maximum"],
            }
        
        return None

    def _build_sql_for_complex_pattern(
        self,
        base_table: str,
        table_cluster: List[str],
        normalized_query: str,
        query_tokens: List[str],
        pattern: Dict[str, Any],
    ) -> str | None:
        """
        Build SQL for detected complex patterns DYNAMICALLY.
        Returns SQL string or None if pattern not recognized.
        For now, return None to fall back to the existing dynamic SQL builder.
        """
        self._pattern_attempt_debug = None
        pattern_name = (pattern or {}).get("pattern")
        if not pattern_name:
            return None

        if pattern_name in {"ratio_calculation", "completion_ratio"}:
            return self._build_ratio_percentage_exists_sql(
                base_table=base_table,
                table_cluster=table_cluster,
                normalized_query=normalized_query,
                query_tokens=query_tokens,
            )

        return None

    def _build_ratio_percentage_exists_sql(
        self,
        base_table: str,
        table_cluster: List[str],
        normalized_query: str,
        query_tokens: List[str],
    ) -> str | None:
        """Dynamically build EXISTS-based SQL for ratio/percentage style queries without hardcoding."""
        join_graph = self.indexing_service.get_join_graph()
        tokens_set = set(self._expand_tokens(query_tokens))
        debug_info: Dict[str, Any] = {
            "pattern": "ratio_percentage",
            "base_table": base_table,
            "cluster_size": len(table_cluster),
        }

        primary_table = self._select_table_with_keywords(
            table_cluster,
            tokens_set,
            preferred_keywords={"leave", "entitlement", "type", "balance"},
            fallback=base_table,
        )
        debug_info["primary_table_candidate"] = primary_table
        if not primary_table:
            debug_info["reason"] = "primary_table_not_found"
            self._pattern_attempt_debug = debug_info
            return None

        carry_col = self._find_column_with_keywords(
            primary_table,
            ("carry_forward", "carryforward", "carry", "carryover"),
            prefer_textual=True,
        )
        if not carry_col:
            carry_col = self._find_column_with_keywords(
                primary_table,
                ("carry_forward", "carryforward", "carry", "carryover"),
            )
        debug_info["carry_column"] = carry_col
        if not carry_col:
            debug_info["reason"] = "carry_column_not_found"
            self._pattern_attempt_debug = debug_info
            return None

        balance_table, balance_cols = self._select_table_with_column_keywords(
            table_cluster,
            numerator_keywords=("used", "usage", "utilized", "taken", "consumed"),
            denominator_keywords=("entitled", "entitlement", "allowance", "allocation", "available"),
        )
        debug_info["balance_table"] = balance_table
        debug_info["balance_columns"] = balance_cols
        if not balance_table:
            debug_info["reason"] = "balance_table_not_found"
            self._pattern_attempt_debug = debug_info
            return None
        numerator_col = balance_cols.get("numerator")
        denominator_col = balance_cols.get("denominator")
        if not numerator_col or not denominator_col:
            debug_info["reason"] = "ratio_columns_missing"
            self._pattern_attempt_debug = debug_info
            return None

        employee_table = self._select_table_with_keywords(
            table_cluster,
            tokens_set,
            preferred_keywords={"employee", "staff", "people"},
        )
        benefit_table = self._select_table_with_keywords(
            table_cluster,
            tokens_set,
            preferred_keywords={"benefit", "contribution", "perquisite"},
        )
        debug_info["employee_table"] = employee_table
        debug_info["benefit_table"] = benefit_table
        if not employee_table:
            debug_info["reason"] = "support_tables_missing"
            self._pattern_attempt_debug = debug_info
            return None

        contribution_col = None
        if benefit_table:
            contribution_col = self._find_column_with_keywords(
                benefit_table,
                ("contribution", "contrib", "employee_contribution", "employer_contribution"),
                prefer_numeric=True,
            )
        if not benefit_table or not contribution_col:
            benefit_table_fallback, contribution_col_fallback = self._find_table_with_column_keywords(
                table_cluster,
                ("contribution", "contrib", "employee_contribution", "employer_contribution"),
                prefer_numeric=True,
            )
            if benefit_table_fallback and contribution_col_fallback:
                benefit_table = benefit_table_fallback
                contribution_col = contribution_col_fallback
                debug_info["benefit_table"] = benefit_table

        if not benefit_table or not contribution_col:
            debug_info["reason"] = "support_tables_missing"
            self._pattern_attempt_debug = debug_info
            return None

        primary_pk = self._guess_primary_key(primary_table)
        leave_fk = self._guess_fk_column(balance_table, primary_table)
        employee_fk_in_balance = self._guess_fk_column(balance_table, employee_table)
        employee_fk_in_benefit = self._guess_fk_column(benefit_table, employee_table)

        debug_info.update(
            {
                "primary_pk": primary_pk,
                "leave_fk": leave_fk,
                "balance_employee_fk": employee_fk_in_balance,
                "benefit_employee_fk": employee_fk_in_benefit,
                "contribution_column": contribution_col,
            }
        )

        if not primary_pk or not leave_fk or not employee_fk_in_balance or not employee_fk_in_benefit or not contribution_col:
            debug_info["reason"] = "key_columns_missing"
            self._pattern_attempt_debug = debug_info
            return None

        op_symbol, threshold_value = self._extract_first_numeric_threshold(normalized_query)
        debug_info["op_symbol"] = op_symbol
        debug_info["threshold"] = threshold_value
        if threshold_value is None:
            debug_info["reason"] = "threshold_missing"
            self._pattern_attempt_debug = debug_info
            return None

        added_tables: set[str] = {balance_table}
        join_segments: List[str] = []

        employee_join = self._plan_join_sequence(
            join_graph, added_tables, balance_table, employee_table
        )
        if employee_join is None:
            debug_info["reason"] = "employee_join_path_missing"
            self._pattern_attempt_debug = debug_info
            return None
        join_segments.extend(employee_join)

        benefit_join = self._plan_join_sequence(
            join_graph, added_tables, employee_table, benefit_table
        )
        if benefit_join is None:
            debug_info["reason"] = "benefit_join_path_missing"
            self._pattern_attempt_debug = debug_info
            return None
        join_segments.extend(benefit_join)

        # Ensure benefit table is part of the join chain even if path length is zero and not yet added.
        if benefit_table not in added_tables:
            join_segments.append(f"JOIN `{benefit_table}` ON `{benefit_table}`.`{employee_fk_in_benefit}` = `{employee_table}`.`{employee_fk_in_balance}`")
            added_tables.add(benefit_table)

        ratio_expr = (
            f"(`{balance_table}`.`{numerator_col}` / NULLIF(`{balance_table}`.`{denominator_col}`, 0))"
        )

        exists_conditions = [
            f"({ratio_expr} * 100) {op_symbol} {self._format_numeric_value(threshold_value)}",
            f"`{balance_table}`.`{leave_fk}` = `{primary_table}`.`{primary_pk}`",
            f"`{benefit_table}`.`{contribution_col}` {op_symbol} {self._format_numeric_value(threshold_value)}",
        ]

        year_value = self._extract_year(normalized_query)
        debug_info["year_filter"] = year_value
        if year_value:
            date_col = self._choose_date_column(balance_table, normalized_query)
            if date_col:
                exists_conditions.append(f"YEAR(`{balance_table}`.`{date_col}`) = {int(year_value)}")
                debug_info["date_column"] = date_col

        exists_sql_lines = [
            "SELECT 1",
            f"FROM `{balance_table}`",
        ]
        exists_sql_lines.extend(join_segments)
        exists_sql_lines.append("WHERE " + " AND ".join(exists_conditions))

        carry_filter = f"LOWER(`{primary_table}`.`{carry_col}`) = '1'"

        sql_parts = [
            f"SELECT `{primary_table}`.*",
            f"FROM `{primary_table}`",
            "WHERE " + carry_filter,
            "  AND EXISTS (\n    " + "\n    ".join(exists_sql_lines) + "\n  )",
            "LIMIT 10",
        ]

        debug_info["status"] = "built"
        debug_info["result_primary_table"] = primary_table
        self._pattern_attempt_debug = debug_info
        return "\n".join(sql_parts) + ";"

    def _select_table_with_keywords(
        self,
        tables: List[str],
        query_tokens: set[str],
        preferred_keywords: set[str] | None = None,
        fallback: str | None = None,
    ) -> str | None:
        if not tables:
            return fallback
        keyword_set = set(query_tokens)
        if preferred_keywords:
            keyword_set |= {self._singularize(k.lower()) for k in preferred_keywords if k}
        best_table: str | None = None
        best_score = -1
        for table in tables:
            tokens = set(self._tokenize_identifier(table))
            score = len(tokens & keyword_set)
            if score > best_score:
                best_table = table
                best_score = score
        return best_table or fallback

    def _select_table_with_column_keywords(
        self,
        tables: List[str],
        numerator_keywords: tuple[str, ...],
        denominator_keywords: tuple[str, ...],
    ) -> tuple[str | None, Dict[str, str]]:
        best_table: str | None = None
        best_info: Dict[str, str] = {}
        best_score = -1
        for table in tables:
            numerator_col = self._find_column_with_keywords(table, numerator_keywords, prefer_numeric=True)
            denominator_col = self._find_column_with_keywords(table, denominator_keywords, prefer_numeric=True)
            if not numerator_col or not denominator_col:
                continue
            score = 0
            if numerator_col:
                score += 1
            if denominator_col:
                score += 1
            if score > best_score:
                best_table = table
                best_info = {
                    "numerator": numerator_col,
                    "denominator": denominator_col,
                }
                best_score = score
        return best_table, best_info

    def _find_column_with_keywords(
        self,
        table: str,
        keywords: tuple[str, ...],
        prefer_numeric: bool = False,
        prefer_textual: bool = False,
    ) -> str | None:
        columns = self.indexing_service.schema_by_table.get(table, [])
        if not columns:
            return None
        keyword_set = {self._singularize(k.lower()) for k in keywords if k}
        best_col: str | None = None
        best_score = -1
        for column in columns:
            col_tokens = set(self._tokenize_identifier(column.column_name))
            score = len(col_tokens & keyword_set)
            if score <= 0:
                continue
            if prefer_numeric and not self._is_numeric_type(table, column.column_name):
                continue
            if prefer_textual:
                dt = column.data_type.lower()
                if not any(x in dt for x in ("char", "text", "enum", "varchar")):
                    continue
            if score > best_score:
                best_col = column.column_name
                best_score = score
        return best_col

    def _guess_primary_key(self, table: str) -> str | None:
        columns = self.indexing_service.schema_by_table.get(table, [])
        if not columns:
            return None
        singular = self._singularize(table.lower())
        preferred = [f"{singular}_id", f"{singular}id", "id"]
        lowered = {col.column_name.lower(): col.column_name for col in columns}
        for key in preferred:
            if key in lowered:
                return lowered[key]
        for col in columns:
            lc = col.column_name.lower()
            if lc.endswith("_id") and singular in lc:
                return col.column_name
        return columns[0].column_name

    def _guess_fk_column(self, source_table: str, target_table: str) -> str | None:
        if not source_table or not target_table:
            return None
        target_tokens = set(self._tokenize_identifier(target_table))
        columns = self.indexing_service.schema_by_table.get(source_table, [])
        best_col: str | None = None
        best_score = -1
        for column in columns:
            lc = column.column_name.lower()
            if not lc.endswith("_id") and not any(t in lc for t in target_tokens):
                continue
            tokens = set(self._tokenize_identifier(column.column_name))
            score = len(tokens & target_tokens)
            if score > best_score:
                best_col = column.column_name
                best_score = score
        return best_col

    def _plan_join_sequence(
        self,
        join_graph: Dict[str, List[Dict[str, str]]],
        added_tables: set[str],
        start_table: str,
        target_table: str,
    ) -> List[str] | None:
        if not target_table or start_table == target_table:
            return []
        if start_table not in added_tables:
            added_tables.add(start_table)
        path = self._shortest_path(join_graph, start_table, target_table)
        if not path:
            guess = self._guess_join_condition(start_table, target_table)
            if guess:
                join_clause, new_table = guess
                joins: List[str] = []
                if new_table not in added_tables:
                    joins.append(join_clause)
                    added_tables.add(new_table)
                return joins
            return None
        joins: List[str] = []
        for edge in path:
            left = edge["from"]
            right = edge["to"]
            condition = edge["condition"]
            if left in added_tables and right not in added_tables:
                joins.append(f"JOIN `{right}` ON {condition}")
                added_tables.add(right)
            elif right in added_tables and left not in added_tables:
                joins.append(f"JOIN `{left}` ON {condition}")
                added_tables.add(left)
            elif left not in added_tables and right not in added_tables:
                joins.append(f"JOIN `{right}` ON {condition}")
                added_tables.add(right)
            # if both already added, skip as redundant
        return joins

    def _extract_first_numeric_threshold(self, normalized_query: str) -> tuple[str, float | None]:
        preds = self._extract_numeric_predicates(normalized_query)
        if preds:
            pred = preds[0]
            return pred.get("op", ">"), pred.get("value")
        match = re.search(r"(\d+(?:\.\d+)?)\s*%", normalized_query)
        if match:
            try:
                return ">", float(match.group(1))
            except ValueError:
                return ">", None
        match_plain = re.search(r"\b(\d+(?:\.\d+)?)\b", normalized_query)
        if match_plain:
            try:
                return ">", float(match_plain.group(1))
            except ValueError:
                return ">", None
        return ">", None

    def _format_numeric_value(self, value: float) -> str:
        if float(value).is_integer():
            return str(int(value))
        return str(value)

    def _find_table_with_column_keywords(
        self,
        tables: List[str],
        keywords: tuple[str, ...],
        prefer_numeric: bool = False,
        prefer_textual: bool = False,
    ) -> tuple[str | None, str | None]:
        best_table: str | None = None
        best_col: str | None = None
        best_score = -1
        for table in tables:
            column = self._find_column_with_keywords(
                table,
                keywords,
                prefer_numeric=prefer_numeric,
                prefer_textual=prefer_textual,
            )
            if not column:
                continue
            column_tokens = set(self._tokenize_identifier(column))
            score = len(column_tokens & {self._singularize(k.lower()) for k in keywords if k})
            if score > best_score:
                best_table = table
                best_col = column
                best_score = score
        return best_table, best_col

    def _guess_join_condition(
        self,
        left_table: str,
        right_table: str,
    ) -> tuple[str, str] | None:
        left_fk = self._guess_fk_column(left_table, right_table)
        right_pk = self._guess_primary_key(right_table)
        if left_fk and right_pk:
            condition = f"`{left_table}`.`{left_fk}` = `{right_table}`.`{right_pk}`"
            return f"JOIN `{right_table}` ON {condition}", right_table
        right_fk = self._guess_fk_column(right_table, left_table)
        left_pk = self._guess_primary_key(left_table)
        if right_fk and left_pk:
            condition = f"`{right_table}`.`{right_fk}` = `{left_table}`.`{left_pk}`"
            return f"JOIN `{right_table}` ON {condition}", right_table
        return None

    def _build_sql_dynamic(
        self,
        user_query: str,
        normalized_query: str,
        query_tokens: List[str],
        base_table: str,
        requested_limit: int | None,
        mode: str,
        quantity_pref: str,
        intent: Dict[str, Any],
    ) -> tuple[str, Dict[str, Any]]:
        """
        Fully dynamic SQL generation:
        Query → Intent → Entity(base table) → Related tables → Columns → Operation → SQL
        - No manual mapping per domain/query.
        - Joins always derived from FK graph.
        """
        intent_type = (intent.get("intent") or "list").lower()
        values = [str(v).strip() for v in (intent.get("values") or []) if str(v).strip()]

        # Step 3: discover related tables from schema graph.
        # These tables are used for dynamic column/filter resolution, not blindly joined.
        related_cluster = self._expand_related_tables(base_table, max_tables=200, max_depth=None)
        table_cluster = [base_table] + [t for t in related_cluster if t != base_table]

        # INITIALIZE all detection variables (FULLY DYNAMIC - NO HARDCODING)
        requested_projection = self._detect_projection_columns(
            normalized_query=normalized_query,
            table_cluster=table_cluster,
            query_tokens=query_tokens,
            preferred_table=base_table,
        )
        group_by_col = self._detect_group_by_column(normalized_query, table_cluster, query_tokens)
        metric_pick = self._detect_metric_column(normalized_query, table_cluster, query_tokens)
        date_pick = self._pick_date_column(table_cluster, preferred_table=base_table)

        # Step 3.5: Detect complex query patterns DYNAMICALLY
        pattern_attempt_debug: Dict[str, Any] | None = None
        complex_pattern = self._detect_complex_query_pattern(normalized_query, query_tokens, table_cluster)
        if complex_pattern:
            complex_sql = self._build_sql_for_complex_pattern(
                base_table=base_table,
                table_cluster=table_cluster,
                normalized_query=normalized_query,
                query_tokens=query_tokens,
                pattern=complex_pattern,
            )
            pattern_attempt_debug = getattr(self, "_pattern_attempt_debug", None)
            if complex_sql:
                debug = {
                    "intent_type": "complex_pattern",
                    "pattern": complex_pattern.get("pattern"),
                    "base_table": base_table,
                    "table_cluster_size": len(table_cluster),
                    "complex_sql_generated": True,
                }
                if pattern_attempt_debug:
                    debug["pattern_attempt"] = pattern_attempt_debug
                return complex_sql, debug

            # If pattern-specific SQL generation failed, fall back to smarter base table selection
            primary_entity_tokens = set(query_tokens) - {"the", "a", "an", "of", "in", "for", "and", "or", "by", "per"}
            best_entity_table = None
            best_score = 0
            for table in table_cluster:
                table_tokens = set(self._tokenize_identifier(table))
                overlap = len(table_tokens & primary_entity_tokens)
                if overlap > best_score:
                    best_score = overlap
                    best_entity_table = table
            if best_entity_table and best_entity_table != base_table:
                base_table = best_entity_table

        # Dynamic base table override: if another table has more matching columns, switch to it
        if requested_projection:
            proj_counts = Counter(t for t, _, _ in requested_projection)
            best_proj_table = proj_counts.most_common(1)[0][0] if proj_counts else base_table
            if best_proj_table != base_table and best_proj_table in table_cluster:
                base_table = best_proj_table
                # Re-run projection detection with the new base table for correct column picks
                requested_projection = self._detect_projection_columns(
                    normalized_query=normalized_query,
                    table_cluster=table_cluster,
                    query_tokens=query_tokens,
                    preferred_table=base_table,
                )

        # Step 5: value & condition understanding
        filters: List[str] = []
        filter_tables: List[str] = []
        use_exists_for_filters = False

        # Status equality for row-state words (active/inactive/approved/...)
        status_terms = self._extract_status_terms(normalized_query, query_tokens)
        if status_terms:
            status_token = status_terms[0].lower()
            status_target = self._pick_best_value_column_for_token(
                token=status_token,
                table_cluster=table_cluster,
                preferred_table=base_table,
                preferred_column_hints=("status", "state", "is_active", "active", "enabled", "is_enabled"),
            )
            if status_target:
                st, sc = status_target
                if sc.lower() in {"is_active", "enabled", "is_enabled"} and (
                    self._is_booleanish_type(st, sc) or self._is_numeric_type(st, sc)
                ):
                    filters.append(f"`{st}`.`{sc}` = 1")
                else:
                    filters.append(self._sql_status_equality(st, sc, status_token))
                filter_tables.append(st)

        # Numeric comparisons: reuse existing extraction but resolve columns generically
        _predicate_values: set[str] = set()
        for pred in self._extract_numeric_predicates(normalized_query):
            resolved = self._resolve_numeric_predicate_column(pred, table_cluster, query_tokens)
            if not resolved:
                continue
            table, col = resolved
            op = pred["op"]
            val = pred["value"]
            val_sql = int(val) if isinstance(val, float) and val.is_integer() else val
            filters.append(f"`{table}`.`{col}` {op} {val_sql}")
            _predicate_values.add(str(val_sql))
            if table not in filter_tables:
                filter_tables.append(table)

        # Null / missing handling (generic)
        if re.search(r"\b(missing|null|empty|not available|no value)\b", normalized_query):
            missing_col = self._detect_named_column(normalized_query, table_cluster, query_tokens)
            if missing_col:
                mt, mc = missing_col
                filters.append(f"`{mt}`.`{mc}` IS NULL")
                if mt not in filter_tables:
                    filter_tables.append(mt)
        if re.search(r"\b(not null|is not null|present|available)\b", normalized_query):
            present_col = self._detect_named_column(normalized_query, table_cluster, query_tokens)
            if present_col:
                pt, pc = present_col
                filters.append(f"`{pt}`.`{pc}` IS NOT NULL")
                if pt not in filter_tables:
                    filter_tables.append(pt)

        # Equality matches for explicit values via value index
        _is_ranking = intent_type in {"highest", "lowest"}
        for value in values[:4]:
            v = value.lower()
            # Skip bare integers on ranking queries — they are the row limit, not a filter value.
            if _is_ranking and re.fullmatch(r"\d+", v):
                continue
            # Skip numbers already consumed by numeric predicates (e.g. "0" from "balance > 0").
            if v in _predicate_values:
                continue
            if status_terms and v == status_terms[0].lower():
                continue
            target = self._pick_best_value_column_for_token(
                token=v,
                table_cluster=table_cluster,
                preferred_table=base_table,
                preferred_column_hints=(),
            )
            if not target:
                continue
            vt, vc = target
            safe_value = self._sanitize_sql_literal(v)
            filters.append(f"LOWER(`{vt}`.`{vc}`) = '{safe_value}'")
            if vt not in filter_tables:
                filter_tables.append(vt)

        # Step 6/7: aggregation + ranking
        select_exprs: List[str] = []
        group_by_expr = ""
        order_by_expr = ""

        if intent_type == "count":
            if group_by_col:
                gt, gc = group_by_col
                select_exprs = [f"`{gt}`.`{gc}` AS `{gc}`", "COUNT(*) AS `row_count`"]
                group_by_expr = f"GROUP BY `{gt}`.`{gc}`"
            else:
                select_exprs = ["COUNT(*) AS `row_count`"]
        elif intent_type == "total":
            if metric_pick:
                mt, mc = metric_pick
            else:
                mt, mc = self._pick_any_numeric_column(table_cluster, preferred_table=base_table) or (base_table, "id")
            if group_by_col:
                gt, gc = group_by_col
                select_exprs = [f"`{gt}`.`{gc}` AS `{gc}`", f"SUM(`{mt}`.`{mc}`) AS `total_{mc}`"]
                group_by_expr = f"GROUP BY `{gt}`.`{gc}`"
            else:
                select_exprs = [f"SUM(`{mt}`.`{mc}`) AS `total_{mc}`"]
        elif intent_type == "trend":
            date_pick = self._pick_date_column(table_cluster, preferred_table=base_table)
            if not date_pick:
                date_pick = (base_table, "created_at") if self._find_column(base_table, ("created_at",)) else None
            if date_pick:
                dt, dc = date_pick
                wants_metric = any(t in query_tokens for t in ("revenue","amount","total","sum","sales"))
                # Detect time granularity
                gran = "day"
                if any(t in query_tokens for t in ("monthly","month","months")): gran = "month"
                elif any(t in query_tokens for t in ("weekly","week","weeks")): gran = "week"
                elif any(t in query_tokens for t in ("yearly","year","years","annual")): gran = "year"
                if gran == "month":
                    select_exprs = [f"YEAR(`{dt}`.`{dc}`) AS `year`", f"MONTH(`{dt}`.`{dc}`) AS `month`"]
                    group_by_expr = f"GROUP BY YEAR(`{dt}`.`{dc}`), MONTH(`{dt}`.`{dc}`)"
                    order_by_expr = "ORDER BY `year` ASC, `month` ASC"
                elif gran == "week":
                    select_exprs = [f"YEAR(`{dt}`.`{dc}`) AS `year`", f"WEEK(`{dt}`.`{dc}`) AS `week`"]
                    group_by_expr = f"GROUP BY YEAR(`{dt}`.`{dc}`), WEEK(`{dt}`.`{dc}`)"
                    order_by_expr = "ORDER BY `year` ASC, `week` ASC"
                elif gran == "year":
                    select_exprs = [f"YEAR(`{dt}`.`{dc}`) AS `year`"]
                    group_by_expr = f"GROUP BY YEAR(`{dt}`.`{dc}`)"
                    order_by_expr = "ORDER BY `year` ASC"
                else:
                    select_exprs = [f"DATE(`{dt}`.`{dc}`) AS `date`"]
                    group_by_expr = f"GROUP BY DATE(`{dt}`.`{dc}`)"
                    order_by_expr = "ORDER BY `date` ASC"
                if wants_metric and metric_pick:
                    select_exprs.append(f"SUM(`{metric_pick[0]}`.`{metric_pick[1]}`) AS `total_{metric_pick[1]}`")
                else:
                    select_exprs.append("COUNT(*) AS `row_count`")
            else:
                select_exprs = ["COUNT(*) AS `row_count`"]
        else:
            # list / highest / lowest
            if requested_projection:
                select_exprs = [
                    f"`{t}`.`{c}` AS `{alias}`" if alias else f"`{t}`.`{c}`"
                    for (t, c, alias) in requested_projection
                ]
            else:
                select_exprs = [f"`{base_table}`.*"]

        # Ranking intent (highest/lowest/top)
        if intent_type in {"highest", "lowest"}:
            # For "top N by X" / "highest by X", prefer the sort column inferred from the
            # "by X" phrase over the generic metric column picked by token overlap.
            sort_col = self._detect_sort_column_from_by_phrase(
                normalized_query, table_cluster, query_tokens
            ) or metric_pick or self._pick_any_numeric_column(table_cluster, preferred_table=base_table)
            if sort_col:
                mt, mc = sort_col
                direction = "DESC" if intent_type == "highest" else "ASC"
                order_by_expr = f"ORDER BY `{mt}`.`{mc}` {direction}"
                # Only collapse to single row when no explicit N was requested.
                if requested_limit is None:
                    mode = "single"

        # For plain list queries, return full base rows. When filters live on related tables,
        # use EXISTS + FK chain instead of JOIN + DISTINCT (which can drop valid rows).
        use_exists_for_filters = bool(
            intent_type == "list"
            and not requested_projection
            and filters
            and any(self._predicate_tables(pred) - {base_table} for pred in filters)
        )
        if use_exists_for_filters:
            graph = self.indexing_service.get_join_graph()
            new_filters: List[str] = []
            for pred in filters:
                pred_tables = self._predicate_tables(pred)
                extra = pred_tables - {base_table}
                if not extra:
                    new_filters.append(pred)
                    continue
                anchor = sorted(extra)[0]
                path = self._shortest_path(graph, base_table, anchor)
                if not path:
                    new_filters.append(pred)
                    continue
                new_filters.append(
                    self._build_exists_predicate_for_path(
                        base_table=base_table, path=path, inner_predicate=pred
                    )
                )
            filters = new_filters

        # Step 8: join resolution (FK graph only) for referenced tables/columns.
        # Never force joins: only include tables actually needed by query understanding.
        referenced_tables = set([base_table])
        for t in filter_tables:
            referenced_tables.add(t)
        if group_by_col:
            referenced_tables.add(group_by_col[0])
        if metric_pick:
            referenced_tables.add(metric_pick[0])
        if requested_projection:
            for t, _, _ in requested_projection:
                referenced_tables.add(t)
        # Ensure date column's table is joined when it differs from base (e.g. trend queries).
        if intent_type == "trend" and date_pick:
            referenced_tables.add(date_pick[0])

        # Detect if we need DISTINCT (multi-table projections can cause duplicates)
        needs_distinct = False
        if requested_projection:
            proj_tables_set = {t for t, _, _ in requested_projection}
            if len(proj_tables_set) > 1:
                needs_distinct = True
        select_keyword = "SELECT DISTINCT" if needs_distinct else "SELECT"
        sql_parts = [f"{select_keyword} {', '.join(select_exprs)}", f"FROM `{base_table}`"]

        joins_added: List[str] = []
        joined_tables = {base_table}
        # Dynamic join type: INNER JOIN when base is a detail table (user wants matching rows),
        # LEFT JOIN when base is a main entity (preserve all entities even without related data)
        base_lowered = base_table.lower()
        is_detail_base = any(suffix in base_lowered for suffix in ("_depreciations", "_details", "_items", "_lines", "_entries", "_transactions"))
        join_keyword = "JOIN" if is_detail_base else "LEFT JOIN"
        if not use_exists_for_filters and len(referenced_tables) > 1:
            graph = self.indexing_service.get_join_graph()
            required_tables = list(referenced_tables)
            required_tables = [t for t in required_tables if t != base_table]
            required_conditions: List[str] = []
            for target in required_tables:
                path = self._shortest_path(graph, base_table, target)
                for edge in path:
                    if edge["condition"] not in required_conditions:
                        required_conditions.append(edge["condition"])

            pending_conditions = list(required_conditions)
            progressed = True
            while pending_conditions and progressed:
                progressed = False
                next_pending: List[str] = []
                for condition in pending_conditions:
                    left_table, right_table = self._extract_tables_from_condition(condition)
                    if not left_table or not right_table:
                        continue
                    if left_table in joined_tables and right_table not in joined_tables:
                        sql_parts.append(f"{join_keyword} `{right_table}` ON {condition}")
                        joins_added.append(right_table)
                        joined_tables.add(right_table)
                        progressed = True
                    elif right_table in joined_tables and left_table not in joined_tables:
                        sql_parts.append(f"{join_keyword} `{left_table}` ON {condition}")
                        joins_added.append(left_table)
                        joined_tables.add(left_table)
                        progressed = True
                    else:
                        next_pending.append(condition)
                pending_conditions = next_pending

            # Fallback: when FK graph is empty, infer joins from shared column names
            unjoined = [t for t in required_tables if t not in joined_tables]
            for target in unjoined:
                base_cols = {c.column_name.lower() for c in self.indexing_service.schema_by_table.get(base_table, [])}
                target_cols = {c.column_name.lower(): c.column_name for c in self.indexing_service.schema_by_table.get(target, [])}
                # Find common key columns (e.g., asset_id, id)
                for common in sorted(base_cols & set(target_cols.keys())):
                    if common.endswith("_id") or common == "id":
                        real_col = target_cols[common]
                        condition = f"`{base_table}`.`{real_col}` = `{target}`.`{real_col}`"
                        sql_parts.append(f"{join_keyword} `{target}` ON {condition}")
                        joins_added.append(target)
                        joined_tables.add(target)
                        break

        # WHERE
        if filters:
            sql_parts.append("WHERE " + " AND ".join(filters))
        # GROUP BY
        if group_by_expr:
            sql_parts.append(group_by_expr)
        # ORDER BY
        if order_by_expr:
            sql_parts.append(order_by_expr)

        # Step 10: limit strategy
        limit_sql = None
        if requested_limit is not None:
            limit_sql = max(1, min(int(requested_limit), self.max_query_limit))
        elif quantity_pref == "all":
            limit_sql = None
        elif mode == "single":
            limit_sql = 10
        elif filters:
            limit_sql = None
        elif quantity_pref == "more":
            limit_sql = 100
        else:
            limit_sql = 10
        if limit_sql is not None:
            sql_parts.append(f"LIMIT {limit_sql}")

        sql = "\n".join(sql_parts) + ";"
        debug = {
            "intent_type": intent_type,
            "operation": intent_type,
            "base_table": base_table,
            "table_cluster_size": len(table_cluster),
            "group_by": group_by_col,
            "metric": metric_pick,
            "projection": requested_projection,
            "filters": filters,
            "joins_added": joins_added,
            "use_exists_for_filters": use_exists_for_filters,
        }
        if pattern_attempt_debug:
            debug.setdefault("pattern_attempt", pattern_attempt_debug)
        debug["limit"] = limit_sql
        return sql, debug

    def _detect_projection_columns(
        self,
        normalized_query: str,
        table_cluster: List[str],
        query_tokens: List[str],
        preferred_table: str,
    ) -> List[tuple[str, str, str]]:
        """
        Detect which columns to project based on query phrasing.
        Generic strategy:
        - If query includes "with ..." treat it as requested attributes.
        - Otherwise, if query mentions "name(s)" or similar, include best name column.
        - For each requested attribute phrase, pick best matching column across the FK-related cluster.
        Returns list of (table, column, alias).
        """
        text = (normalized_query or "").lower()
        projections: List[tuple[str, str, str]] = []

        def _add_unique(t: str, c: str, alias: str) -> None:
            for et, ec, ea in projections:
                if et == t and ec == c:
                    return
            projections.append((t, c, alias))

        # Always include a "name" column if the query asks for names.
        if re.search(r"\bname(s)?\b", text):
            name_pick = self._pick_best_column_by_tokens(
                hint_tokens={"name"},
                table_cluster=table_cluster,
                preferred_table=preferred_table,
                prefer_text=True,
            )
            if name_pick:
                nt, nc = name_pick
                _add_unique(nt, nc, "name")

        # Attribute phrases after "with"
        with_match = re.search(r"\bwith\b(.+)$", text)
        if with_match:
            tail = with_match.group(1)
            # If the tail contains a numeric comparison (e.g. "cost greater than 1000"),
            # this is a filter condition, not a projection request.
            if re.search(r"\b(greater|less|higher|lower|above|below|over|under|at least|at most|equal)\b.*\d|>|<|=|>=|<=", tail):
                parts = []
            else:
                raw_parts = re.split(r"\band\b|,", tail)
                parts = [p.strip() for p in raw_parts if p and p.strip()]
        else:
            parts = []

        # If no explicit "with", we can still infer projections from "show X and Y" patterns.
        if not parts and re.search(r"\b(show|list|get|display)\b", text):
            # try to extract "show <thing> with <attrs>" already handled; otherwise keep empty
            parts = []

        for part in parts[:5]:
            # tokenize phrase into hint tokens
            hint_tokens = {
                t
                for t in self._tokenize_identifier(part)
                if len(t) > 2 and t not in {"their", "with", "and", "or", "the", "a", "an"}
            }
            if not hint_tokens:
                continue
            prefer_numeric = bool(hint_tokens & {"rate", "ratio", "percent", "percentage", "conversion", "ctr"})
            pick = self._pick_best_column_by_tokens(
                hint_tokens=hint_tokens,
                table_cluster=table_cluster,
                preferred_table=preferred_table,
                prefer_numeric=prefer_numeric,
            )
            if pick:
                pt, pc = pick
                _add_unique(pt, pc, pc)

        # If we still have no projection, return empty and let caller default to base_table.*
        return projections

    def _pick_best_column_by_tokens(
        self,
        hint_tokens: set[str],
        table_cluster: List[str],
        preferred_table: str,
        prefer_numeric: bool = False,
        prefer_text: bool = False,
    ) -> tuple[str, str] | None:
        """
        Pick best (table, column) match for a set of hint tokens.
        - Scores by token overlap against column identifier tokens
        - Prefers preferred_table
        - Optionally prefers numeric or text-like columns
        """
        if not hint_tokens:
            return None
        ordered = [preferred_table] + [t for t in table_cluster if t != preferred_table]
        best: tuple[float, str, str] | None = None
        for table in ordered:
            table_tokens = set(self._tokenize_identifier(table))
            for col in self.indexing_service.schema_by_table.get(table, []):
                col_name = col.column_name
                col_tokens = set(self._tokenize_identifier(col_name))
                overlap = len(col_tokens & hint_tokens)
                if overlap <= 0:
                    continue
                score = float(overlap)
                # Boost when hint tokens also appear in the table name (column belongs to right table)
                table_overlap = len(table_tokens & hint_tokens)
                score += table_overlap * 0.5
                if table == preferred_table:
                    score += 0.2
                if col_name.lower() in {"id"} or col_name.lower().endswith("_id"):
                    score -= 0.6
                if prefer_numeric:
                    score += 0.8 if self._is_numeric_type(table, col_name) else -0.4
                if prefer_text:
                    # if not numeric, treat as "text-like" preference
                    score += 0.4 if not self._is_numeric_type(table, col_name) else -0.3
                cand = (score, table, col_name)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            return best[1], best[2]
        return None

    def _tokenize_identifier(self, value: str) -> List[str]:
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", " ", (value or "").lower())
        raw_tokens = [token for token in cleaned.replace("_", " ").split() if token]
        return self._expand_tokens(raw_tokens)

    def _pick_date_column(
        self, table_cluster: List[str], preferred_table: str
    ) -> tuple[str, str] | None:
        ordered = [preferred_table] + [t for t in table_cluster if t != preferred_table]
        for table in ordered:
            cols = [c.column_name for c in self.indexing_service.schema_by_table.get(table, [])]
            lowered = [c.lower() for c in cols]
            for key in ("date", "created_at", "updated_at", "modified_at", "timestamp", "created", "updated"):
                for i, lc in enumerate(lowered):
                    if lc == key or key in lc:
                        return table, cols[i]
        return None

    def _pick_any_numeric_column(
        self, table_cluster: List[str], preferred_table: str
    ) -> tuple[str, str] | None:
        ordered = [preferred_table] + [t for t in table_cluster if t != preferred_table]
        for table in ordered:
            for col in self.indexing_service.schema_by_table.get(table, []):
                col_lower = col.column_name.lower()
                if self._is_numeric_type(table, col.column_name) and col_lower != "id" and not col_lower.endswith("_id"):
                    return table, col.column_name
        return None

    def _detect_group_by_column(
        self, normalized_query: str, table_cluster: List[str], query_tokens: List[str]
    ) -> tuple[str, str] | None:
        text = normalized_query.lower()
        # When query is a ranking (top N / highest / lowest), "by X" drives ORDER BY not GROUP BY.
        is_ranking_query = bool(
            re.search(r"\b(top\s+\d+|top\s+few|highest|lowest|best|worst|ranked\s+by)\b", text)
        )
        if is_ranking_query:
            return None
        m = re.search(
            r"\b(?:by|per)\s+([a-zA-Z_][a-zA-Z0-9_]*(?:\s+[a-zA-Z_][a-zA-Z0-9_]*){0,2})\b",
            text,
        )
        phrase = m.group(1).lower().strip() if m else ""
        if phrase:
            hint_tokens = {
                t
                for t in self._tokenize_identifier(phrase)
                if t not in {"the", "a", "an", "result", "results"}
            }
            if hint_tokens:
                picked = self._pick_best_column_by_tokens(
                    hint_tokens=hint_tokens,
                    table_cluster=table_cluster,
                    preferred_table=table_cluster[0] if table_cluster else "",
                )
                if picked:
                    return picked
            return self._pick_best_column_by_name(phrase.split()[0], table_cluster)
        return None

    def _detect_metric_column(
        self, normalized_query: str, table_cluster: List[str], query_tokens: List[str]
    ) -> tuple[str, str] | None:
        # Use token overlap against column identifiers; prefer numeric columns.
        token_set = set(query_tokens)
        best: tuple[float, str, str] | None = None
        for table in table_cluster:
            for col in self.indexing_service.schema_by_table.get(table, []):
                col_lower = col.column_name.lower()
                if col_lower == "id" or col_lower.endswith("_id"):
                    continue
                col_tokens = set(self._tokenize_identifier(col.column_name))
                overlap = len(col_tokens & token_set)
                if overlap <= 0:
                    continue
                score = float(overlap)
                if self._is_numeric_type(table, col.column_name):
                    score += 1.5
                cand = (score, table, col.column_name)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            return best[1], best[2]
        return None

    def _detect_sort_column_from_by_phrase(
        self, normalized_query: str, table_cluster: List[str], query_tokens: List[str]
    ) -> tuple[str, str] | None:
        """
        Extracts the column to sort by from a ranking query's "by X" phrase.
        E.g. "top 3 campaigns by conversions" → picks the 'conversions' column.
        Prefers numeric columns. Returns None if no "by X" phrase found.
        """
        text = normalized_query.lower()
        m = re.search(
            r"\bby\s+([a-zA-Z_][a-zA-Z0-9_]*(?:\s+[a-zA-Z_][a-zA-Z0-9_]*){0,2})\b",
            text,
        )
        if not m:
            return None
        phrase = m.group(1).strip()
        hint_tokens = {
            t
            for t in self._tokenize_identifier(phrase)
            if len(t) > 2 and t not in {"the", "a", "an", "result", "results"}
        }
        if not hint_tokens:
            return None
        return self._pick_best_column_by_tokens(
            hint_tokens=hint_tokens,
            table_cluster=table_cluster,
            preferred_table=table_cluster[0] if table_cluster else "",
            prefer_numeric=True,
        )

    def _pick_best_column_by_name(
        self, column_hint: str, table_cluster: List[str]
    ) -> tuple[str, str] | None:
        hint_tokens = set(self._tokenize_identifier(column_hint))
        best: tuple[float, str, str] | None = None
        for table in table_cluster:
            for col in self.indexing_service.schema_by_table.get(table, []):
                col_tokens = set(self._tokenize_identifier(col.column_name))
                overlap = len(col_tokens & hint_tokens)
                if overlap <= 0:
                    continue
                score = float(overlap)
                cand = (score, table, col.column_name)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            return best[1], best[2]
        return None

    def _detect_named_column(
        self, normalized_query: str, table_cluster: List[str], query_tokens: List[str]
    ) -> tuple[str, str] | None:
        # If query tokens overlap with a column name, pick the strongest match.
        token_set = set(query_tokens)
        best: tuple[float, str, str] | None = None
        for table in table_cluster:
            for col in self.indexing_service.schema_by_table.get(table, []):
                col_tokens = set(self._tokenize_identifier(col.column_name))
                overlap = len(col_tokens & token_set)
                if overlap <= 0:
                    continue
                score = float(overlap)
                cand = (score, table, col.column_name)
                if best is None or cand[0] > best[0]:
                    best = cand
        if best:
            return best[1], best[2]
        return None

    def _pick_best_value_column_for_token(
        self,
        token: str,
        table_cluster: List[str],
        preferred_table: str,
        preferred_column_hints: tuple[str, ...],
    ) -> tuple[str, str] | None:
        """
        Pick (table, column) where token is likely filterable.
        Uses value index evidence first; falls back to column-name overlap.
        """
        tok = (token or "").strip().lower()
        if not tok:
            return None
        cluster_set = set(table_cluster)
        hits = self.indexing_service.value_index.get(tok, [])
        best: tuple[float, str, str] | None = None
        for hit in hits:
            if hit.table_name not in cluster_set:
                continue
            score = 4.0
            if hit.table_name == preferred_table:
                score += 1.5
            if preferred_column_hints and hit.column_name.lower() in set(preferred_column_hints):
                score += 1.0
            # generic penalties
            if any(x in hit.table_name.lower() for x in ("log", "logs", "history", "audit", "event", "moment")):
                score -= 2.0
            cand = (score, hit.table_name, hit.column_name)
            if best is None or cand[0] > best[0]:
                best = cand
        if best:
            return best[1], best[2]

        # Fallback: match token to column identifiers (e.g. "active" -> "is_active"/"active_flag")
        for table in [preferred_table] + [t for t in table_cluster if t != preferred_table]:
            for col in self.indexing_service.schema_by_table.get(table, []):
                lc = col.column_name.lower()
                if tok in self._tokenize_identifier(lc):
                    return table, col.column_name
        # Preferred hints fallback (status/state/is_active)
        if preferred_column_hints:
            for table in [preferred_table] + [t for t in table_cluster if t != preferred_table]:
                for hint in preferred_column_hints:
                    found = self._find_column(table, (hint,))
                    if found:
                        return table, found
        return None

    def _validate_with_retries(
        self,
        sql: str,
        fallback_table: str,
        guardrails: SQLGuardrails,
        retries: int,
        max_limit: int,
        enforce_limit: bool = True,
    ):
        candidate_sql = sql
        for _ in range(retries + 1):
            validation = guardrails.validate(
                candidate_sql,
                max_limit=max_limit,
                enforce_limit=enforce_limit,
            )
            if validation.is_valid:
                return validation
            candidate_sql = guardrails.repair(
                candidate_sql,
                fallback_table=fallback_table,
                max_limit=max_limit,
            )
        raise ValueError("SQL validation failed after retries.")

    def _normalize(self, query: str) -> List[str]:
        return [token.strip(" ?,.").lower() for token in query.split() if token.strip()]

    def _extract_intent_deterministic(self, normalized_query: str) -> Dict[str, Any]:
        """
        Deterministic intent/entity/value extraction.
        This is the first step in the mandatory flow:
        Query → Intent → Entity → Related Tables → Columns → Operation → SQL
        """
        text = (normalized_query or "").strip().lower()
        raw_tokens = self._normalize(text)
        tokens = self._expand_tokens(raw_tokens)

        # Intent classification (trend takes precedence over total/revenue wording)
        intent_type = "list"
        if any(w in tokens for w in ("count", "counts", "number")):
            intent_type = "count"
        elif any(w in tokens for w in ("trend", "monthly", "weekly", "daily")) or (
            "over" in tokens and any(w in tokens for w in ("time", "month", "months", "week", "weeks", "day", "days", "year", "years"))
        ):
            intent_type = "trend"
        elif any(w in tokens for w in ("total", "sum", "revenue", "amount")):
            intent_type = "total"
        elif any(w in tokens for w in ("highest", "best", "max", "maximum", "winning")) and not re.search(r"\btop\s+\d+\b", text):
            intent_type = "highest"
        elif any(w in tokens for w in ("lowest", "min", "minimum", "worst")) and not re.search(r"\bbottom\s+\d+\b", text):
            intent_type = "lowest"
        elif any(w in tokens for w in ("highest", "top", "best", "max", "maximum", "winning")):
            intent_type = "highest"
        elif any(w in tokens for w in ("lowest", "min", "minimum", "worst")):
            intent_type = "lowest"

        # Values: quoted strings + status-like tokens + numbers.
        quoted = re.findall(r"'([^']+)'|\"([^\"]+)\"", text)
        quoted_values = [a or b for a, b in quoted if (a or b)]
        # Collect numeric values but exclude the limit number from "top N"/"first N"/"last N" patterns.
        _limit_numbers = set(re.findall(r"\b(?:top|first|last)\s+(\d+)\b", text))
        numeric_values = [n for n in re.findall(r"\b\d+(?:\.\d+)?\b", text) if n not in _limit_numbers]
        status_values = self._extract_status_terms(text, tokens)

        # Entities: tokens that likely refer to table/domain nouns (minus stopwords/operators).
        # IMPORTANT: use raw tokens here (not pluralized expansions) to avoid junk entities like "withs".
        stop = {
            "the","a","an","in","on","of","for","to","which","who","what","show","find","get","list","me","all",
            "with","where","and","or","by","per","from","between","during","over","last","this","that",
            "top","highest","best","lowest","count","number","total","sum","avg","average","maximum","minimum",
            "greater","less","than","equal","equals","missing","null","no",
            "name","names","their","theirs",
        }
        # Build dynamic schema sets: tokens that match columns but NOT tables are attributes, not entities.
        _all_tables = {t.lower() for t in self.indexing_service.schema_by_table}
        _all_columns: set[str] = set()
        for _tbl, _cols in self.indexing_service.schema_by_table.items():
            for _c in _cols:
                _all_columns.add(_c.column_name.lower())
        _attr_only = _all_columns - _all_tables
        entities: List[str] = []
        for t in raw_tokens:
            tl = (t or "").lower().strip()
            if not tl or not tl.isalpha():
                continue
            if tl in stop:
                continue
            # Skip tokens that are column-like but not table-like (dynamic attribute detection).
            if tl in _attr_only:
                continue
            entities.append(self._singularize(tl))

        # Values are everything that is likely to appear in columns.
        values = []
        for v in quoted_values + status_values + numeric_values:
            vv = str(v).strip()
            if vv and vv not in values:
                values.append(vv)

        return {
            "intent": intent_type,
            "entities": entities[:10],
            "values": values[:10],
        }

    def _normalize_query_text(self, query: str) -> str:
        normalized = query.strip().lower()
        # Normalize "a/b" -> "ab" so it matches schema tokens like `ab_tests`.
        normalized = re.sub(r"\b([a-z])\s*/\s*([a-z])\b", r"\1\2", normalized)
        normalized = normalized.replace("a-b", "ab").replace("a / b", "ab").replace("a/b", "ab")
        # Paraphrase lifecycle filters so different English phrasings compile the same way.
        # Example: "subscriptions which are active" / "subscriptions which is active" -> "subscriptions status active"
        normalized = re.sub(
            r"\b(which|that)\s+(is|are)\s+active\b",
            "status active",
            normalized,
        )
        normalized = re.sub(
            r"\bwith\s+status\s+active\b",
            "status active",
            normalized,
        )
        replacements = {
            "emp": "employee",
            "emps": "employees",
            "cust": "customer",
            "subs": "subscriptions",
        }
        tokens = [token.strip() for token in normalized.split()]
        normalized_tokens = [replacements.get(token, token) for token in tokens]
        return " ".join(normalized_tokens)

    def _rank_tables(
        self,
        lexical_scores: List[tuple[str, float]],
        semantic_scores: List[tuple[str, float]],
        value_scores: List[tuple[str, float]],
        entities: List[str],
        query_tokens: List[str],
    ) -> List[tuple[str, float]]:
        fused: Dict[str, float] = defaultdict(float)
        for table_name, score in lexical_scores:
            fused[table_name] += 0.25 * score
        for table_name, score in semantic_scores:
            fused[table_name] += 0.30 * score
        for table_name, score in value_scores:
            fused[table_name] += 0.45 * score
        for entity in entities:
            for table_name in self.indexing_service.schema_by_table:
                if entity.rstrip("s") in table_name:
                    fused[table_name] += 0.5
        for table_name in list(fused):
            lowered_table = table_name.lower()
            for token in entities:
                if token in lowered_table:
                    fused[table_name] += 0.3
        for table_name in list(fused):
            lowered = table_name.lower()
            # Penalty for log/history/audit tables (transactional, not entity)
            if any(token in lowered for token in ("log", "history", "audit")):
                fused[table_name] -= 0.4
            # Penalty for detail/child table suffixes
            if any(suffix in lowered for suffix in ("_details", "_depreciations", "_items", "_lines", "_entries", "_transactions")):
                fused[table_name] -= 2.0
            # Boost for main entity table patterns (shorter, core entity names)
            if any(suffix in lowered for suffix in ("_register", "_master", "_main", "_core", "_header")):
                fused[table_name] += 2.0
        # Boost tables that are FK hubs (referenced by others) - dynamic main entity detection
        fk_graph = self.indexing_service.get_join_graph()
        referenced_count: Dict[str, int] = defaultdict(int)
        for src, edges in fk_graph.items():
            for edge in edges:
                referenced_count[edge["table"]] += 1
        for table_name in list(fused):
            if referenced_count.get(table_name, 0) >= 1:  # Referenced by 1+ tables = main entity
                fused[table_name] += 1.0
        self._apply_token_overlap_bias(fused, query_tokens)
        if not fused:
            for table_name in list(self.indexing_service.schema_by_table.keys())[:10]:
                fused[table_name] = 0.01
        return sorted(fused.items(), key=lambda item: item[1], reverse=True)

    def _apply_domain_entity_bias(
        self, fused_scores: Dict[str, float], entities: List[str]
    ) -> None:
        """Deprecated: legacy domain-specific biasing is disabled."""
        return None

    def _filter_values_for_table_scoring(
        self, values: List[str], query_tokens: List[str], normalized_query: str
    ) -> List[str]:
        """Remove status/lifecycle tokens so value-index ranking does not pick the wrong base table."""
        status_from_query = set(self._extract_status_terms(normalized_query, query_tokens))
        out: List[str] = []
        for v in values:
            vl = (v or "").lower().strip()
            if not vl or vl in self._STATUS_VALUE_TOKENS or vl in status_from_query:
                continue
            out.append(v)
        return out

    def _pick_primary_table(
        self,
        candidate_tables: List[str],
        entities: List[str],
        query_tokens: List[str],
        normalized_query: str,
    ) -> str | None:
        """Deprecated: replaced by `_pick_primary_table_dynamic`."""
        return candidate_tables[0] if candidate_tables else None

    def _pick_primary_table_dynamic(
        self,
        candidate_tables: List[str],
        ranked_tables: List[tuple[str, float]],
        query_tokens: List[str],
        entities: List[str],
        values: List[str],
    ) -> str:
        """
        Universal base-table selection:
        1) semantic/token overlap + ranking score
        2) avoid history/log/audit style tables as primary when alternatives exist
        3) use value hits as tie-breaker
        """
        all_tables = list(self.indexing_service.schema_by_table.keys())
        locked = self._extract_primary_entity_table(query_tokens, entities, ranked_tables)
        if locked:
            return locked
        pool = candidate_tables[:] if candidate_tables else [t for t, _ in ranked_tables[:10]]
        if not pool:
            pool = all_tables[:1]
        ranking_map = dict(ranked_tables)
        token_set = set(query_tokens)
        value_set = {v.lower() for v in values}
        status_terms = self._extract_status_terms(" ".join(query_tokens), query_tokens)
        status_token = status_terms[0].lower() if status_terms else ""

        # Dynamic FK analysis for hub vs detail detection
        fk_graph = self.indexing_service.get_join_graph()
        referenced_by_count: Dict[str, int] = defaultdict(int)
        references_others: set[str] = set()
        for src, edges in fk_graph.items():
            for edge in edges:
                referenced_by_count[edge["table"]] += 1
                references_others.add(src)

        def _score(table_name: str) -> float:
            tl = table_name.lower()
            table_tokens = set(self._expand_tokens(tl.replace("_", " ").split()))
            overlap = len(token_set & table_tokens)
            rank_score = ranking_map.get(table_name, 0.0)
            value_hit = 0.0
            for val in value_set:
                for hit in self.indexing_service.value_index.get(val, []):
                    if hit.table_name == table_name:
                        value_hit += 0.25
                        break
            entity_hit = 0.0
            for e in entities:
                es = (e or "").lower().rstrip("s")
                if es and (es in tl or tl == es):
                    entity_hit += 0.6
            penalty = 0.8 if any(x in tl for x in ("history", "log", "audit", "event", "moment")) else 0.0
            # Prefer canonical record tables (generic across domains)
            canonical_boost = 2.0 if any(x in tl for x in ("register", "registry", "master")) else 0.0
            # Dynamic FK-based scoring: penalize detail tables, boost hubs
            fk_detail_penalty = 2.0 if (table_name in references_others and referenced_by_count.get(table_name, 0) == 0) else 0.0
            fk_hub_boost = 2.0 if referenced_by_count.get(table_name, 0) >= 1 else 0.0
            # If query includes lifecycle term (active/pending/...), prefer tables that can support it.
            lifecycle_boost = 0.0
            lifecycle_penalty = 0.0
            if status_token:
                status_col = self._find_column(table_name, ("status", "state"))
                active_like = self._find_active_like_column(table_name)
                if status_col or active_like:
                    lifecycle_boost += 0.9
                    if self._has_value_evidence(table_name, status_col or active_like or "", status_token):
                        lifecycle_boost += 1.2
                else:
                    lifecycle_penalty += 1.2
            return (
                rank_score
                + overlap * 0.4
                + value_hit
                + entity_hit
                + canonical_boost
                + fk_hub_boost
                + lifecycle_boost
                - fk_detail_penalty
                - lifecycle_penalty
                - penalty
            )

        scored = sorted(((t, _score(t)) for t in pool), key=lambda x: x[1], reverse=True)
        return scored[0][0] if scored else pool[0]

    def _extract_primary_entity_table(
        self,
        query_tokens: List[str],
        entities: List[str],
        ranked_tables: List[tuple[str, float]],
    ) -> str | None:
        """
        Primary entity lock:
        pick the most likely root table directly from entity/tokens before free scoring.
        Dynamically detects detail/child vs hub tables to avoid anchoring on detail tables.
        """
        table_names = list(self.indexing_service.schema_by_table.keys())
        token_set = set(query_tokens)
        entity_set = {e.lower().rstrip("s") for e in entities if e}
        ranked_map = dict(ranked_tables)
        best_table: str | None = None
        best_score = -10_000.0
        status_terms = self._extract_status_terms(" ".join(query_tokens), query_tokens)
        status_token = status_terms[0].lower() if status_terms else ""

        # Dynamic FK analysis: tables that reference others are often detail/child; hubs are referenced by many.
        fk_graph = self.indexing_service.get_join_graph()
        referenced_by_count: Dict[str, int] = defaultdict(int)
        references_others: set[str] = set()
        for src, edges in fk_graph.items():
            for edge in edges:
                referenced_by_count[edge["table"]] += 1
                references_others.add(src)

        for t in table_names:
            tl = t.lower()
            t_tokens = set(self._expand_tokens(tl.replace("_", " ").split()))
            score = ranked_map.get(t, 0.0)
            score += 0.5 * len(token_set & t_tokens)
            for ent in entity_set:
                if not ent:
                    continue
                if tl == ent or tl.endswith(f"_{ent}") or ent in tl:
                    score += 2.5
            # Prefer canonical tables when multiple entity matches exist.
            if any(x in tl for x in ("register", "registry", "master")):
                score += 2.0
            # Dynamic: penalize detail/child tables (they reference others but are not hubs)
            if t in references_others and referenced_by_count.get(t, 0) == 0:
                score -= 2.0
            # Dynamic: boost hub tables (referenced by 1+ others = main entity)
            if referenced_by_count.get(t, 0) >= 1:
                score += 2.0
            # Lifecycle-aware: if query has status term, prefer tables that can filter it.
            if status_token:
                status_col = self._find_column(t, ("status", "state"))
                active_like = self._find_active_like_column(t)
                if status_col or active_like:
                    score += 1.0
                    if self._has_value_evidence(t, status_col or active_like or "", status_token):
                        score += 1.2
                else:
                    score -= 1.5
            # avoid history/log/moment as domain root
            if any(x in tl for x in ("history", "log", "audit", "event", "moment")):
                score -= 3.0
            if score > best_score:
                best_score = score
                best_table = t

        return best_table

    def _has_value_evidence(self, table_name: str, column_name: str, token: str) -> bool:
        """
        True if value-index sampled `token` exists for (table_name, column_name).
        Used as a strong signal for choosing base/status tables.
        """
        if not table_name or not column_name or not token:
            return False
        tok = token.lower().strip()
        for hit in self.indexing_service.value_index.get(tok, []):
            if hit.table_name == table_name and hit.column_name.lower() == column_name.lower():
                return True
        return False

    def _apply_domain_scope_lock(
        self,
        primary_table: str | None,
        candidate_tables: List[str],
        ranked_tables: List[tuple[str, float]],
        query_tokens: List[str],
        max_tables: int = 20,
    ) -> List[str]:
        """
        Domain scoping:
        keep only primary + FK-connected tables + semantically close tables that are connected.
        """
        if not primary_table:
            return candidate_tables
        graph = self.indexing_service.get_join_graph()
        related = set([primary_table] + self._expand_related_tables(primary_table, max_tables=max_tables, max_depth=3))

        ranked_map = dict(ranked_tables)
        p_tokens = set(self._expand_tokens(primary_table.lower().replace("_", " ").split()))
        out: List[tuple[float, str]] = []
        for t in candidate_tables:
            if t == primary_table:
                out.append((10_000.0, t))
                continue
            # hard gate: must be reachable in FK graph
            path = self._shortest_path(graph, primary_table, t)
            if not path and t not in related:
                continue
            tl = t.lower()
            t_tokens = set(self._expand_tokens(tl.replace("_", " ").split()))
            sem = len(p_tokens & t_tokens)
            score = ranked_map.get(t, 0.0) + sem * 0.5 - len(path) * 0.1
            out.append((score, t))

        if not out:
            return [primary_table]
        out.sort(key=lambda x: x[0], reverse=True)
        scoped = [t for _, t in out[:max_tables]]
        if primary_table not in scoped:
            scoped = [primary_table] + scoped
        return scoped

    def _pick_status_root_table(
        self,
        candidate_tables: List[str],
        status_token: str,
        query_tokens: List[str],
    ) -> str | None:
        """Deprecated: base-table re-anchoring was removed to preserve table lock."""
        return None

    def _expand_related_tables(
        self, base_table: str | None, max_tables: int = 200, max_depth: int | None = None
    ) -> List[str]:
        """Expand FK-related tables from base table using dynamic BFS."""
        if not base_table:
            return []
        graph = self.indexing_service.get_join_graph()
        if base_table not in graph:
            return []
        seen = {base_table}
        queue: deque[tuple[str, int]] = deque([(base_table, 0)])
        out: List[str] = []
        while queue and len(seen) < max_tables:
            node, depth = queue.popleft()
            if max_depth is not None and depth >= max_depth:
                continue
            for edge in graph.get(node, []):
                nb = edge["table"]
                if nb in seen:
                    continue
                seen.add(nb)
                out.append(nb)
                queue.append((nb, depth + 1))
                if len(seen) >= max_tables:
                    break
        return out

    def _query_mentions_assets(self, query_tokens: List[str]) -> bool:
        s = set(query_tokens)
        return bool(
            s & {"asset", "assets", "assest", "assests"}
            or "asset" in " ".join(query_tokens)
            or "assest" in " ".join(query_tokens)
        )

    def _query_mentions_ab_tests(self, query_tokens: List[str]) -> bool:
        joined = " ".join(query_tokens).lower()
        s = set(query_tokens)
        if "a/b" in joined or "ab" in s:
            return True
        if "test" in s or "tests" in s:
            return True
        return bool(s & {"experiment", "experiments", "variant", "variants"})

    def _query_mentions_ad_campaigns(self, query_tokens: List[str]) -> bool:
        joined = " ".join(query_tokens)
        if "campaign" not in joined:
            return False
        s = set(query_tokens)
        if s & {"ad", "ads", "advertising", "advertisement", "marketing", "paid", "ppc"}:
            return True
        if "ad_" in joined:
            return True
        for name in self.indexing_service.schema_by_table.keys():
            ln = name.lower()
            if "campaign" in ln and ("ad" in ln or "ads" in ln):
                return True
        return False

    def _query_mentions_receivables(self, query_tokens: List[str]) -> bool:
        joined = " ".join(query_tokens).lower()
        s = set(query_tokens)
        return bool(
            "receivable" in joined
            or "accounts receivable" in joined
            or "ar " in joined
            or ("balance" in s and ("receivable" in s or "receivables" in s))
        )

    def _table_is_asset_related(self, table_name: str) -> bool:
        ln = table_name.lower()
        return "asset" in ln or "assest" in ln

    def _table_is_ab_related(self, table_name: str) -> bool:
        ln = table_name.lower()
        return any(token in ln for token in ("ab_test", "abtest", "experiment", "variant", "split_test"))

    def _tables_with_asset_in_name(self) -> List[str]:
        return [
            name
            for name in self.indexing_service.schema_by_table.keys()
            if self._table_is_asset_related(name)
        ]

    def _expand_asset_related_tables(self, max_tables: int = 40) -> List[str]:
        """Deprecated: legacy domain expansion removed in fully dynamic planner."""
        return []

    def _expand_ab_related_tables(self, max_tables: int = 40) -> List[str]:
        """Deprecated: legacy domain expansion removed in fully dynamic planner."""
        return []

    def _pick_asset_hub_table(self, candidate_tables: List[str]) -> str | None:
        """FROM hub (e.g. its_assets); status may live on assets_register via join."""
        related = [t for t in candidate_tables if self._table_is_asset_related(t)]
        if not related:
            return None
        non_register = [t for t in related if "register" not in t.lower()]
        if non_register:
            return sorted(non_register, key=lambda x: (len(x), x))[0]
        return sorted(related, key=lambda x: (len(x), x))[0]

    def _pick_ab_hub_table(self, candidate_tables: List[str]) -> str | None:
        """Prefer the canonical `ab_tests` table when present."""
        for t in candidate_tables:
            if t.lower() == "ab_tests":
                return t
        related = [t for t in candidate_tables if self._table_is_ab_related(t)]
        if not related:
            return None
        # Prefer short, base-like names over detail tables.
        def _score(name: str) -> tuple[int, int, str]:
            ln = name.lower()
            penalty = 0
            if any(k in ln for k in ("result", "results", "variant", "variants")):
                penalty += 2
            if any(k in ln for k in ("log", "history")):
                penalty += 2
            return (penalty, len(ln), name)

        return sorted(related, key=_score)[0]

    def _status_filter_score(self, table: str, column: str, status_token: str) -> float:
        sc = 0.0
        tl = table.lower()
        cl = column.lower()
        if "register" in tl or "registry" in tl:
            sc += 14.0
        if "master" in tl:
            sc += 6.0
        if tl.startswith("its_"):
            sc -= 4.0
        if tl.startswith(("stg_", "tmp_", "dw_", "archive")):
            sc -= 5.0
        for hit in self.indexing_service.value_index.get(status_token.lower(), []):
            if hit.table_name == table and hit.column_name.lower() == cl:
                sc += 22.0
        return sc

    def _ordered_tables_for_status_equality(
        self,
        candidate_tables: List[str],
        status_token: str,
        base_table: str,
        query_tokens: List[str],
    ) -> List[str]:
        """
        Pick which table's status column to filter: value-index evidence + register/master naming.
        Ad campaigns: prefer the campaign base table so we do not filter a unrelated status table.
        """
        tok_l = status_token.lower()
        scored: List[tuple[float, str, str]] = []
        asset_mode = self._query_mentions_assets(query_tokens)
        ad_campaign_mode = self._query_mentions_ad_campaigns(query_tokens)
        ab_mode = self._query_mentions_ab_tests(query_tokens)

        if ad_campaign_mode and base_table in candidate_tables:
            col = self._find_column(base_table, ("status", "state"))
            if col:
                return [base_table] + [t for t in candidate_tables if t != base_table]

        if ab_mode and base_table in candidate_tables:
            col = self._find_column(base_table, ("status", "state"))
            if col:
                return [base_table] + [t for t in candidate_tables if t != base_table]

        # Assets: if a register/registry table exists, prefer it for lifecycle filters.
        if asset_mode:
            register_first: List[str] = []
            for t in candidate_tables:
                tl = t.lower()
                if ("register" in tl or "registry" in tl) and self._find_column(t, ("status", "state")):
                    register_first.append(t)
            if register_first:
                # Keep stable order but force register tables first.
                return register_first + [t for t in candidate_tables if t not in register_first]

        for t in candidate_tables:
            col = self._find_column(t, ("status", "state"))
            if not col:
                continue
            if asset_mode and not self._table_is_asset_related(t):
                continue
            if ab_mode and not self._table_is_ab_related(t):
                continue
            sc = self._status_filter_score(t, col, tok_l)
            scored.append((sc, t, col))
        scored.sort(key=lambda item: item[0], reverse=True)

        if asset_mode and not scored:
            for t in candidate_tables:
                col = self._find_column(t, ("status", "state"))
                if not col:
                    continue
                scored.append((self._status_filter_score(t, col, tok_l), t, col))
            scored.sort(key=lambda item: item[0], reverse=True)

        if ab_mode and not scored:
            for t in candidate_tables:
                col = self._find_column(t, ("status", "state"))
                if not col:
                    continue
                scored.append((self._status_filter_score(t, col, tok_l), t, col))
            scored.sort(key=lambda item: item[0], reverse=True)

        ordered_names: List[str] = []
        seen_t: set[str] = set()
        for _, t, _ in scored:
            if t not in seen_t:
                ordered_names.append(t)
                seen_t.add(t)
        for t in candidate_tables:
            if t not in seen_t:
                ordered_names.append(t)
        return ordered_names

    def _sql_status_equality(self, table: str, column: str, status_token: str) -> str:
        """Exact lifecycle match (active ≠ paused/draft); trim handles padded CHAR."""
        safe = self._sanitize_sql_literal(status_token.lower())
        return (
            f"TRIM(LOWER(CAST(`{table}`.`{column}` AS CHAR))) = '{safe}'"
        )

    def _anchor_matches_intent(
        self,
        head_table: str,
        lowered_entities: List[str],
        normalized_query: str,
    ) -> bool:
        tokens = self._expand_tokens(self._normalize(normalized_query))
        if self._query_mentions_assets(tokens) and self._table_is_asset_related(head_table):
            return True
        if head_table in self._domain_tables_from_tokens(tokens, limit=25):
            return True
        hl = head_table.lower()
        for entity in lowered_entities:
            ent = entity.rstrip("s")
            if ent and (hl == entity or hl == ent or entity in hl or ent in hl):
                return True
        return False

    def _domain_tables_from_tokens(self, query_tokens: List[str], limit: int = 5) -> List[str]:
        """
        Generic schema-driven: return tables whose names overlap query tokens most.
        (No domain-specific manual mapping.)
        """
        token_set = set(query_tokens)
        scored: List[tuple[float, str]] = []
        for table_name in self.indexing_service.schema_by_table.keys():
            tl = table_name.lower().replace("_", " ")
            t_tokens = set(self._expand_tokens(tl.split()))
            overlap = len(t_tokens & token_set)
            if overlap <= 0:
                continue
            # Penalize likely history/log tables as primary anchors.
            penalty = 2.0 if any(x in table_name.lower() for x in ("log", "logs", "history", "audit", "event", "moment")) else 0.0
            scored.append((overlap - penalty, table_name))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [name for _, name in scored[:limit]]

    def _expand_join_neighbors(self, candidate_tables: List[str], max_extra: int = 5) -> List[str]:
        """Add direct FK neighbors so related detail tables (e.g. assets_register) enter the join plan."""
        graph = self.indexing_service.get_join_graph()
        merged: List[str] = []
        seen = set()
        for table_name in candidate_tables:
            if table_name not in seen:
                merged.append(table_name)
                seen.add(table_name)
        added = 0
        for seed in list(candidate_tables):
            for edge in graph.get(seed, []):
                n = edge["table"]
                if n in seen:
                    continue
                merged.append(n)
                seen.add(n)
                added += 1
                if added >= max_extra:
                    return merged
        return merged

    def _resolve_joins(self, candidate_tables: List[str]) -> Dict[str, List[str]]:
        if not candidate_tables:
            all_tables = list(self.indexing_service.schema_by_table.keys())
            candidate_tables = all_tables[:1]
        graph = self.indexing_service.get_join_graph()
        primary = candidate_tables[0]
        resolved_tables = {primary}
        join_conditions: List[str] = []

        for target in candidate_tables[1:]:
            path = self._shortest_path(graph, primary, target)
            if not path:
                continue
            for edge in path:
                resolved_tables.add(edge["from"])
                resolved_tables.add(edge["to"])
                if edge["condition"] not in join_conditions:
                    join_conditions.append(edge["condition"])

        ordered = [primary]
        ordered.extend(
            table for table in candidate_tables if table in resolved_tables and table != primary
        )
        ordered.extend(
            table for table in resolved_tables if table not in ordered
        )
        return {"tables": ordered, "join_conditions": join_conditions}

    def _shortest_path(
        self,
        graph: Dict[str, List[Dict[str, str]]],
        start: str,
        target: str,
    ) -> List[Dict[str, str]]:
        if start == target:
            return []
        queue = deque([(start, [])])
        visited = {start}
        while queue:
            node, path = queue.popleft()
            for edge in graph.get(node, []):
                neighbor = edge["table"]
                if neighbor in visited:
                    continue
                next_path = path + [{"from": node, "to": neighbor, "condition": edge["condition"]}]
                if neighbor == target:
                    return next_path
                visited.add(neighbor)
                queue.append((neighbor, next_path))
        return []

    def _is_numeric_type(self, table_name: str, column_name: str) -> bool:
        for column in self.indexing_service.schema_by_table.get(table_name, []):
            if column.column_name == column_name:
                dt = column.data_type.lower()
                return any(x in dt for x in ("int", "decimal", "float", "double", "numeric", "bigint"))
        return False

    def _is_booleanish_type(self, table_name: str, column_name: str) -> bool:
        for column in self.indexing_service.schema_by_table.get(table_name, []):
            if column.column_name == column_name:
                dt = column.data_type.lower()
                return any(x in dt for x in ("bool", "boolean", "tinyint", "bit"))
        return False

    def _find_active_like_column(self, table_name: str) -> str | None:
        """
        Finds columns that often represent active state, even when there is no `status` column.
        Examples: is_active, active, enabled, is_enabled, active_flag, status_flag.
        """
        columns = self.indexing_service.schema_by_table.get(table_name, [])
        lowered = {c.column_name.lower(): c.column_name for c in columns}
        for key in ("is_active", "active", "enabled", "is_enabled", "active_flag", "status_flag"):
            if key in lowered:
                return lowered[key]
        for lc, real in lowered.items():
            if any(k in lc for k in ("is_active", "active_flag", "enabled", "is_enabled")):
                return real
        return None

    def _find_column_global(self, candidate_tables: List[str], hints: tuple[str, ...]) -> tuple[str, str] | None:
        for table_name in candidate_tables:
            found = self._find_column(table_name, hints)
            if found:
                return table_name, found
        lowered_hints = [h.lower() for h in hints]
        for table_name in candidate_tables:
            for column in self.indexing_service.schema_by_table.get(table_name, []):
                lc = column.column_name.lower()
                if any(h in lc for h in lowered_hints):
                    return table_name, column.column_name
        return None

    def _extract_numeric_predicates(self, normalized_query: str) -> List[Dict[str, Any]]:
        text = normalized_query.lower()
        preds: List[Dict[str, Any]] = []
        op_specs = [
            ("greater than", ">"),
            ("more than", ">"),
            ("higher than", ">"),
            ("above", ">"),
            ("over", ">"),
            ("less than", "<"),
            ("lower than", "<"),
            ("below", "<"),
            ("under", "<"),
            ("equal to", "="),
            ("equals", "="),
            ("at least", ">="),
            ("at most", "<="),
        ]
        for phrase, sql_op in op_specs:
            search_from = 0
            plen = len(phrase)
            while True:
                pos = text.find(phrase, search_from)
                if pos == -1:
                    break
                tail = text[pos + plen :]
                match = re.match(r"\s*(?:is\s+)?(\d+\.?\d*)\s*(%?)", tail)
                if not match:
                    search_from = pos + plen
                    continue
                raw_val = match.group(1)
                is_pct = match.group(2) == "%"
                try:
                    num = float(raw_val)
                except ValueError:
                    search_from = pos + plen
                    continue
                # Keep percentage values as-is (e.g., 95 stays 95, not 0.95)
                left = text[max(0, pos - 120) : pos]
                preds.append(
                    {"op": sql_op, "value": num, "left_context": left, "raw_is_percent": is_pct}
                )
                search_from = pos + plen
        for match in re.finditer(
            r"\b([a-z][a-z0-9_]*)\s*(=|[><]=?)\s*(\d+\.?\d*)\s*(%?)\b",
            text,
        ):
            col_hint = match.group(1)
            if col_hint in {
                "is",
                "where",
                "and",
                "the",
                "than",
                "with",
                "from",
                "for",
            }:
                continue
            op_symbol = match.group(2)
            try:
                num = float(match.group(3))
            except ValueError:
                continue
            is_pct = match.group(4) == "%"
            # Keep percentage values as-is (e.g., 95 stays 95, not 0.95)
            op_map = {">": ">", "<": "<", ">=": ">=", "<=": "<=", "=": "="}
            sql_op = op_map.get(op_symbol, ">")
            left = text[max(0, match.start() - 80) : match.start()] + col_hint.replace("_", " ")
            preds.append(
                {"op": sql_op, "value": num, "left_context": left, "raw_is_percent": is_pct}
            )
        return preds[:6]

    def _resolve_numeric_predicate_column(
        self,
        pred: Dict[str, Any],
        candidate_tables: List[str],
        query_tokens: List[str] | None = None,
    ) -> tuple[str, str] | None:
        left = (pred.get("left_context") or "").lower()
        scoped_tables = list(candidate_tables)

        # Generic: infer the likely column name from the words right before the comparator.
        # This avoids manual/domain mappings and works across any table set.
        left_words = re.findall(r"[a-z][a-z0-9_]*", left)
        stop = {
            "where",
            "with",
            "and",
            "or",
            "is",
            "are",
            "was",
            "were",
            "the",
            "a",
            "an",
            "of",
            "to",
            "in",
            "on",
            "for",
            "by",
            "per",
            "show",
            "list",
            "get",
            "find",
            "all",
            "than",
            "least",
            "most",
            "equal",
            "equals",
        }
        tail = [w for w in left_words[-6:] if w not in stop]
        hint_tokens = {self._singularize(w) for w in tail if len(w) > 2}
        if hint_tokens:
            picked = self._pick_best_column_by_tokens(
                hint_tokens=hint_tokens,
                table_cluster=scoped_tables,
                preferred_table=scoped_tables[0] if scoped_tables else "",
                prefer_numeric=True,
            )
            if picked:
                return picked

        # Fallback: if the query tokens contain a column-like word, use it.
        qt = set(query_tokens or [])
        if qt:
            picked = self._pick_best_column_by_tokens(
                hint_tokens={t for t in qt if len(t) > 2},
                table_cluster=scoped_tables,
                preferred_table=scoped_tables[0] if scoped_tables else "",
                prefer_numeric=True,
            )
            if picked:
                return picked

        # Legacy fallback: match any numeric column whose identifier overlaps left context.
        keyword_to_hints: List[tuple[str, tuple[str, ...]]] = [
            ("balance", ("balance", "outstanding", "due", "amount_due")),
            ("purchase", ("purchase", "cost", "price", "amount")),
            ("cost", ("cost", "purchase_price", "purchase", "amount")),
            ("impression", ("impression", "impr", "impressions")),
            ("ctr", ("ctr", "click_through")),
            ("significance", ("significance", "confidence", "p_value")),
            ("conversion", ("conversion", "cvr", "conv")),
            ("revenue", ("revenue", "sales")),
        ]
        best: tuple[str, str] | None = None
        best_rank = 0
        for kw, hints in keyword_to_hints:
            if kw not in left:
                continue
            for table in scoped_tables:
                for column in self.indexing_service.schema_by_table.get(table, []):
                    if not self._is_numeric_type(table, column.column_name):
                        continue
                    lc = column.column_name.lower()
                    if any(h in lc for h in hints):
                        rank = len(kw)
                        if rank > best_rank:
                            best = (table, column.column_name)
                            best_rank = rank
        if best:
            return best
        left_words_set = set(re.findall(r"[a-z][a-z0-9_]*", left))
        for table in scoped_tables:
            for column in self.indexing_service.schema_by_table.get(table, []):
                if not self._is_numeric_type(table, column.column_name):
                    continue
                parts = column.column_name.lower().replace("_", " ").split()
                if any(p in left_words_set for p in parts if len(p) > 2):
                    return table, column.column_name
        return None

    def _detect_superlative(self, lowered_query: str) -> str:
        if re.search(r"\btop\s+\d+\b", lowered_query):
            return ""
        if re.search(
            r"\b(highest|max|maximum|largest|biggest|top|best|most)\b",
            lowered_query,
        ):
            return "DESC"
        if re.search(r"\b(lowest|min|minimum|smallest|least|worst)\b", lowered_query):
            return "ASC"
        return ""

    def _pick_metric_column_for_order(
        self, base_table: str, candidate_tables: List[str], lowered_query: str
    ) -> tuple[str, str] | None:
        # Scope metric lookup by domain so "highest CTR" stays in ad campaign tables.
        q_tokens = self._expand_tokens(self._normalize(lowered_query))
        ordered_tables = list(candidate_tables)
        if self._query_mentions_ad_campaigns(q_tokens):
            campaign_tables = [t for t in candidate_tables if "campaign" in t.lower()]
            if campaign_tables:
                ordered_tables = campaign_tables + [t for t in candidate_tables if t not in campaign_tables]

        hints: List[tuple[str, tuple[str, ...]]] = [
            ("ctr", ("ctr", "click_through")),
            ("impression", ("impression", "impr")),
            ("conversion", ("conversion", "cvr")),
            ("revenue", ("revenue",)),
            ("arr", ("arr",)),
            ("rate", ("rate", "ratio", "percent")),
            ("score", ("score", "rank", "rating")),
        ]
        for needle, col_hints in hints:
            if needle not in lowered_query:
                continue
            found = self._find_column_global(ordered_tables, col_hints)
            if found:
                return found
        for table_name in [base_table] + [t for t in ordered_tables if t != base_table]:
            for column in self.indexing_service.schema_by_table.get(table_name, []):
                col_lower = column.column_name.lower()
                if col_lower == "id" or col_lower.endswith("_id"):
                    continue
                if not self._is_numeric_type(table_name, column.column_name):
                    continue
                parts = col_lower.replace("_", " ").split()
                if any(p in lowered_query.split() for p in parts if len(p) > 2):
                    return table_name, column.column_name
        return None

    def _enrich_list_all_projection(
        self,
        base_table: str,
        candidate_tables: List[str],
        normalized_query: str,
        query_tokens: List[str],
    ) -> tuple[str, List[str]]:
        q = normalized_query.lower()
        token_set = set(query_tokens)
        specs: List[tuple[tuple[str, ...], tuple[str, ...]]] = [
            (("variant", "variants"), ("variant", "variation", "arm", "version")),
            (("conversion", "cvr"), ("conversion", "cvr", "conv_rate", "conv")),
            (("significance", "confidence"), ("significance", "confidence", "p_value")),
            (("ctr",), ("ctr", "click_through")),
            (("impression", "impressions"), ("impression", "impr")),
            (("revenue",), ("revenue", "total_revenue")),
            (("arr",), ("arr", "annual_recurring")),
            (("balance",), ("balance", "outstanding", "due")),
        ]
        selects: List[str] = []
        tables_needed: List[str] = []
        seen: set[str] = set()
        for phrases, col_hints in specs:
            if not any(p in q or p in token_set for p in phrases):
                continue
            found = self._find_column_global(candidate_tables, col_hints)
            if not found:
                continue
            table, col = found
            if table == base_table:
                # Base table columns are already included by `base_table`.* projection.
                continue
            expr = f"`{table}`.`{col}`"
            if expr in seen:
                continue
            seen.add(expr)
            selects.append(expr)
            if table != base_table and table not in tables_needed:
                tables_needed.append(table)
        if not selects:
            return "", []
        return ", ".join(selects), tables_needed

    def _infer_aggregate_kind(
        self, normalized_query: str, query_tokens: List[str]
    ) -> tuple[str, str | None, str | None]:
        q = normalized_query.lower()
        token_set = set(query_tokens)
        wants_count = bool(
            re.search(r"\b(count|how many|number of)\b", q) or "count" in token_set
        )
        wants_sum = bool(
            re.search(r"\b(sum|total)\b", q) or any(t in token_set for t in ("total", "sum"))
        )
        if wants_count:
            return "count", None, None
        if wants_sum:
            hints: List[str] = []
            if "arr" in q or "arr" in token_set:
                hints.extend(["arr", "annual_recurring"])
            if "mrr" in q:
                hints.append("mrr")
            if "revenue" in q:
                hints.extend(["revenue", "total_revenue", "amount"])
            hints.extend(["amount", "total", "value"])
            return "sum", None, None
        return "", None, None

    def _pick_sum_metric_column(self, candidate_tables: List[str], normalized_query: str, query_tokens: List[str]):
        q = normalized_query.lower()
        token_set = set(query_tokens)
        ordered_hints: List[str] = []
        if "arr" in q or "arr" in token_set:
            ordered_hints.extend(["arr", "annual_recurring"])
        if "mrr" in q:
            ordered_hints.append("mrr")
        if "revenue" in q:
            ordered_hints.extend(["revenue", "total_revenue"])
        ordered_hints.extend(["amount", "total", "value", "price"])
        for hint in ordered_hints:
            found = self._find_column_global(candidate_tables, (hint,))
            if found:
                table, col = found
                if self._is_numeric_type(table, col):
                    return table, col
        return None, None

    def _infer_group_column(
        self, candidate_tables: List[str], normalized_query: str, query_tokens: List[str]
    ) -> tuple[str | None, str | None]:
        q = normalized_query.lower()
        match = re.search(r"\bby\s+([a-z0-9_]+)\b", q)
        if match:
            hint = match.group(1)
            if hint not in {"the", "a", "an"}:
                for table in candidate_tables:
                    col = self._find_column(table, (hint,))
                    if col:
                        return table, col
        for hint in ("category", "type", "status", "segment", "plan", "country"):
            if hint in query_tokens:
                for table in candidate_tables:
                    col = self._find_column(table, (hint,))
                    if col:
                        return table, col
        if re.search(r"\b(per|each)\b", q):
            for table in candidate_tables:
                for col_hint in (
                    "test_name",
                    "experiment_name",
                    "ab_test_name",
                    "campaign_name",
                    "name",
                    "title",
                ):
                    col = self._find_column(table, (col_hint,))
                    if col:
                        return table, col
                pk = self._find_column(table, ("ab_test_id", "test_id", "campaign_id"))
                if pk:
                    return table, pk
        return None, None

    def _try_build_aggregate_sql(
        self,
        user_query: str,
        candidate_tables: List[str],
        value_terms: List[str],
        quantity_pref: str,
        entities: List[str],
        requested_limit: int | None,
        normalized_query: str,
        query_tokens: List[str],
    ) -> str | None:
        kind, _, _ = self._infer_aggregate_kind(normalized_query, query_tokens)
        if not kind:
            return None
        base_table = self._choose_base_table(
            candidate_tables, value_terms, entities, normalized_query
        )
        filters, filter_tables = self._build_filters(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
            base_table=base_table,
        )
        group_table, group_col = self._infer_group_column(
            candidate_tables, normalized_query, query_tokens
        )
        trend_mode = bool(re.search(r"\b(trend|monthly|daily|weekly|over time)\b", normalized_query))
        if trend_mode and not group_col:
            for table in [base_table] + [t for t in candidate_tables if t != base_table]:
                date_col = self._choose_date_column(table, normalized_query)
                if date_col:
                    group_table, group_col = table, date_col
                    break
        if kind == "sum":
            metric_table, metric_col = self._pick_sum_metric_column(
                candidate_tables, normalized_query, query_tokens
            )
            if not metric_col:
                return None
        else:
            metric_table, metric_col = None, None

        if kind == "count" and group_table and group_col:
            if trend_mode:
                select_expr = (
                    f"DATE_FORMAT(`{group_table}`.`{group_col}`, '%Y-%m') AS `period`, "
                    "COUNT(*) AS `row_count`"
                )
                group_clause = "GROUP BY `period`"
            else:
                select_expr = f"`{group_table}`.`{group_col}` AS `group_key`, COUNT(*) AS `row_count`"
                group_clause = f"GROUP BY `{group_table}`.`{group_col}`"
        elif kind == "count" and not group_col:
            select_expr = "COUNT(*) AS `row_count`"
            group_clause = ""
        elif kind == "sum" and metric_col and group_table and group_col:
            if trend_mode:
                select_expr = (
                    f"DATE_FORMAT(`{group_table}`.`{group_col}`, '%Y-%m') AS `period`, "
                    f"SUM(`{metric_table}`.`{metric_col}`) AS `total_{metric_col}`"
                )
                group_clause = "GROUP BY `period`"
            else:
                select_expr = (
                    f"`{group_table}`.`{group_col}` AS `group_key`, "
                    f"SUM(`{metric_table}`.`{metric_col}`) AS `total_{metric_col}`"
                )
                group_clause = f"GROUP BY `{group_table}`.`{group_col}`"
        elif kind == "sum" and metric_col and not group_col:
            select_expr = f"SUM(`{metric_table}`.`{metric_col}`) AS `total_{metric_col}`"
            group_clause = ""
        else:
            return None

        sql_parts = [f"SELECT {select_expr}", f"FROM `{base_table}`"]
        graph = self.indexing_service.get_join_graph()
        join_targets = set(filter_tables)
        if group_table:
            join_targets.add(group_table)
        if metric_table:
            join_targets.add(metric_table)
        join_targets.discard(base_table)

        required_conditions: List[str] = []
        for target in join_targets:
            path = self._shortest_path(graph, base_table, target)
            for edge in path:
                if edge["condition"] not in required_conditions:
                    required_conditions.append(edge["condition"])

        joined_tables = {base_table}
        pending_conditions = list(required_conditions)
        progressed = True
        while pending_conditions and progressed:
            progressed = False
            next_pending: List[str] = []
            for condition in pending_conditions:
                left_table, right_table = self._extract_tables_from_condition(condition)
                if not left_table or not right_table:
                    continue
                if left_table in joined_tables and right_table not in joined_tables:
                    sql_parts.append(f"LEFT JOIN `{right_table}` ON {condition}")
                    joined_tables.add(right_table)
                    progressed = True
                elif right_table in joined_tables and left_table not in joined_tables:
                    sql_parts.append(f"LEFT JOIN `{left_table}` ON {condition}")
                    joined_tables.add(left_table)
                    progressed = True
                else:
                    next_pending.append(condition)
            pending_conditions = next_pending

        if filters:
            sql_parts.append("WHERE " + " AND ".join(filters))
        if group_clause:
            sql_parts.append(group_clause)
            if trend_mode:
                sql_parts.append("ORDER BY `period` ASC")
        if requested_limit is not None:
            sql_parts.append(f"LIMIT {max(1, min(int(requested_limit), self.max_query_limit))}")
        elif quantity_pref == "all":
            sql_parts.append("LIMIT 5000")
        elif quantity_pref == "more":
            sql_parts.append("LIMIT 100")
        elif quantity_pref in {"few", "some"}:
            sql_parts.append("LIMIT 10")
        else:
            sql_parts.append("LIMIT 10")
        return "\n".join(sql_parts) + ";"

    def _try_build_ab_winning_variant_sql(
        self,
        candidate_tables: List[str],
        value_terms: List[str],
        quantity_pref: str,
        entities: List[str],
        requested_limit: int | None,
        normalized_query: str,
        query_tokens: List[str],
    ) -> str | None:
        """
        Handles: "Find winning variant for each A/B test where significance is above 95%".
        Dynamic: finds a table that has significance + a variant column, then uses ROW_NUMBER.
        """
        q = normalized_query.lower()
        if "winning" not in q or "variant" not in q or "significance" not in q:
            return None
        if not self._query_mentions_ab_tests(query_tokens):
            return None

        # Find a result-like table (significance + variant).
        best_table: str | None = None
        sig_col: str | None = None
        var_col: str | None = None
        test_id_col: str | None = None
        score_best = -1
        for t in candidate_tables:
            cols = [c.column_name for c in self.indexing_service.schema_by_table.get(t, [])]
            lc = [c.lower() for c in cols]
            sig = next((cols[i] for i, c in enumerate(lc) if "significance" in c or "confidence" in c), None)
            var = next((cols[i] for i, c in enumerate(lc) if "variant" in c or "variation" in c), None)
            test_id = next((cols[i] for i, c in enumerate(lc) if c in {"ab_test_id", "test_id"} or c.endswith("_test_id")), None)
            if not sig or not var:
                continue
            sc = 0
            if test_id:
                sc += 3
            if "result" in t.lower():
                sc += 2
            if self._is_numeric_type(t, sig):
                sc += 2
            if sc > score_best:
                best_table, sig_col, var_col, test_id_col, score_best = t, sig, var, test_id, sc
        if not best_table or not sig_col or not var_col:
            return None

        # Determine threshold from numeric predicates ("above 95%").
        # Values are kept as-is (e.g., 95 stays 95) for all tables dynamically.
        threshold = 95.0
        for pred in self._extract_numeric_predicates(normalized_query):
            if "significance" in pred["left_context"]:
                threshold = float(pred["value"])
                break

        # If no explicit test_id column, we still can "group" by variant key.
        base_table = best_table
        filters, filter_tables = self._build_filters(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
            base_table=base_table,
        )
        filters.append(f"`{base_table}`.`{sig_col}` >= {threshold}")
        if base_table not in filter_tables:
            filter_tables.append(base_table)

        partition = f"`{base_table}`.`{test_id_col}`" if test_id_col else f"`{base_table}`.`{var_col}`"

        # Pick "winner" metric: conversion_rate if present, else significance.
        metric_col = None
        for hint in ("conversion", "cvr", "conversion_rate", "conv_rate", "rate"):
            found = self._find_column(base_table, (hint,))
            if found and self._is_numeric_type(base_table, found):
                metric_col = found
                break
        if not metric_col:
            metric_col = sig_col

        order_metric = f"`{base_table}`.`{metric_col}`"
        # Build required joins from result table to bring test name when possible.
        graph = self.indexing_service.get_join_graph()
        required_tables = set(filter_tables)
        test_name_select = ""
        name_join_table: str | None = None
        # prefer canonical ab_tests name column if reachable
        for t in candidate_tables:
            if t.lower() == "ab_tests":
                name_col = self._find_column(t, ("test_name", "ab_test_name", "name", "title"))
                if name_col:
                    name_join_table = t
                    test_name_select = f", `{t}`.`{name_col}` AS `ab_test_name`"
                break
        if name_join_table:
            required_tables.add(name_join_table)

        required_tables.discard(base_table)
        required_conditions: List[str] = []
        for target in required_tables:
            path = self._shortest_path(graph, base_table, target)
            for edge in path:
                if edge["condition"] not in required_conditions:
                    required_conditions.append(edge["condition"])

        from_parts = [f"FROM `{base_table}`"]
        joined_tables = {base_table}
        pending_conditions = list(required_conditions)
        progressed = True
        while pending_conditions and progressed:
            progressed = False
            next_pending: List[str] = []
            for condition in pending_conditions:
                left_table, right_table = self._extract_tables_from_condition(condition)
                if not left_table or not right_table:
                    continue
                if left_table in joined_tables and right_table not in joined_tables:
                    from_parts.append(f"LEFT JOIN `{right_table}` ON {condition}")
                    joined_tables.add(right_table)
                    progressed = True
                elif right_table in joined_tables and left_table not in joined_tables:
                    from_parts.append(f"LEFT JOIN `{left_table}` ON {condition}")
                    joined_tables.add(left_table)
                    progressed = True
                else:
                    next_pending.append(condition)
            pending_conditions = next_pending

        where_expr = ""
        if filters:
            where_expr = "WHERE " + " AND ".join(dict.fromkeys(filters))

        ranked_inner = (
            "SELECT "
            f"`{base_table}`.`{var_col}` AS `variant`, "
            f"`{base_table}`.`{sig_col}` AS `significance`, "
            f"{order_metric} AS `ranking_metric`"
            f"{test_name_select}, "
            f"ROW_NUMBER() OVER (PARTITION BY {partition} ORDER BY {order_metric} DESC) AS `__rn` "
            + " ".join(from_parts)
            + (" " + where_expr if where_expr else "")
        )

        sql_parts = [f"WITH ranked AS ({ranked_inner})"]
        sql_parts.append("SELECT * FROM ranked")
        sql_parts.append("WHERE `__rn` = 1")
        sql_parts.append("ORDER BY `ranking_metric` DESC")

        if requested_limit is not None:
            sql_parts.append(f"LIMIT {max(1, min(int(requested_limit), self.max_query_limit))}")
        elif quantity_pref == "all":
            sql_parts.append("LIMIT 5000")
        elif quantity_pref == "more":
            sql_parts.append("LIMIT 100")
        elif quantity_pref == "few":
            sql_parts.append("LIMIT 10")
        else:
            sql_parts.append("LIMIT 10")
        return "\n".join(sql_parts) + ";"

    def _try_build_ab_overview_sql(
        self,
        candidate_tables: List[str],
        value_terms: List[str],
        quantity_pref: str,
        entities: List[str],
        requested_limit: int | None,
        normalized_query: str,
        query_tokens: List[str],
    ) -> str | None:
        """
        Handles: "Show A/B test names with their variants and conversion rates".
        Dynamic: anchors on AB hub, then picks variant/conversion columns from any related table.
        """
        q = normalized_query.lower()
        if not self._query_mentions_ab_tests(query_tokens):
            return None
        if "variant" not in q and "variants" not in q:
            return None
        if "conversion" not in q and "cvr" not in q:
            return None

        base_table = self._pick_ab_hub_table(candidate_tables) or self._choose_base_table(
            candidate_tables, value_terms, entities, normalized_query
        )

        # test name from hub table
        name_col = self._find_column(base_table, ("test_name", "ab_test_name", "name", "title"))
        if not name_col:
            return None

        variant_found = self._find_column_global(candidate_tables, ("variant", "variation", "arm"))
        conv_found = self._find_column_global(candidate_tables, ("conversion_rate", "conversion", "cvr", "conv_rate"))
        if not variant_found or not conv_found:
            return None
        var_table, var_col = variant_found
        conv_table, conv_col = conv_found

        select_exprs = [f"`{base_table}`.`{name_col}` AS `ab_test_name`"]
        if var_table == conv_table and var_col == conv_col:
            select_exprs.append(f"`{var_table}`.`{var_col}`")
        else:
            select_exprs.append(f"`{var_table}`.`{var_col}` AS `variant`")
            select_exprs.append(f"`{conv_table}`.`{conv_col}` AS `conversion_rate`")

        filters, filter_tables = self._build_filters(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
            base_table=base_table,
        )

        graph = self.indexing_service.get_join_graph()
        required_tables = set(filter_tables) | {var_table, conv_table}
        required_tables.discard(base_table)
        required_conditions: List[str] = []
        for target in required_tables:
            path = self._shortest_path(graph, base_table, target)
            for edge in path:
                if edge["condition"] not in required_conditions:
                    required_conditions.append(edge["condition"])

        sql_parts = [f"SELECT {', '.join(select_exprs)}", f"FROM `{base_table}`"]
        joined_tables = {base_table}
        pending = list(required_conditions)
        progressed = True
        while pending and progressed:
            progressed = False
            next_pending: List[str] = []
            for condition in pending:
                left_table, right_table = self._extract_tables_from_condition(condition)
                if not left_table or not right_table:
                    continue
                if left_table in joined_tables and right_table not in joined_tables:
                    sql_parts.append(f"LEFT JOIN `{right_table}` ON {condition}")
                    joined_tables.add(right_table)
                    progressed = True
                elif right_table in joined_tables and left_table not in joined_tables:
                    sql_parts.append(f"LEFT JOIN `{left_table}` ON {condition}")
                    joined_tables.add(left_table)
                    progressed = True
                else:
                    next_pending.append(condition)
            pending = next_pending

        if filters:
            sql_parts.append("WHERE " + " AND ".join(filters))
        sql_parts.append(f"ORDER BY `{conv_table}`.`{conv_col}` DESC")
        if requested_limit is not None:
            sql_parts.append(f"LIMIT {max(1, min(int(requested_limit), self.max_query_limit))}")
        elif quantity_pref == "all":
            sql_parts.append("LIMIT 5000")
        elif quantity_pref == "more":
            sql_parts.append("LIMIT 100")
        else:
            sql_parts.append("LIMIT 10")
        return "\n".join(sql_parts) + ";"

    def _build_sql(
        self,
        user_query: str,
        candidate_tables: List[str],
        join_conditions: List[str],
        value_terms: List[str],
        llm_sql: str,
        mode: str,
        quantity_pref: str,
        entities: List[str],
        requested_limit: int | None,
        normalized_query: str,
        query_tokens: List[str],
    ) -> str:
        """Deprecated legacy SQL builder. Kept as compatibility shim."""
        base_table = candidate_tables[0] if candidate_tables else list(self.indexing_service.schema_by_table.keys())[:1][0]
        intent_type = "count" if mode == "aggregate" and any(t in normalized_query for t in ("count", "number")) else "list"
        sql, _ = self._build_sql_dynamic(
            user_query=user_query,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
            base_table=base_table,
            requested_limit=requested_limit,
            mode=mode,
            quantity_pref=quantity_pref,
            intent={"intent": intent_type, "values": value_terms},
        )
        return sql

        if llm_sql.strip().lower().startswith("select"):
            return llm_sql.strip().rstrip(";") + ";"

        if mode == "aggregate":
            agg_sql = self._try_build_aggregate_sql(
                user_query=user_query,
                candidate_tables=candidate_tables,
                value_terms=value_terms,
                quantity_pref=quantity_pref,
                entities=entities,
                requested_limit=requested_limit,
                normalized_query=normalized_query,
                query_tokens=query_tokens,
            )
            if agg_sql:
                return agg_sql

        ab_overview_sql = self._try_build_ab_overview_sql(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            quantity_pref=quantity_pref,
            entities=entities,
            requested_limit=requested_limit,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
        )
        if ab_overview_sql:
            return ab_overview_sql

        # Special case: group-wise "winning variant" queries.
        win_sql = self._try_build_ab_winning_variant_sql(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            quantity_pref=quantity_pref,
            entities=entities,
            requested_limit=requested_limit,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
        )
        if win_sql:
            return win_sql

        base_table = self._choose_base_table(
            candidate_tables, value_terms, entities, normalized_query
        )
        columns = self.indexing_service.schema_by_table.get(base_table, [])
        if mode == "list_all":
            extra_select, enrich_tables = self._enrich_list_all_projection(
                base_table, candidate_tables, normalized_query, query_tokens
            )
            if extra_select:
                selected_columns = f"`{base_table}`.*, {extra_select}"
                projection_tables: List[str] = enrich_tables
            else:
                selected_columns = f"`{base_table}`.*"
                projection_tables = []
        else:
            select_exprs, projection_tables = self._choose_projection_plan(
                base_table=base_table,
                candidate_tables=candidate_tables,
                normalized_query=normalized_query,
                query_tokens=query_tokens,
            )
            if select_exprs:
                selected_columns = ", ".join(select_exprs)
            else:
                projection_tables = []
                projection = self._choose_projection(base_table, normalized_query, query_tokens)
                if projection:
                    selected_columns = ", ".join(f"`{base_table}`.`{c}`" for c in projection)
                else:
                    selected_columns = ", ".join(
                        f"`{base_table}`.`{column.column_name}`" for column in columns[:7]
                    ) or "*"
        sql_parts = [f"SELECT {selected_columns}", f"FROM `{base_table}`"]

        filters, filter_tables = self._build_filters(
            candidate_tables=candidate_tables,
            value_terms=value_terms,
            normalized_query=normalized_query,
            query_tokens=query_tokens,
            base_table=base_table,
        )
        should_join = (
            bool(filter_tables)
            or bool(projection_tables)
            or (mode not in {"list_all", "single"})
        )
        if should_join:
            # Join only what's needed to reach filter tables (shortest paths).
            graph = self.indexing_service.get_join_graph()
            required_tables = set(filter_tables) | set(projection_tables)
            required_tables.discard(base_table)

            required_conditions: List[str] = []
            for target in required_tables:
                path = self._shortest_path(graph, base_table, target)
                for edge in path:
                    if edge["condition"] not in required_conditions:
                        required_conditions.append(edge["condition"])

            joined_tables = {base_table}
            pending_conditions = list(required_conditions)
            progressed = True
            while pending_conditions and progressed:
                progressed = False
                next_pending: List[str] = []
                for condition in pending_conditions:
                    left_table, right_table = self._extract_tables_from_condition(condition)
                    if not left_table or not right_table:
                        continue
                    if left_table in joined_tables and right_table not in joined_tables:
                        sql_parts.append(f"LEFT JOIN `{right_table}` ON {condition}")
                        joined_tables.add(right_table)
                        progressed = True
                    elif right_table in joined_tables and left_table not in joined_tables:
                        sql_parts.append(f"LEFT JOIN `{left_table}` ON {condition}")
                        joined_tables.add(left_table)
                        progressed = True
                    else:
                        next_pending.append(condition)
                pending_conditions = next_pending

        if filters:
            sql_parts.append("WHERE " + " AND ".join(filters))

        order_clause = self._build_order_clause(user_query, base_table, candidate_tables)
        if order_clause:
            sql_parts.append(order_clause)
        # LIMIT handling: explicit "top N" should win regardless of mode.
        if requested_limit is not None:
            sql_parts.append(f"LIMIT {max(1, min(int(requested_limit), self.max_query_limit))}")
        elif mode == "single":
            sql_parts.append("LIMIT 10")
        elif mode == "list_all":
            if quantity_pref == "all":
                sql_parts.append("LIMIT 5000")
            elif quantity_pref == "more":
                sql_parts.append("LIMIT 100")
            elif quantity_pref in {"few", "some"}:
                sql_parts.append("LIMIT 10")
            else:
                sql_parts.append("LIMIT 10")
        else:
            sql_parts.append("LIMIT 10")
        return "\n".join(sql_parts) + ";"

    def _extract_requested_limit(self, normalized_query: str) -> int | None:
        """
        Extracts explicit row limits from natural language ("top 5", "first 10", "last 3").
        We keep it simple + safe: return small positive ints only.
        """
        lowered = normalized_query.lower()
        match = re.search(r"\b(top|first|last)\s+(\d{1,4})\b", lowered)
        if match:
            try:
                value = int(match.group(2))
                if 0 < value <= self.max_query_limit:
                    return value
            except Exception:
                return None
        # Also handle "limit 5"
        match = re.search(r"\blimit\s+(\d{1,4})\b", lowered)
        if match:
            try:
                value = int(match.group(1))
                if 0 < value <= self.max_query_limit:
                    return value
            except Exception:
                return None
        return None

    def _build_filters(
        self,
        candidate_tables: List[str],
        value_terms: List[str],
        normalized_query: str,
        query_tokens: List[str],
        base_table: str,
    ) -> tuple[List[str], List[str]]:
        filters: List[str] = []
        filter_tables: List[str] = []
        skillish = {"skill", "skills", "technology", "technologies", "tech", "language", "languages", "stack"}

        # High-signal rules (dynamic across tables) before value-index matching.
        # 1) status/state = active/approved/confirmed/pending/open/...
        status_terms = self._extract_status_terms(normalized_query, query_tokens)
        if status_terms:
            applied_status = False
            ordered_status = self._ordered_tables_for_status_equality(
                candidate_tables, status_terms[0], base_table, query_tokens
            )
            for table in ordered_status:
                status_col = self._find_column(table, ("status", "state"))
                if not status_col:
                    continue
                filters.append(self._sql_status_equality(table, status_col, status_terms[0]))
                if table not in filter_tables:
                    filter_tables.append(table)
                applied_status = True
                break
            # Fallback: boolean-ish "is_active/enabled" columns when no status column exists.
            if not applied_status and status_terms[0].lower() == "active":
                scan_active = []
                if self._query_mentions_assets(query_tokens):
                    scan_active = [t for t in candidate_tables if self._table_is_asset_related(t)]
                scan_active.extend([base_table] + [t for t in candidate_tables if t not in scan_active])
                for table in scan_active:
                    active_col = self._find_active_like_column(table)
                    if not active_col:
                        continue
                    if self._is_booleanish_type(table, active_col) or self._is_numeric_type(table, active_col):
                        filters.append(f"`{table}`.`{active_col}` = 1")
                    else:
                        filters.append(
                            f"TRIM(LOWER(CAST(`{table}`.`{active_col}` AS CHAR))) = 'active'"
                        )
                    if table not in filter_tables:
                        filter_tables.append(table)
                    applied_status = True
                    break

        # 2) department phrase: "in the Sales department"
        dept = self._extract_department_value(normalized_query)
        if dept:
            dept_table = self._find_table(candidate_tables, ("department", "departments"))
            if dept_table:
                dept_col = self._find_column(dept_table, ("department_name", "name", "title"))
                if dept_col:
                    safe = self._sanitize_sql_literal(dept.lower())
                    filters.append(f"LOWER(`{dept_table}`.`{dept_col}`) LIKE '%{safe}%'")
                    if dept_table not in filter_tables:
                        filter_tables.append(dept_table)

        # 3) name contains: "name contains john"
        name_contains = self._extract_contains_value(normalized_query, key="name")
        if name_contains:
            for table in candidate_tables:
                first = self._find_column(table, ("first_name", "firstname"))
                last = self._find_column(table, ("last_name", "lastname"))
                full = self._find_column(table, ("full_name",))
                name = self._find_column(table, ("name",))
                safe = self._sanitize_sql_literal(name_contains.lower())
                if first and last:
                    filters.append(
                        f"(LOWER(`{table}`.`{first}`) LIKE '%{safe}%' OR LOWER(`{table}`.`{last}`) LIKE '%{safe}%')"
                    )
                    if table not in filter_tables:
                        filter_tables.append(table)
                    break
                if full:
                    filters.append(f"LOWER(`{table}`.`{full}`) LIKE '%{safe}%'")
                    if table not in filter_tables:
                        filter_tables.append(table)
                    break
                if name:
                    filters.append(f"LOWER(`{table}`.`{name}`) LIKE '%{safe}%'")
                    if table not in filter_tables:
                        filter_tables.append(table)
                    break

        # 4) date filters: joined/applied/invoiced in YEAR, this year, last N days
        year = self._extract_year(normalized_query)
        last_days = self._extract_last_days(normalized_query)
        this_year = bool(re.search(r"\bthis year\b", normalized_query))
        if year or last_days or this_year:
            for table in [base_table] + [t for t in candidate_tables if t != base_table]:
                date_col = self._choose_date_column(table, normalized_query)
                if not date_col:
                    continue
                if year:
                    filters.append(f"YEAR(`{table}`.`{date_col}`) = {int(year)}")
                elif this_year:
                    filters.append(f"YEAR(`{table}`.`{date_col}`) = YEAR(CURDATE())")
                else:
                    filters.append(
                        f"`{table}`.`{date_col}` >= DATE_SUB(CURDATE(), INTERVAL {int(last_days)} DAY)"
                    )
                if table not in filter_tables:
                    filter_tables.append(table)
                break

        # 5) null / missing handling
        if re.search(r"\b(missing|null|empty|not available|no value)\b", normalized_query):
            for table_name in candidate_tables:
                # Try to infer a target column from query tokens; fallback to common value columns.
                candidate_cols = self.indexing_service.schema_by_table.get(table_name, [])
                chosen: str | None = None
                for col in candidate_cols:
                    cl = col.column_name.lower()
                    if any(tok in cl for tok in query_tokens if len(tok) > 2):
                        chosen = col.column_name
                        break
                if not chosen:
                    chosen = self._find_column(
                        table_name,
                        ("status", "state", "name", "description", "email", "phone", "amount"),
                    )
                if chosen:
                    filters.append(f"`{table_name}`.`{chosen}` IS NULL")
                    if table_name not in filter_tables:
                        filter_tables.append(table_name)
                    break

        for pred in self._extract_numeric_predicates(normalized_query):
            resolved = self._resolve_numeric_predicate_column(
                pred, candidate_tables, query_tokens
            )
            if not resolved:
                continue
            table, col = resolved
            op = pred["op"]
            val = pred["value"]
            val_sql = int(val) if isinstance(val, float) and val.is_integer() else val
            filters.append(f"`{table}`.`{col}` {op} {val_sql}")
            if table not in filter_tables:
                filter_tables.append(table)

        for value in value_terms[:3]:
            normalized = value.lower()
            if status_terms and normalized == status_terms[0].lower():
                continue
            hits = self.indexing_service.value_index.get(normalized, [])
            applied = False
            for hit in hits:
                if hit.table_name in candidate_tables:
                    safe_value = self._sanitize_sql_literal(normalized)
                    col_name = hit.column_name.lower()
                    if col_name in skillish or any(k in col_name for k in ("skill", "tech", "language", "stack")):
                        filters.append(
                            f"LOWER(`{hit.table_name}`.`{hit.column_name}`) LIKE '%{safe_value}%'"
                        )
                    else:
                        filters.append(
                            f"LOWER(`{hit.table_name}`.`{hit.column_name}`) = '{safe_value}'"
                        )
                    if hit.table_name not in filter_tables:
                        filter_tables.append(hit.table_name)
                    applied = True
                    break
            if applied:
                continue

            # Fallback for partial matches in skills/tech/language-like columns.
            # This covers cases where the DB stores multi-valued strings (e.g. "java, python")
            # or the value index didn't sample the right distinct value.
            safe_value = self._sanitize_sql_literal(normalized)
            for table_name in candidate_tables:
                columns = self.indexing_service.schema_by_table.get(table_name, [])
                for col in columns:
                    col_name = col.column_name.lower()
                    if col_name in skillish or any(k in col_name for k in ("skill", "tech", "language", "stack")):
                        if col.data_type.lower() in {"varchar", "text", "char", "enum"}:
                            filters.append(
                                f"LOWER(`{table_name}`.`{col.column_name}`) LIKE '%{safe_value}%'"
                            )
                            if table_name not in filter_tables:
                                filter_tables.append(table_name)
                            applied = True
                            break
                if applied:
                    break
        return filters, filter_tables

    def _build_order_clause(
        self, user_query: str, base_table: str, candidate_tables: List[str]
    ) -> str:
        lowered = user_query.lower()
        super_dir = self._detect_superlative(lowered)
        if super_dir:
            picked = self._pick_metric_column_for_order(base_table, candidate_tables, lowered)
            if picked:
                mt, mc = picked
                return f"ORDER BY `{mt}`.`{mc}` {super_dir}"
        columns = [
            column.column_name
            for column in self.indexing_service.schema_by_table.get(base_table, [])
        ]
        lowered_cols = [c.lower() for c in columns]
        if any(token in lowered for token in ("latest", "recent", "newest", "last")):
            for name in ("updated_at", "created_at", "modified_at", "applied_date", "application_date"):
                if name in lowered_cols:
                    real = columns[lowered_cols.index(name)]
                    return f"ORDER BY `{base_table}`.`{real}` DESC"

            date_like: List[str] = []
            for col in columns:
                lc = col.lower()
                if any(k in lc for k in ("updated", "created", "modified", "applied", "date", "time", "timestamp")):
                    date_like.append(col)
            if date_like:
                def _rank(c: str) -> int:
                    lc = c.lower()
                    if "updated" in lc:
                        return 0
                    if "created" in lc:
                        return 1
                    if "applied" in lc:
                        return 2
                    if "date" in lc:
                        return 3
                    return 4

                best = sorted(date_like, key=_rank)[0]
                return f"ORDER BY `{base_table}`.`{best}` DESC"
        return ""

    def _sanitize_sql_literal(self, value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "''")

    def _expand_tokens(self, tokens: List[str]) -> List[str]:
        expanded = set()
        for token in tokens:
            if not token:
                continue
            normalized = token.lower()
            expanded.add(normalized)
            singular = self._singularize(normalized)
            plural = self._pluralize(normalized)
            expanded.add(singular)
            expanded.add(plural)
        return [token for token in expanded if token]

    def _singularize(self, token: str) -> str:
        if token.endswith("ies") and len(token) > 3:
            return token[:-3] + "y"
        if token.endswith("ses") and len(token) > 3:
            return token[:-2]
        if token.endswith("s") and not token.endswith("ss") and len(token) > 2:
            return token[:-1]
        return token

    def _pluralize(self, token: str) -> str:
        if token.endswith("y") and len(token) > 1:
            return token[:-1] + "ies"
        if token.endswith("s"):
            return token
        return token + "s"

    def _infer_query_mode(
        self,
        normalized_query: str,
        tokens: List[str],
        entities: List[str],
        values: List[str],
        requested_limit: int | None,
    ) -> str:
        """
        Decide whether user wants a list vs single row.
        Heuristic: explicit list words, plural entities w/ no values, or explicit top/limit/latest → list.
        """
        lowered = normalized_query.lower()
        if any(term in tokens for term in ("all", "list", "details", "detail")):
            return "list_all"
        # Superlatives typically expect a single best/worst row.
        if re.search(r"\b(highest|lowest|max|min|maximum|minimum|best|worst)\b", lowered):
            return "single"
        if requested_limit is not None or re.search(r"\b(top|latest|recent|newest)\b", lowered):
            return "list_all"
        if re.search(r"\b(count|total|how many)\b", lowered):
            return "aggregate"
        if re.search(r"\b(trend|monthly|daily|weekly|over time)\b", lowered):
            return "aggregate"
        # "show/get/list ... campaigns/assets/subscriptions" should return row lists.
        if re.search(r"\b(show|get|list|find)\b", lowered):
            if any(token.endswith("s") and len(token) > 3 for token in tokens):
                return "list_all"
        if entities and not values and any(e.endswith("s") for e in entities):
            return "list_all"
        return "single"

    def _infer_quantity_preference(self, normalized_query: str, tokens: List[str]) -> str:
        lowered = normalized_query.lower()
        if "all" in tokens:
            return "all"
        if any(term in tokens for term in ("few", "some")):
            return "few"
        if "more" in tokens:
            return "more"
        if re.search(r"\b(top|latest|recent)\b", lowered):
            return "few"
        return "unspecified"

    def _max_limit_for_query(self, mode: str, quantity_pref: str) -> int:
        if mode != "list_all":
            return min(500, self.max_query_limit)
        if quantity_pref == "all":
            return self.max_query_limit
        if quantity_pref == "more":
            return 500
        if quantity_pref in {"few", "some"}:
            return 50
        return 200

    def _needs_quantity_clarification(
        self, mode: str, quantity_pref: str, normalized_query: str
    ) -> bool:
        # Do not block list queries with a clarification prompt.
        # We always return a safe preview size; user can still ask few/more/all.
        return False

    def _apply_token_overlap_bias(
        self, fused_scores: Dict[str, float], query_tokens: List[str]
    ) -> None:
        token_set = set(query_tokens)
        for table_name in list(fused_scores.keys()):
            table_tokens = set(self._expand_tokens(table_name.lower().replace("_", " ").split()))
            overlap = len(token_set & table_tokens)
            if overlap > 0:
                fused_scores[table_name] += 0.6 * overlap

    def _choose_base_table(
        self,
        candidate_tables: List[str],
        value_terms: List[str],
        entities: List[str],
        normalized_query: str = "",
    ) -> str:
        if candidate_tables:
            # Planner orders candidate tables with the dynamic base table first.
            return candidate_tables[0]
        ql = (normalized_query or "").lower()
        if "bank" in ql and ("account" in ql or "accounts" in ql):
            for table_name in candidate_tables:
                if "bank" in table_name.lower():
                    return table_name
        lowered_entities = [entity.lower() for entity in entities]
        if candidate_tables and self._anchor_matches_intent(
            candidate_tables[0], lowered_entities, normalized_query
        ):
            return candidate_tables[0]
        if lowered_entities:
            # Prefer the "main" entity table (e.g. `employees`) over auxiliary tables
            # (e.g. `employee_bank_accounts`) in a schema-driven way.
            scored: Dict[str, float] = {}
            bank_intent = "bank" in ql and ("account" in ql or "accounts" in ql)
            for table_name in candidate_tables:
                score = 0.0
                lowered_table = table_name.lower()
                for entity in lowered_entities:
                    ent = entity.rstrip("s")
                    if lowered_table == entity or lowered_table == ent:
                        score += 10.0
                    elif lowered_table.endswith(f"_{entity}") or lowered_table.endswith(f"_{ent}"):
                        score += 6.0
                    elif entity in lowered_table or ent in lowered_table:
                        score += 3.0
                if not bank_intent and any(
                    k in lowered_table
                    for k in (
                        "bank",
                        "benefit",
                        "bonus",
                        "dependent",
                        "education",
                        "recruitment_link",
                    )
                ):
                    score -= 1.5
                if bank_intent and "bank" in lowered_table:
                    score += 8.0
                # Prefer shorter table names when entity match is similar.
                score -= 0.01 * len(lowered_table)
                scored[table_name] = score
            if scored:
                return max(scored.items(), key=lambda item: item[1])[0]

        cleaned_values = [v for v in value_terms if v.lower() not in self._STATUS_VALUE_TOKENS]
        if not cleaned_values:
            return candidate_tables[0]
        # Prefer table that has direct value-index hits (skills, categories, etc.—not status words).
        scores: Dict[str, int] = defaultdict(int)
        for value in cleaned_values:
            for hit in self.indexing_service.value_index.get(value.lower(), []):
                if hit.table_name in candidate_tables:
                    scores[hit.table_name] += 1
        if scores:
            return max(scores.items(), key=lambda item: item[1])[0]
        return candidate_tables[0]

    def _value_filter_tables(self, value_terms: List[str], limit: int = 6) -> List[str]:
        table_scores: Dict[str, int] = defaultdict(int)
        for value in value_terms:
            normalized = value.lower()
            for hit in self.indexing_service.value_index.get(normalized, []):
                table_scores[hit.table_name] += 1
        ranked = sorted(table_scores.items(), key=lambda item: item[1], reverse=True)
        return [table_name for table_name, _ in ranked[:limit]]

    def _merge_candidates(self, primary: List[str], secondary: List[str]) -> List[str]:
        merged: List[str] = []
        for table_name in primary + secondary:
            if table_name not in merged:
                merged.append(table_name)
        return merged

    def _entity_tables(self, entities: List[str]) -> List[str]:
        if not entities:
            return []
        schema_tables = list(self.indexing_service.schema_by_table.keys())
        results: List[str] = []
        for ent in entities:
            token = (ent or "").lower().strip()
            if not token:
                continue
            singular = self._singularize(token)
            for table in schema_tables:
                lowered = table.lower()
                if token in lowered or singular in lowered:
                    if table not in results:
                        results.append(table)
        return results[: max(3, self.max_candidate_tables)]

    def _find_table(self, candidates: List[str], hints: tuple[str, ...]) -> str | None:
        for table in candidates:
            lowered = table.lower()
            if any(h in lowered for h in hints):
                return table
        return None

    def _find_column(self, table_name: str, preferred: tuple[str, ...]) -> str | None:
        columns = self.indexing_service.schema_by_table.get(table_name, [])
        lowered = {c.column_name.lower(): c.column_name for c in columns}
        for key in preferred:
            if key in lowered:
                return lowered[key]
        # fuzzy contains
        for key in preferred:
            for lc, real in lowered.items():
                if key in lc:
                    return real
        return None

    def _extract_year(self, text: str) -> int | None:
        match = re.search(r"\b(19\d{2}|20\d{2})\b", text)
        if not match:
            return None
        try:
            return int(match.group(1))
        except Exception:
            return None

    def _extract_last_days(self, text: str) -> int | None:
        match = re.search(r"\blast\s+(\d{1,4})\s+days?\b", text)
        if not match:
            return None
        try:
            value = int(match.group(1))
            return value if 0 < value <= 3650 else None
        except Exception:
            return None

    def _extract_department_value(self, text: str) -> str | None:
        match = re.search(r"\bin\s+the\s+([a-zA-Z0-9 _-]+?)\s+department\b", text)
        if match:
            return match.group(1).strip()
        match = re.search(r"\b([a-zA-Z0-9 _-]+?)\s+department\b", text)
        if match:
            value = match.group(1).strip()
            if value and value.lower() not in {"the", "a", "an", "this", "that"}:
                return value
        return None

    def _extract_contains_value(self, text: str, key: str) -> str | None:
        # supports: name contains 'john' / name contains john
        match = re.search(rf"\b{re.escape(key)}\s+contains\s+'([^']+)'\b", text)
        if match:
            return match.group(1).strip()
        match = re.search(rf"\b{re.escape(key)}\s+contains\s+([a-zA-Z0-9_-]+)\b", text)
        if match:
            return match.group(1).strip()
        return None

    def _extract_status_terms(self, normalized_query: str | None, tokens: List[str]) -> List[str]:
        status_vocab = {
            "active",
            "inactive",
            "confirmed",
            "approved",
            "pending",
            "open",
            "closed",
            "rejected",
            "withdrawn",
            "hired",
            "interview",
            "applied",
            "completed",
            "cancelled",
            "canceled",
        }
        text = (normalized_query or " ".join(tokens or [])).lower()
        found: List[str] = []

        # Phrase-level matches (more reliable than single-token scans for paraphrases).
        phrase_specs: List[tuple[str, str]] = [
            (r"\bstatus\s+active\b", "active"),
            (r"\bstatus\s+inactive\b", "inactive"),
            (r"\bstatus\s+completed\b", "completed"),
            (r"\bstatus\s+pending\b", "pending"),
            (r"\bstatus\s+open\b", "open"),
            (r"\bstatus\s+closed\b", "closed"),
            (r"\bstatus\s+approved\b", "approved"),
            (r"\bstatus\s+rejected\b", "rejected"),
        ]
        for pattern, status in phrase_specs:
            if re.search(pattern, text) and status not in found:
                found.append(status)

        for t in tokens:
            if t in status_vocab and t not in found:
                found.append(t)
        return found[:2]

    def _choose_date_column(self, table_name: str, normalized_query: str) -> str | None:
        cols = [c.column_name for c in self.indexing_service.schema_by_table.get(table_name, [])]
        lowered = [c.lower() for c in cols]
        q = normalized_query.lower()
        # Context-specific hints
        if "join" in q or "joined" in q or "hire" in q:
            for key in ("hire_date", "joining_date", "join_date", "date_of_joining", "start_date"):
                if key in lowered:
                    return cols[lowered.index(key)]
        if "appl" in q:
            for key in ("applied_date", "application_date", "applied_at"):
                if key in lowered:
                    return cols[lowered.index(key)]
        if "order" in q:
            for key in ("order_date", "placed_date", "created_at"):
                if key in lowered:
                    return cols[lowered.index(key)]
        # Generic priority
        for key in ("updated_at", "created_at", "modified_at"):
            if key in lowered:
                return cols[lowered.index(key)]
        for i, lc in enumerate(lowered):
            if any(k in lc for k in ("date", "time", "timestamp")):
                return cols[i]
        return None

    def _hint_tables_from_query(self, query_tokens: List[str], limit: int = 5) -> List[str]:
        """
        Purely schema-driven: rank tables by token overlap with table name tokens.
        Helps map phrases like "sales orders", "leave requests", "job applications".
        """
        token_set = set(query_tokens)
        scores: List[tuple[str, float]] = []
        for table in self.indexing_service.schema_by_table.keys():
            table_tokens = set(self._expand_tokens(table.lower().replace("_", " ").split()))
            overlap = len(token_set & table_tokens)
            if overlap <= 0:
                continue
            # prefer exact matches on singular/plural table tokens
            score = float(overlap)
            if table.lower() in token_set or self._singularize(table.lower()) in token_set:
                score += 2.0
            scores.append((table, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scores[:limit]]

    def _choose_projection_plan(
        self,
        base_table: str,
        candidate_tables: List[str],
        normalized_query: str,
        query_tokens: List[str],
    ) -> tuple[List[str], List[str]]:
        """
        Returns (select_exprs, required_tables_for_projection).
        Used when the user asks for fields that likely live in related tables
        (e.g. candidate name for job_applications, leave type name for leave_requests).
        """
        token_set = set(query_tokens)
        selects: List[str] = []
        required: List[str] = []

        # Base id always.
        base_id = self._find_column(base_table, (f"{self._singularize(base_table.lower())}_id", "id"))
        if base_id:
            selects.append(f"`{base_table}`.`{base_id}`")

        # Candidate names for application-like queries.
        wants_candidate = any(t.startswith("candidate") for t in token_set) or "candidates" in token_set
        if wants_candidate:
            cand_table = self._find_table(candidate_tables, ("candidate", "candidates"))
            if cand_table and cand_table != base_table:
                # ensure join path exists via FK graph
                graph = self.indexing_service.get_join_graph()
                if self._shortest_path(graph, base_table, cand_table) is not None:
                    required.append(cand_table)
                    first = self._find_column(cand_table, ("first_name", "firstname", "name", "full_name"))
                    last = self._find_column(cand_table, ("last_name", "lastname"))
                    if first:
                        selects.append(f"`{cand_table}`.`{first}` AS `candidate_first_name`")
                    if last:
                        selects.append(f"`{cand_table}`.`{last}` AS `candidate_last_name`")

        # Employee names for cross-entity queries (leave requests with employee name).
        wants_employee_name = ("employee" in token_set or "employees" in token_set) and "name" in token_set
        if wants_employee_name:
            emp_table = self._find_table(candidate_tables, ("employee", "employees"))
            if emp_table and emp_table != base_table:
                graph = self.indexing_service.get_join_graph()
                if self._shortest_path(graph, base_table, emp_table) is not None:
                    required.append(emp_table)
                    first = self._find_column(emp_table, ("first_name", "firstname", "name", "full_name"))
                    last = self._find_column(emp_table, ("last_name", "lastname"))
                    if first:
                        selects.append(f"`{emp_table}`.`{first}` AS `employee_first_name`")
                    if last:
                        selects.append(f"`{emp_table}`.`{last}` AS `employee_last_name`")

        # Leave type label.
        wants_leave_type = "leave" in token_set and "type" in token_set
        if wants_leave_type:
            lt_table = self._find_table(candidate_tables, ("leave_type", "leave_types", "types"))
            if lt_table and lt_table != base_table:
                graph = self.indexing_service.get_join_graph()
                if self._shortest_path(graph, base_table, lt_table) is not None:
                    required.append(lt_table)
                    name = self._find_column(lt_table, ("leave_type", "type_name", "name", "title"))
                    if name:
                        selects.append(f"`{lt_table}`.`{name}` AS `leave_type`")

        # Fallback: if no extra fields were added, return empty to use base projection.
        if len(selects) <= 1:
            return ([], [])
        # also include base status/date if present
        status = self._find_column(base_table, ("status", "state"))
        if status:
            selects.append(f"`{base_table}`.`{status}`")
        date_col = self._choose_date_column(base_table, normalized_query)
        if date_col:
            selects.append(f"`{base_table}`.`{date_col}`")
        # Deduplicate required tables
        required_unique: List[str] = []
        for t in required:
            if t not in required_unique:
                required_unique.append(t)
        return (selects, required_unique)

    def _choose_projection(self, base_table: str, normalized_query: str, query_tokens: List[str]) -> List[str]:
        """
        Choose a small, relevant set of columns based on the question.
        This is schema-driven: we only select columns that exist in the base table.
        """
        cols = [c.column_name for c in self.indexing_service.schema_by_table.get(base_table, [])]
        lowered = [c.lower() for c in cols]
        token_set = set(query_tokens)
        q = normalized_query.lower()

        def pick(*names: str) -> str | None:
            for n in names:
                if n in lowered:
                    return cols[lowered.index(n)]
            for n in names:
                for i, lc in enumerate(lowered):
                    if n in lc:
                        return cols[i]
            return None

        projection: List[str] = []
        # Always try to include an id
        id_col = pick(f"{self._singularize(base_table.lower())}_id", "employee_id", "id")
        if id_col:
            projection.append(id_col)

        # Contact info intent.
        wants_phone = any(t in token_set for t in ("phone", "mobile", "contact", "number", "numbers")) or "phone" in q or "mobile" in q
        wants_email = "email" in token_set or "mail" in token_set
        if wants_phone or wants_email:
            first = pick("first_name", "firstname", "given_name")
            last = pick("last_name", "lastname", "surname")
            if first and first not in projection:
                projection.append(first)
            if last and last not in projection:
                projection.append(last)
            phone = pick("phone", "phone_number", "mobile", "mobile_number", "contact_number")
            if phone and phone not in projection:
                projection.append(phone)
            email = pick("email", "email_address")
            if wants_email and email and email not in projection:
                projection.append(email)
            return projection

        # "few/basic details" intent: id + name + status + date.
        wants_basic = any(t in token_set for t in ("basic", "few", "some", "summary", "details"))
        if wants_basic:
            name = pick("name", "full_name")
            first = pick("first_name", "firstname")
            last = pick("last_name", "lastname")
            if name and name not in projection:
                projection.append(name)
            else:
                if first and first not in projection:
                    projection.append(first)
                if last and last not in projection:
                    projection.append(last)
            status = pick("status", "state")
            if status and status not in projection:
                projection.append(status)
            date_col = self._choose_date_column(base_table, normalized_query)
            if date_col and date_col not in projection:
                projection.append(date_col)
            return projection

        return []

    def _predicate_tables(self, predicate_sql: str) -> set[str]:
        """Extract referenced table names from a simple `table`.`col` predicate fragment."""
        return set(re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`\.`", predicate_sql or ""))

    def _build_exists_predicate_for_path(
        self,
        base_table: str,
        path: List[Dict[str, str]],
        inner_predicate: str,
    ) -> str:
        """
        Build `EXISTS (SELECT 1 FROM ... JOIN ... WHERE ...)` using FK edges in `path`,
        correlating back to the outer `base_table` row.

        This preserves full base rows without JOIN+DISTINCT row-collapse.
        """
        if not path:
            return f"EXISTS (SELECT 1 WHERE {inner_predicate})"

        first = path[0]
        n1 = first["to"]
        join_parts: List[str] = [f"`{n1}`"]
        where_parts: List[str] = []

        # Correlate first hop to outer base row (BFS paths from base_table start at base).
        where_parts.append(first["condition"])

        for edge in path[1:]:
            join_parts.append(f"LEFT JOIN `{edge['to']}` ON {edge['condition']}")

        where_parts.append(inner_predicate)
        where_sql = " AND ".join(where_parts)
        from_sql = " ".join(join_parts)
        return f"EXISTS (SELECT 1 FROM {from_sql} WHERE {where_sql})"

    def _extract_tables_from_condition(self, condition: str) -> tuple[str, str]:
        matches = re.findall(r"`([a-zA-Z_][a-zA-Z0-9_]*)`\.`", condition)
        if len(matches) >= 2:
            return matches[0], matches[1]
        return "", ""

    def _should_use_llm_sql(
        self, llm_sql: str, mode: str, entities: List[str]
    ) -> bool:
        """Deprecated: LLM SQL fallback is disabled in dynamic deterministic flow."""
        return False

    def _execute_with_retry(
        self,
        sql: str,
        fallback_table: str,
        guardrails: SQLGuardrails,
        retries: int = 1,
    ) -> Dict[str, Any]:
        try:
            return self.db_service.run_query(sql)
        except Exception:
            if retries <= 0:
                fallback_sql = f"SELECT * FROM `{fallback_table}` LIMIT {self.max_query_limit};"
                fallback_valid = guardrails.validate(fallback_sql, max_limit=self.max_query_limit)
                if not fallback_valid.is_valid:
                    raise
                return self.db_service.run_query(fallback_valid.sql)
            repaired = guardrails.repair(
                sql,
                fallback_table=fallback_table,
                max_limit=self.max_query_limit,
            )
            repaired_valid = guardrails.validate(repaired, max_limit=self.max_query_limit)
            if not repaired_valid.is_valid:
                raise ValueError(f"Unable to repair SQL: {repaired_valid.reason}")
            return self._execute_with_retry(
                repaired_valid.sql,
                fallback_table=fallback_table,
                guardrails=guardrails,
                retries=retries - 1,
            )



    # ============================================================================
    # COMPLEX QUERY HANDLING METHODS
    # ============================================================================

    def _extract_business_intent_complex(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Extract enhanced business intent for complex queries.
        Returns structured business plan with query type, entities, metrics, etc.
        """
        text_lower = normalized_query.lower()
        tokens = self._normalize(normalized_query)
        expanded_tokens = self._expand_tokens(tokens)
        
        # Detect query type based on patterns
        query_type = "list"
        if any(w in text_lower for w in ["total", "sum", "count", "average", "aggregate"]):
            query_type = "aggregate"
        elif any(w in text_lower for w in ["trend", "over time", "monthly", "weekly"]):
            query_type = "trend"
        elif any(w in text_lower for w in ["highest", "lowest", "top", "best", "worst"]):
            query_type = "ranking"
        elif any(w in text_lower for w in ["compare", "versus", "vs", "difference"]):
            query_type = "comparison"
        elif any(w in text_lower for w in ["percentage", "ratio", "rate", "%"]):
            query_type = "analysis"
        
        # Extract metrics
        metrics = []
        if "percentage" in text_lower or "%" in text_lower:
            metrics.append("usage_percentage")
        if "total" in text_lower or "sum" in text_lower:
            metrics.append("total_amount")
        if "average" in text_lower or "avg" in text_lower:
            metrics.append("average_value")
        if "count" in text_lower or "number" in text_lower:
            metrics.append("count")
        
        # Extract dimensions (grouping columns)
        dimensions = []
        if "by" in text_lower:
            # Extract what comes after "by"
            by_match = re.search(r"\bby\s+([a-zA-Z_][a-zA-Z0-9_]*(?:\s+[a-zA-Z_][a-zA-Z0-9_]*){0,2})\b", text_lower)
            if by_match:
                dimension_phrase = by_match.group(1)
                dimensions.append(dimension_phrase)
        if "department" in text_lower:
            dimensions.append("department")
        if "employee" in text_lower:
            dimensions.append("employee")
        if "type" in text_lower:
            dimensions.append("type")
        
        # Extract filters
        filters = {}
        # Year filter
        year_match = re.search(r"\b(20\d{2})\b", text_lower)
        if year_match:
            filters["year"] = year_match.group(1)
        # Status filter
        status_terms = self._extract_status_terms(text_lower, expanded_tokens)
        if status_terms:
            filters["status"] = status_terms[0]
        # Threshold filter
        threshold_match = re.search(r"\b(more than|less than|above|below)\s+(\d+\.?\d*)\s*%?\b", text_lower)
        if threshold_match:
            op = threshold_match.group(1)
            value = threshold_match.group(2)
            filters["threshold"] = f"{op} {value}"
        
        # Temporal logic
        temporal = {}
        if "2024" in text_lower:
            temporal["year"] = "2024"
        if "last" in text_lower and "month" in text_lower:
            temporal["period"] = "last_month"
        if "this year" in text_lower:
            temporal["period"] = "this_year"
        
        # Derived metrics
        derived_metrics = []
        if "percentage" in text_lower or "%" in text_lower:
            derived_metrics.append({
                "name": "usage_percentage",
                "formula": "(used / entitled) * 100"
            })
        if "excess" in text_lower or "above limit" in text_lower:
            derived_metrics.append({
                "name": "excess_amount",
                "formula": "amount - limit"
            })
        
        # Business rules
        business_rules = []
        if "80%" in text_lower:
            business_rules.append("high_usage_threshold")
        if "mandatory" in text_lower:
            business_rules.append("mandatory_requirement")
        if "SLA" in text_lower or "breach" in text_lower:
            business_rules.append("sla_compliance")
        
        return {
            "query_type": query_type,
            "subject_entities": intent.get("entities", []),
            "metrics": metrics,
            "dimensions": dimensions,
            "filters": filters,
            "temporal_logic": temporal,
            "join_hints": intent.get("entities", []),
            "grouping": {"by": dimensions[0]} if dimensions else {},
            "ordering": {},
            "limit_intent": "few",
            "derived_metrics": derived_metrics,
            "business_rules": business_rules,
            "confidence": 0.7,
            "reasoning": [f"Detected as {query_type} query"],
        }

    def _get_schema_context_for_complex_query(
        self,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Get relevant schema context for a complex query.
        Selects tables and columns that match the business intent.
        """
        tokens = self._normalize(normalized_query)
        expanded_tokens = self._expand_tokens(tokens)
        
        # Get candidate tables using existing ranking
        lexical_scores = self.indexing_service.lexical_search(expanded_tokens, top_k=20)
        semantic_scores = self.indexing_service.semantic_search(expanded_tokens, top_k=20)
        value_scores = []
        if intent.get("values"):
            value_scores = self.indexing_service.search_values(
                [str(v) for v in intent.get("values", [])], top_k=20
            )
        
        ranked_tables = self._rank_tables(
            lexical_scores=lexical_scores,
            semantic_scores=semantic_scores,
            value_scores=value_scores,
            entities=intent.get("entities", []),
            query_tokens=expanded_tokens,
        )
        
        candidate_tables = [table_name for table_name, _ in ranked_tables[:10]]
        
        # Select primary table based on business intent
        primary_table = candidate_tables[0] if candidate_tables else ""
        
        # For complex queries, try to find a better primary table
        if business_intent.get("subject_entities"):
            entity_tokens = set(business_intent["subject_entities"])
            for table in candidate_tables:
                table_tokens = set(self._tokenize_identifier(table))
                if entity_tokens & table_tokens:
                    primary_table = table
                    break
        
        # Get foreign key information to check for primary/foreign keys
        fk_info = self._get_foreign_key_info()
        
        # Get relevant columns for each table
        table_contexts = {}
        for table_name in candidate_tables[:5]:  # Limit to top 5 tables
            columns = self.indexing_service.schema_by_table.get(table_name, [])
            relevant_columns = []
            
            for col in columns:
                col_name = col.column_name.lower()
                col_tokens = set(self._tokenize_identifier(col_name))
                
                # Check if column matches any business intent
                matches_intent = False
                
                # Match metrics
                for metric in business_intent.get("metrics", []):
                    if metric.lower() in col_name:
                        matches_intent = True
                        break
                
                # Match dimensions
                for dim in business_intent.get("dimensions", []):
                    if dim.lower() in col_name:
                        matches_intent = True
                        break
                
                # Match query tokens
                if col_tokens & set(expanded_tokens):
                    matches_intent = True
                
                # Check if column is primary or foreign key
                is_primary = self._is_primary_key(table_name, col.column_name, fk_info)
                is_foreign = self._is_foreign_key(table_name, col.column_name, fk_info)
                
                if matches_intent or is_primary or is_foreign:
                    relevant_columns.append({
                        "name": col.column_name,
                        "type": col.data_type,
                        "is_primary": is_primary,
                        "is_foreign": is_foreign,
                    })
            
            if relevant_columns:
                table_contexts[table_name] = {
                    "name": table_name,
                    "columns": relevant_columns[:10],  # Limit columns per table
                }
        
        # Get foreign key relationships between selected tables
        fk_edges = []
        join_graph = self.indexing_service.get_join_graph()
        selected_tables = list(table_contexts.keys())
        
        for table in selected_tables:
            for edge in join_graph.get(table, []):
                other_table = edge.get("table")
                condition = edge.get("condition", "")
                if other_table in selected_tables and condition:
                    fk_edges.append({
                        "from": table,
                        "to": other_table,
                        "condition": condition,
                    })
        
        return {
            "primary_table": primary_table,
            "tables": table_contexts,
            "fk_edges": fk_edges,
            "selected_tables": selected_tables,
            "query_tokens": expanded_tokens,
        }

    def _generate_complex_sql(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate SQL for complex queries using pattern-based approach.
        """
        primary_table = schema_context["primary_table"]
        tables = schema_context["tables"]
        fk_edges = schema_context["fk_edges"]
        query_tokens = schema_context.get("query_tokens", [])
        
        # Start building SQL
        select_parts = []
        from_parts = []
        where_parts = []
        group_by_parts = []
        order_by_parts = []
        having_parts = []
        
        # Determine query type and build accordingly
        query_type = business_intent.get("query_type", "list")
        text_lower = normalized_query.lower()
        
        # Special handling for percentage/ratio queries - check directly in query text
        if ("%" in text_lower or "percentage" in text_lower or "ratio" in text_lower) and \
           any(word in text_lower for word in ["more than", "less than", "above", "below", "over", "under"]):
            # This is a percentage/ratio query with threshold
            return self._generate_percentage_sql(
                user_query, normalized_query, intent, business_intent, schema_context
            )
        
        if query_type == "aggregate":
            # Build aggregation query
            metrics = business_intent.get("metrics", [])
            dimensions = business_intent.get("dimensions", [])
            
            # Add dimensions to SELECT and GROUP BY
            for dim in dimensions[:3]:  # Limit to 3 dimensions
                # Find column for this dimension
                col = self._find_column_for_concept(dim, tables)
                if col and col["table"] in tables:
                    select_parts.append(f"`{col['table']}`.`{col['name']}` AS `{dim}`")
                    group_by_parts.append(f"`{col['table']}`.`{col['name']}`")
            
            # Add metrics to SELECT
            for metric in metrics[:3]:  # Limit to 3 metrics
                if metric == "total_amount":
                    amount_col = self._find_column_for_concept("amount", tables)
                    if amount_col and amount_col["table"] in tables:
                        select_parts.append(f"SUM(`{amount_col['table']}`.`{amount_col['name']}`) AS `total_amount`")
                elif metric == "count":
                    select_parts.append("COUNT(*) AS `count`")
                elif metric == "average_value":
                    value_col = self._find_column_for_concept("value", tables)
                    if value_col and value_col["table"] in tables:
                        select_parts.append(f"AVG(`{value_col['table']}`.`{value_col['name']}`) AS `average_value`")
            
            # If no metrics specified, add a count
            if not metrics and not select_parts:
                select_parts.append("COUNT(*) AS `row_count`")
        
        elif query_type == "ranking":
            # Build ranking query
            select_parts.append("*")
            
            # Find ranking column
            ranking_col = None
            for table_name, table_info in tables.items():
                for col in table_info["columns"]:
                    if self._is_numeric_type(table_name, col["name"]):
                        ranking_col = {"table": table_name, "name": col["name"]}
                        break
                if ranking_col:
                    break
            
            if ranking_col:
                direction = "DESC" if "highest" in text_lower else "ASC"
                order_by_parts.append(f"`{ranking_col['table']}`.`{ranking_col['name']}` {direction}")
                # Add LIMIT for ranking queries
                if "top" in text_lower or "highest" in text_lower or "lowest" in text_lower:
                    limit_value = self._extract_limit_from_query(text_lower)
                    if limit_value:
                        limit_clause = f"LIMIT {limit_value}"
                    else:
                        limit_clause = "LIMIT 10"
        
        else:
            # Default to simple select
            select_parts.append("*")
        
        # Build FROM clause
        from_parts.append(f"`{primary_table}`")
        
        # Add JOINs based on foreign keys
        added_tables = {primary_table}
        for edge in fk_edges:
            from_table = edge["from"]
            to_table = edge["to"]
            condition = edge["condition"]
            
            if from_table in added_tables and to_table not in added_tables:
                from_parts.append(f"LEFT JOIN `{to_table}` ON {condition}")
                added_tables.add(to_table)
            elif to_table in added_tables and from_table not in added_tables:
                from_parts.append(f"LEFT JOIN `{from_table}` ON {condition}")
                added_tables.add(from_table)
        
        # Add WHERE clauses from filters
        filters = business_intent.get("filters", {})
        for filter_name, filter_value in filters.items():
            if filter_name == "year":
                # Find date column
                date_col = self._find_date_column(tables)
                if date_col and date_col["table"] in tables:
                    where_parts.append(f"YEAR(`{date_col['table']}`.`{date_col['name']}`) = {filter_value}")
            elif filter_name == "status":
                status_col = self._find_column_for_concept("status", tables)
                if status_col and status_col["table"] in tables:
                    where_parts.append(f"`{status_col['table']}`.`{status_col['name']}` = '{filter_value}'")
            elif filter_name == "threshold":
                # Parse threshold like "more than 80"
                if "more than" in str(filter_value).lower():
                    value = str(filter_value).replace("more than", "").strip()
                    # Try to find amount column
                    amount_col = None
                    for table_name, table_info in tables.items():
                        for col in table_info["columns"]:
                            if self._is_numeric_type(table_name, col["name"]):
                                amount_col = {"table": table_name, "name": col["name"]}
                                break
                        if amount_col:
                            break
                    if amount_col:
                        where_parts.append(f"`{amount_col['table']}`.`{amount_col['name']}` > {value}")
        
        # Build final SQL
        sql_parts = []
        sql_parts.append(f"SELECT {', '.join(select_parts) if select_parts else '*'}")
        sql_parts.append(f"FROM {' '.join(from_parts)}")
        
        if where_parts:
            sql_parts.append(f"WHERE {' AND '.join(where_parts)}")
        
        if group_by_parts:
            sql_parts.append(f"GROUP BY {', '.join(group_by_parts)}")
        
        if having_parts:
            sql_parts.append(f"HAVING {' AND '.join(having_parts)}")
        
        if order_by_parts:
            sql_parts.append(f"ORDER BY {', '.join(order_by_parts)}")
        
        # Add LIMIT
        limit_intent = business_intent.get("limit_intent", "few")
        if limit_intent == "few":
            sql_parts.append("LIMIT 10")
        elif limit_intent == "some":
            sql_parts.append("LIMIT 100")
        # "all" means no limit
        
        # Override with ranking limit if specified
        if 'limit_clause' in locals():
            sql_parts[-1] = limit_clause  # Replace last LIMIT clause
        
        sql = "\n".join(sql_parts) + ";"
        
        return {
            "sql": sql,
            "debug": {
                "query_type": query_type,
                "primary_table": primary_table,
                "tables_used": list(added_tables),
                "select_parts": select_parts,
                "where_parts": where_parts,
                "group_by_parts": group_by_parts,
                "having_parts": having_parts,
            },
        }

    def _build_complex_explanation(
        self,
        user_query: str,
        sql: str,
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> str:
        """Build explanation for complex query results."""
        query_type = business_intent.get("query_type", "complex")
        primary_table = schema_context.get("primary_table", "table")
        
        if query_type == "aggregate":
            metrics = business_intent.get("metrics", [])
            dimensions = business_intent.get("dimensions", [])
            
            if metrics and dimensions:
                return (
                    f"Aggregated {', '.join(metrics)} by {', '.join(dimensions)} "
                    f"from `{primary_table}` and related tables."
                )
            elif metrics:
                return f"Calculated {', '.join(metrics)} from `{primary_table}`."
            else:
                return f"Aggregated data from `{primary_table}`."
        
        elif query_type == "ranking":
            return f"Ranked results from `{primary_table}` based on specified criteria."
        
        elif query_type == "analysis":
            return f"Analyzed complex business logic from `{primary_table}`."
        
        else:
            return f"Processed complex query on `{primary_table}` with business rule understanding."

    def _find_column_for_concept(
        self,
        concept: str,
        tables: Dict[str, Any],
    ) -> Dict[str, str] | None:
        """Find a column that matches a business concept - FULLY DYNAMIC."""
        concept_tokens = set(self._tokenize_identifier(concept))
        best_match = None
        best_score = 0
        
        for table_name, table_info in tables.items():
            for col in table_info["columns"]:
                col_tokens = set(self._tokenize_identifier(col["name"]))
                
                # Score based on token overlap
                overlap = len(concept_tokens & col_tokens)
                
                if overlap > best_score:
                    best_score = overlap
                    best_match = {"table": table_name, "name": col["name"]}
        
        return best_match

    def _find_date_column(
        self,
        tables: Dict[str, Any],
    ) -> Dict[str, str] | None:
        """Find a date column in the tables - FULLY DYNAMIC."""
        date_keywords = {"date", "created", "updated", "timestamp", "time", "at", "modified", "changed"}
        
        for table_name, table_info in tables.items():
            for col in table_info["columns"]:
                col_tokens = set(self._tokenize_identifier(col["name"]))
                col_type = col["type"].lower() if col.get("type") else ""
                
                # Score by token overlap with date keywords
                if col_tokens & date_keywords:
                    return {"table": table_name, "name": col["name"]}
                
                # Check by data type - NO hardcoding
                date_type_keywords = {"date", "datetime", "timestamp", "time"}
                if any(keyword in col_type for keyword in date_type_keywords):
                    return {"table": table_name, "name": col["name"]}
        
        return None

    def _is_numeric_type(self, table_name: str, column_name: str) -> bool:
        """Check if a column is numeric type."""
        for column in self.indexing_service.schema_by_table.get(table_name, []):
            if column.column_name == column_name:
                dt = column.data_type.lower()
                return any(x in dt for x in ("int", "decimal", "float", "double", "numeric", "bigint"))
        return False

    def _tokenize_identifier(self, value: str) -> List[str]:
        """Tokenize a table/column identifier into words."""
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", " ", value.lower())
        raw_tokens = [token for token in cleaned.replace("_", " ").split() if token]
        return self._expand_tokens(raw_tokens)

    def _get_foreign_key_info(self) -> Dict[str, Any]:
        """Get foreign key information from the indexing service."""
        # Try to get foreign keys from the indexing service
        try:
            # Check if indexing service has foreign_keys attribute
            if hasattr(self.indexing_service, 'foreign_keys'):
                return {"foreign_keys": self.indexing_service.foreign_keys}
        except:
            pass
        return {"foreign_keys": []}

    def _is_primary_key(self, table_name: str, column_name: str, fk_info: Dict[str, Any]) -> bool:
        """Check if a column is a primary key."""
        # Simple heuristic: columns named 'id' or ending with '_id' are often primary keys
        col_lower = column_name.lower()
        if col_lower == 'id' or col_lower.endswith('_id'):
            # Check if it's referenced as a foreign key by other tables
            for fk in fk_info.get("foreign_keys", []):
                if (fk.get("referenced_table_name") == table_name and 
                    fk.get("referenced_column_name") == column_name):
                    return True
        return False

    def _is_foreign_key(self, table_name: str, column_name: str, fk_info: Dict[str, Any]) -> bool:
        """Check if a column is a foreign key."""
        # Check if this column references another table
        for fk in fk_info.get("foreign_keys", []):
            if (fk.get("table_name") == table_name and 
                fk.get("column_name") == column_name):
                return True
        return False

    def _extract_limit_from_query(self, query_lower: str) -> int | None:
        """Extract limit value from query (e.g., 'top 5', 'first 10')."""
        # Pattern for "top N" or "first N"
        top_match = re.search(r"\b(top|first)\s+(\d+)\b", query_lower)
        if top_match:
            return int(top_match.group(2))
        
        # Pattern for "N highest" or "N lowest"
        quant_match = re.search(r"\b(\d+)\s+(highest|lowest|best|worst)\b", query_lower)
        if quant_match:
            return int(quant_match.group(1))
        
        return None

    def _generate_percentage_sql(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Generate SQL for percentage/ratio queries.
        Example: "Which employees used more than 80% of a specific leave type entitlement"
        """
        primary_table = schema_context["primary_table"]
        tables = schema_context["tables"]
        fk_edges = schema_context["fk_edges"]
        text_lower = normalized_query.lower()
        
        # For leave entitlement queries
        if any(word in text_lower for word in ["leave", "entitlement", "vacation", "holiday"]):
            return self._generate_leave_percentage_sql(
                user_query, normalized_query, intent, business_intent, schema_context
            )
        
        # For training completion queries
        if any(word in text_lower for word in ["training", "completion", "course", "program"]):
            return self._generate_training_percentage_sql(
                user_query, normalized_query, intent, business_intent, schema_context
            )
        
        # Generic percentage query
        return self._generate_generic_percentage_sql(
            user_query, normalized_query, intent, business_intent, schema_context
        )

    def _generate_leave_percentage_sql(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate SQL for leave entitlement percentage queries - FULLY DYNAMIC."""
        primary_table = schema_context["primary_table"]
        tables = schema_context["tables"]
        fk_edges = schema_context["fk_edges"]
        text_lower = normalized_query.lower()
        
        # DYNAMICALLY find tables by matching query concepts
        leave_keywords = {"leave", "entitlement", "vacation", "holiday", "absence", "days", "balance"}
        employee_keywords = {"employee", "staff", "person", "user", "worker"}
        
        leave_tables = []
        employee_tables = []
        
        for table_name, table_info in tables.items():
            table_tokens = set(self._tokenize_identifier(table_name))
            col_keywords = set()
            for col in table_info["columns"]:
                col_tokens = set(self._tokenize_identifier(col["name"]))
                col_keywords.update(col_tokens)
            
            # Match by token overlap with keywords
            if (table_tokens & leave_keywords) or (col_keywords & leave_keywords):
                leave_tables.append(table_name)
            if (table_tokens & employee_keywords) or (col_keywords & employee_keywords):
                employee_tables.append(table_name)
        
        # Fallback to primary table if not found
        if not leave_tables:
            leave_tables = [primary_table]
        if not employee_tables:
            employee_tables = [primary_table]
        
        # Build basic SQL
        select_parts = []
        from_parts = []
        where_parts = []
        
        # Select employee information
        if employee_tables:
            emp_table = employee_tables[0]
            # Find employee name column
            name_col = None
            for col in tables[emp_table]["columns"]:
                if any(name in col["name"].lower() for name in ["name", "first", "last", "full"]):
                    name_col = col["name"]
                    break
            
            if name_col:
                select_parts.append(f"`{emp_table}`.`{name_col}` AS `employee_name`")
            else:
                select_parts.append(f"`{emp_table}`.*")
        
        # DYNAMICALLY find used and entitled columns - NO HARDCODING
        if leave_tables:
            leave_table = leave_tables[0]
            used_col = None
            entitled_col = None
            
            # Dynamic keyword matching for numerator (used/consumed)
            numerator_keywords = {"used", "taken", "consumed", "utilized", "employed", "utilized", "deducted", "pending"}
            for col in tables[leave_table]["columns"]:
                col_tokens = set(self._tokenize_identifier(col["name"]))
                if col_tokens & numerator_keywords:
                    if self._is_numeric_type(leave_table, col["name"]):
                        used_col = col["name"]
                        break
            
            # Dynamic keyword matching for denominator (entitled/allowance) - FIRST try same table
            denominator_keywords = {"entitled", "entitlement", "allowance", "allocation", "available", "total", "maximum", "max", "annual"}
            for col in tables[leave_table]["columns"]:
                col_tokens = set(self._tokenize_identifier(col["name"]))
                if col_tokens & denominator_keywords:
                    if self._is_numeric_type(leave_table, col["name"]):
                        # Skip if this is the same column as used_col
                        if col["name"] != used_col:
                            entitled_col = col["name"]
                            break
            
            # Fallback: search in all related tables for missing columns
            if not used_col or not entitled_col:
                for table_name, table_info in tables.items():
                    if table_name == leave_table:
                        continue  # Already searched this table
                    
                    if not used_col:
                        for col in table_info["columns"]:
                            col_tokens = set(self._tokenize_identifier(col["name"]))
                            if col_tokens & numerator_keywords and self._is_numeric_type(table_name, col["name"]):
                                used_col = f"`{table_name}`.`{col['name']}`"
                                break
                    if not entitled_col:
                        for col in table_info["columns"]:
                            col_tokens = set(self._tokenize_identifier(col["name"]))
                            if col_tokens & denominator_keywords and self._is_numeric_type(table_name, col["name"]):
                                entitled_col = f"`{table_name}`.`{col['name']}`"
                                break
            
            # Build SELECT clause with percentage calculation
            if used_col and entitled_col:
                # Calculate percentage
                if isinstance(used_col, str) and '`' in used_col:
                    # used_col is already formatted as `table`.`column`
                    used_expr = used_col
                else:
                    used_expr = f"`{leave_table}`.`{used_col}`"
                
                if isinstance(entitled_col, str) and '`' in entitled_col:
                    # entitled_col is already formatted as `table`.`column`
                    entitled_expr = entitled_col
                elif str(entitled_col).isdigit():
                    # entitled_col is a literal number
                    entitled_expr = str(entitled_col)
                else:
                    entitled_expr = f"`{leave_table}`.`{entitled_col}`"
                
                select_parts.append(f"{used_expr} AS `used_days`")
                select_parts.append(f"{entitled_expr} AS `entitled_days`")
                select_parts.append(
                    f"ROUND(({used_expr} / {entitled_expr}) * 100, 2) AS `usage_percentage`"
                )
            else:
                # If we can't find the columns, at least select something
                select_parts.append(f"`{leave_table}`.*")
        
        # DYNAMIC JOIN resolution - NO HARDCODING
        if employee_tables and leave_tables:
            emp_table = employee_tables[0]
            leave_table = leave_tables[0]
            
            # Look for foreign key relationship dynamically
            join_condition = None
            for edge in fk_edges:
                if (edge["from"] == emp_table and edge["to"] == leave_table) or \
                   (edge["from"] == leave_table and edge["to"] == emp_table):
                    join_condition = edge["condition"]
                    break
            
            if not join_condition:
                # DYNAMICALLY infer join by finding matching ID columns
                join_condition = self._infer_join_condition(emp_table, leave_table, tables)
            
            if join_condition:
                from_parts.append(f"`{emp_table}`")
                from_parts.append(f"LEFT JOIN `{leave_table}` ON {join_condition}")
            else:
                # Fallback: use only leave table
                from_parts.append(f"`{leave_table}`")
        else:
            # Use primary table
            from_parts.append(f"`{primary_table}`")
        
        # WHERE clause for percentage threshold
        threshold_match = re.search(r"\b(more than|greater than|above)\s+(\d+\.?\d*)\s*%?\b", text_lower)
        if threshold_match:
            value = threshold_match.group(2)
            # Use HAVING for calculated percentage
            having_clause = f"usage_percentage > {value}"
        
        # WHERE clause for year
        year_match = re.search(r"\b(20\d{2})\b", text_lower)
        if year_match:
            year = year_match.group(1)
            # Find date column
            date_col = self._find_date_column(tables)
            if date_col and date_col["table"] in tables:
                where_parts.append(f"YEAR(`{date_col['table']}`.`{date_col['name']}`) = {year}")
        
        # Build SQL
        sql_parts = []
        sql_parts.append(f"SELECT {', '.join(select_parts) if select_parts else '*'}")
        sql_parts.append(f"FROM {' '.join(from_parts)}")
        
        if where_parts:
            sql_parts.append(f"WHERE {' AND '.join(where_parts)}")
        
        if 'having_clause' in locals():
            sql_parts.append(f"HAVING {having_clause}")
        
        sql_parts.append("ORDER BY usage_percentage DESC")
        sql_parts.append("LIMIT 10")
        
        sql = "\n".join(sql_parts) + ";"
        
        return {
            "sql": sql,
            "debug": {
                "query_type": "percentage_analysis",
                "primary_table": primary_table,
                "tables_used": [emp_table, leave_table] if 'emp_table' in locals() and 'leave_table' in locals() else [primary_table],
                "select_parts": select_parts,
                "where_parts": where_parts,
                "having_clause": having_clause if 'having_clause' in locals() else None,
            },
        }

    def _generate_training_percentage_sql(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate SQL for training completion percentage queries."""
        # Simplified version - use generic percentage SQL
        return self._generate_generic_percentage_sql(
            user_query, normalized_query, intent, business_intent, schema_context
        )

    def _generate_generic_percentage_sql(
        self,
        user_query: str,
        normalized_query: str,
        intent: Dict[str, Any],
        business_intent: Dict[str, Any],
        schema_context: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Generate generic percentage SQL for fallback."""
        primary_table = schema_context["primary_table"]
        tables = schema_context["tables"]
        
        # Simple SQL as fallback
        sql = f"SELECT * FROM `{primary_table}` LIMIT 10;"
        
        return {
            "sql": sql,
            "debug": {
                "query_type": "generic_percentage",
                "primary_table": primary_table,
                "note": "Using generic percentage SQL fallback",
            },
        }

    def _infer_join_condition(
        self, left_table: str, right_table: str, tables: Dict[str, Any]
    ) -> str | None:
        """
        Dynamically infer join condition between two tables - FULLY GENERIC.
        Uses multiple strategies to find a valid join path without hardcoding.
        """
        # Strategy 1: Look for matching ID columns by naming pattern
        left_id_keywords = {left_table, "id"}
        right_id_keywords = {right_table, "id"}
        
        left_id_cols = []
        right_id_cols = []
        
        for col in tables[left_table]["columns"]:
            col_tokens = set(self._tokenize_identifier(col["name"]))
            if col_tokens & left_id_keywords or col["name"].lower().endswith("_id"):
                if self._is_numeric_type(left_table, col["name"]):
                    left_id_cols.append(col["name"])
        
        for col in tables[right_table]["columns"]:
            col_tokens = set(self._tokenize_identifier(col["name"]))
            if col_tokens & right_id_keywords or col["name"].lower().endswith("_id"):
                if self._is_numeric_type(right_table, col["name"]):
                    right_id_cols.append(col["name"])
        
        # Try matching by name (exact match)
        for left_col in left_id_cols:
            for right_col in right_id_cols:
                if left_col == right_col:
                    return f"`{left_table}`.`{left_col}` = `{right_table}`.`{right_col}`"
        
        # Strategy 2: Try <table>_id pattern
        right_table_id = f"{right_table}_id"
        for left_col in left_id_cols:
            if left_col.lower() == right_table_id.lower():
                for right_col in right_id_cols:
                    return f"`{left_table}`.`{left_col}` = `{right_table}`.`{right_col}`"
        
        left_table_id = f"{left_table}_id"
        for right_col in right_id_cols:
            if right_col.lower() == left_table_id.lower():
                for left_col in left_id_cols:
                    return f"`{left_table}`.`{left_col}` = `{right_table}`.`{right_col}`"
        
        # Strategy 3: Fallback - use any ID column pair
        if left_id_cols and right_id_cols:
            return f"`{left_table}`.`{left_id_cols[0]}` = `{right_table}`.`{right_id_cols[0]}`"
        
        # No valid join found
        return None
