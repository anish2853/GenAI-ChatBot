from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict
from time import perf_counter
from typing import Any, Dict

from .stores.schema_store import SchemaStore
from .stores.value_index import ValueIndex
from .stores.embedding_index import EmbeddingIndex
from .modules.query_normalizer import QueryNormalizer
from .modules.entity_value_extractor import EntityValueExtractor
from .modules.hybrid_retrieval import HybridRetrievalEngine
from .modules.table_ranking import TableRankingEngine
from .modules.join_resolver import JoinResolver
from .modules.sql_generator import SQLGenerator
from .modules.validator import SQLValidator
from .modules.executor import SQLExecutor
from .modules.formatter import ResultFormatter
from .modules.complexity_detector import ComplexityDetector
from .modules.business_intent_extractor import BusinessIntentExtractor
from .modules.schema_linker import SchemaLinker
from .modules.join_path_planner import JoinPathPlanner
from .modules.sql_plan_builder import SQLPlanBuilder
from .modules.semantic_validator import SemanticValidator, FallbackRepair
from .runtime.cache import TTLCache
from .runtime.scaling import ScalingSettings, build_scaling_report
from .runtime.telemetry import QueryTelemetry


class SQLChatbotPipeline:
    def __init__(self, llm_service=None) -> None:
        self.scaling_settings = ScalingSettings()
        self.schema_store = SchemaStore()
        self.schema_store.load()
        self.value_index = ValueIndex(self.schema_store)
        self.embedding_index = EmbeddingIndex(self.schema_store)

        self.normalizer = QueryNormalizer()
        self.extractor = EntityValueExtractor()
        self.retriever = HybridRetrievalEngine(
            self.schema_store, self.value_index, self.embedding_index
        )
        self.ranker = TableRankingEngine(self.schema_store)
        self.join_resolver = JoinResolver(self.schema_store)
        self.sql_generator = SQLGenerator(self.schema_store)
        self.validator = SQLValidator(self.schema_store)
        self.executor = SQLExecutor(self.schema_store)
        self.formatter = ResultFormatter()
        
        # Complex query modules
        self.complexity_detector = ComplexityDetector()
        self.business_intent_extractor = BusinessIntentExtractor(llm_service=llm_service)
        self.schema_linker = SchemaLinker(self.schema_store, self.embedding_index)
        self.join_path_planner = JoinPathPlanner(self.schema_store)
        self.sql_plan_builder = SQLPlanBuilder()
        self.semantic_validator = SemanticValidator(self.schema_store)
        self.fallback_repair = FallbackRepair(self.schema_store)
        
        self.query_cache: TTLCache[str, Dict[str, Any]] = TTLCache(
            max_size=256, ttl_seconds=self.scaling_settings.query_cache_ttl_seconds
        )
        self.retrieval_cache: TTLCache[str, object] = TTLCache(
            max_size=512, ttl_seconds=self.scaling_settings.query_cache_ttl_seconds
        )
        self._apply_scaling_settings()
        self.build_indices()

    def load_schema(self) -> Dict[str, Any]:
        self.schema_store.load()
        self.query_cache.clear()
        self.retrieval_cache.clear()
        return {"tables_found": len(self.schema_store.tables)}

    def build_indices(self) -> Dict[str, Any]:
        self.query_cache.clear()
        self.retrieval_cache.clear()
        self.value_index.build()
        self.embedding_index.build()
        self.retriever.build()
        return {
            "indices_built": ["bm25_schema", "dense_schema", "value_index"],
        }

    def query(self, user_query: str) -> Dict[str, Any]:
        cached_response = self.query_cache.get(user_query)
        if cached_response is not None:
            response = deepcopy(cached_response)
            response.setdefault("performance", {})
            response["performance"].setdefault("durations_ms", {})
            response["performance"].setdefault("metadata", {})
            response["performance"]["metadata"]["query_cache"] = "hit"
            return response

        telemetry = QueryTelemetry()

        started_at = perf_counter()
        normalized = self.normalizer.normalize(user_query)
        telemetry.record_duration("normalize", started_at)

        started_at = perf_counter()
        intent = self.extractor.extract(normalized)
        telemetry.record_duration("extract_intent", started_at)

        # Detect query complexity
        started_at = perf_counter()
        complexity_score = self.complexity_detector.detect(intent)
        telemetry.record_duration("detect_complexity", started_at)
        telemetry.set_metadata("complexity_score", complexity_score.score)
        telemetry.set_metadata("is_complex", complexity_score.is_complex)

        # Route to simple or complex pipeline
        if complexity_score.is_complex:
            return self._query_complex(user_query, normalized, intent, complexity_score, telemetry)
        else:
            return self._query_simple(user_query, intent, telemetry)

    def _query_simple(self, user_query: str, intent: Any, telemetry: QueryTelemetry) -> Dict[str, Any]:
        """Process simple queries using the existing simple pipeline (unchanged)."""
        retrieval_cache_key = intent.normalized_query
        started_at = perf_counter()
        retrieval_results = self.retrieval_cache.get(retrieval_cache_key)
        if retrieval_results is None:
            retrieval_results = self.retriever.retrieve(intent)
            self.retrieval_cache.set(retrieval_cache_key, retrieval_results)
            telemetry.set_metadata("retrieval_cache", "miss")
        else:
            telemetry.set_metadata("retrieval_cache", "hit")
        telemetry.record_duration("retrieve", started_at)

        started_at = perf_counter()
        table_selection = self.ranker.rank(intent, retrieval_results)
        telemetry.record_duration("rank_tables", started_at)

        started_at = perf_counter()
        join_plan = self.join_resolver.resolve(table_selection)
        telemetry.record_duration("resolve_joins", started_at)

        started_at = perf_counter()
        generated_sql = self.sql_generator.generate(intent, table_selection, join_plan)
        telemetry.record_duration("generate_sql", started_at)

        started_at = perf_counter()
        validated_sql = self._validate_with_retry(generated_sql, join_plan.primary_table)
        telemetry.record_duration("validate_sql", started_at)

        started_at = perf_counter()
        try:
            execution_result = self.executor.execute(validated_sql)
            telemetry.set_metadata("execution_fallback", False)
        except Exception:
            fallback_sql = self.validator.repair(generated_sql, join_plan.primary_table)
            execution_result = self.executor.execute(self.validator.validate(fallback_sql))
            telemetry.set_metadata("execution_fallback", True)
        telemetry.record_duration("execute_sql", started_at)

        started_at = perf_counter()
        response_payload = self.formatter.format(
            intent, table_selection, join_plan, validated_sql, execution_result
        )
        telemetry.record_duration("format_result", started_at)
        telemetry.set_metadata("candidate_table_count", len(table_selection.candidate_tables))
        telemetry.set_metadata("resolved_table_count", len(join_plan.tables))
        telemetry.set_metadata("pipeline", "simple")

        response = {
            "analysis": asdict(intent),
            "candidate_tables": table_selection.candidate_tables,
            "resolved_tables": join_plan.tables,
            "sql": validated_sql.sql_text,
            "results": response_payload["rows"],
            "explanation": response_payload["explanation"],
            "performance": {
                "durations_ms": telemetry.durations_ms,
                "metadata": telemetry.metadata,
            },
            "scaling": build_scaling_report(self.scaling_settings),
        }
        self.query_cache.set(user_query, response)
        return response

    def _query_complex(
        self,
        user_query: str,
        normalized: Any,
        intent: Any,
        complexity_score: Any,
        telemetry: QueryTelemetry,
    ) -> Dict[str, Any]:
        """Process complex queries using the new complex pipeline."""
        try:
            # Step 1: Extract business intent
            started_at = perf_counter()
            business_plan = self.business_intent_extractor.extract(intent, self._get_schema_summary())
            telemetry.record_duration("extract_business_plan", started_at)

            # Step 2: Link to schema
            started_at = perf_counter()
            schema_linking = self.schema_linker.link(
                business_plan.subject_entities,
                business_plan.metrics,
                business_plan.dimensions,
                business_plan.filters,
            )
            telemetry.record_duration("link_schema", started_at)

            # Step 3: Plan joins
            started_at = perf_counter()
            primary_table = (
                schema_linking.entities[0].table_name
                if schema_linking.entities
                else list(self.schema_store.tables.keys())[0]
            )
            target_tables = [
                e.table_name for e in schema_linking.entities[1:]
            ]
            join_plan = self.join_path_planner.plan(primary_table, target_tables, schema_linking.join_hints)
            telemetry.record_duration("plan_joins", started_at)

            # Step 4: Build SQL
            started_at = perf_counter()
            generated_sql = self.sql_plan_builder.build(business_plan, schema_linking, join_plan)
            telemetry.record_duration("build_sql", started_at)

            # Step 5: Validate SQL
            started_at = perf_counter()
            validation = self.semantic_validator.validate(
                generated_sql.sql_text, business_plan, join_plan.all_tables
            )
            telemetry.record_duration("validate_complex_sql", started_at)

            # If validation fails, attempt repair or fallback to simple
            if not validation.is_valid:
                if validation.can_repair:
                    started_at = perf_counter()
                    repaired_sql = self.fallback_repair.repair(generated_sql.sql_text, " ".join(validation.errors))
                    telemetry.record_duration("repair_sql", started_at)
                    generated_sql.sql_text = repaired_sql
                else:
                    # Fallback to simple pipeline
                    telemetry.set_metadata("complex_fallback", "validation_failed")
                    return self._query_simple(user_query, intent, telemetry)

            # Step 6: Execute
            started_at = perf_counter()
            try:
                from .modules.validator import ValidatedSQL
                execution_result = self.executor.execute(ValidatedSQL(sql_text=generated_sql.sql_text))
                telemetry.set_metadata("execution_fallback", False)
            except Exception as e:
                telemetry.set_metadata("execution_error", str(e))
                # Fallback to simple pipeline if execution fails
                return self._query_simple(user_query, intent, telemetry)
            telemetry.record_duration("execute_complex_sql", started_at)

            # Step 7: Format response
            started_at = perf_counter()
            explanation = self._generate_complex_explanation(business_plan, schema_linking, generated_sql)
            telemetry.record_duration("format_complex_result", started_at)
            telemetry.set_metadata("pipeline", "complex")
            telemetry.set_metadata("business_plan_type", business_plan.query_type)

            response = {
                "analysis": asdict(intent),
                "business_plan": {
                    "query_type": business_plan.query_type,
                    "entities": business_plan.subject_entities,
                    "metrics": business_plan.metrics,
                    "dimensions": business_plan.dimensions,
                    "confidence": business_plan.confidence,
                },
                "schema_linking": {
                    "entities": [(e.entity_name, e.table_name, e.confidence) for e in schema_linking.entities],
                    "metrics": [(m.metric_name, m.table_name, m.column_name) for m in schema_linking.metrics],
                },
                "sql": generated_sql.sql_text,
                "results": execution_result.rows,
                "explanation": explanation,
                "performance": {
                    "durations_ms": telemetry.durations_ms,
                    "metadata": telemetry.metadata,
                },
                "scaling": build_scaling_report(self.scaling_settings),
            }
            self.query_cache.set(user_query, response)
            return response

        except Exception as e:
            # Safety: if anything fails in complex pipeline, fall back to simple
            telemetry.set_metadata("complex_error", str(e))
            return self._query_simple(user_query, intent, telemetry)

    def _get_schema_summary(self) -> str:
        """Get a brief summary of the schema for LLM context."""
        summary = []
        for table_name, table in self.schema_store.tables.items():
            columns = ", ".join(col.name for col in table.columns[:5])  # First 5 columns
            summary.append(f"{table_name}: {columns}")
        return "\n".join(summary[:10])  # First 10 tables

    def _generate_complex_explanation(self, business_plan: Any, schema_linking: Any, generated_sql: Any) -> str:
        """Generate explanation for complex query results."""
        entities_str = ", ".join(e.entity_name for e in schema_linking.entities)
        metrics_str = ", ".join(m.metric_name for m in schema_linking.metrics)
        dims_str = ", ".join(d.dimension_name for d in schema_linking.dimensions)

        explanation = f"Query analyzed as {business_plan.query_type} on {entities_str}."
        if metrics_str:
            explanation += f" Computed: {metrics_str}."
        if dims_str:
            explanation += f" Grouped by: {dims_str}."
        return explanation

    def _validate_with_retry(self, generated_sql: Any, fallback_table: str):
        try:
            return self.validator.validate(generated_sql)
        except ValueError:
            repaired = self.validator.repair(generated_sql, fallback_table)
            return self.validator.validate(repaired)

    def _apply_scaling_settings(self) -> None:
        self.retriever.max_candidates = self.scaling_settings.retrieval_top_k
        self.ranker.max_candidate_tables = self.scaling_settings.max_candidate_tables
        self.value_index.sample_values_per_table = self.scaling_settings.value_sample_limit
        self.value_index.max_columns_per_table = self.scaling_settings.value_columns_per_table
        self.embedding_index.batch_size = self.scaling_settings.embedding_batch_size
        self.executor.result_cache.ttl_seconds = (
            self.scaling_settings.execution_cache_ttl_seconds
        )
