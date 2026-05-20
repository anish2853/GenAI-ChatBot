"""
Business intent extractor for complex queries.

Takes a user query and produces a structured JSON-like plan that interprets
the *business meaning* (not SQL), including:
- Query type (list, aggregate, ranking, trend, etc.)
- Entities (what is being discussed)
- Metrics (what to measure/count)
- Dimensions (what to group/break-down by)
- Filters (business-rule based constraints)
- Temporal logic (date/time conditions)
- Join hints (which entities to link)
- Grouping and ordering preferences
- Limit intent (few/some/all)
- Derived metrics (calculations like rate, percentage, ratio)
- Business rules (SLA, significance, status conditions)
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from typing import Optional

from .entity_value_extractor import QueryIntent


@dataclass
class BusinessIntentPlan:
    """Structured business plan (not SQL)."""

    query_type: str  # 'list', 'aggregate', 'ranking', 'trend', 'comparison', 'analysis'
    subject_entities: list[str]  # What is being queried
    metrics: list[str]  # What to measure (e.g., 'count', 'sum', 'revenue')
    dimensions: list[str]  # What to group by (e.g., 'department', 'month')
    filters: dict[str, str]  # Business filters: {"status": "active", "region": "North"}
    temporal_logic: dict[str, str]  # Time conditions: {"period": "last_30_days", "granularity": "daily"}
    join_hints: list[str]  # Which entities to link (e.g., ['employee', 'department'])
    grouping: dict[str, str]  # Grouping preferences: {"by": "department", "having_min_count": 5}
    ordering: dict[str, str]  # Order preferences: {"by": "revenue", "direction": "desc"}
    limit_intent: str  # 'few' (< 10), 'some' (< 100), 'all' (no limit)
    derived_metrics: list[dict[str, str]]  # Calculated metrics: [{"name": "completion_rate", "formula": "count(completed) / count(total)"}]
    business_rules: list[str]  # Business logic: ['sla_breach', 'retention_status', 'significance_at_95']
    confidence: float  # 0.0 - 1.0
    reasoning: list[str]  # Why we interpreted it this way


class BusinessIntentExtractor:
    """Extracts business intent from queries using LLM + pattern matching."""

    def __init__(self, llm_service=None):
        """
        Initialize extractor.

        Args:
            llm_service: Optional LLM service for semantic analysis (Groq/OpenAI).
                        If None, uses pattern-matching only.
        """
        self.llm_service = llm_service
        self.query_type_keywords = {
            "list": ["list", "show", "display", "find", "get", "which", "what"],
            "aggregate": ["total", "sum", "count", "average", "avg", "how many"],
            "ranking": ["top", "bottom", "rank", "ranked", "best", "worst"],
            "trend": ["trend", "over", "during", "during", "growth", "change"],
            "comparison": ["compare", "versus", "vs", "difference", "better"],
            "analysis": ["analyze", "analysis", "breakdown", "distribution"],
        }

    def extract(self, intent: QueryIntent, schema_summary: str = "") -> BusinessIntentPlan:
        """
        Extract business intent from a query.

        Args:
            intent: QueryIntent from entity_value_extractor
            schema_summary: Optional schema summary for LLM context

        Returns:
            BusinessIntentPlan with structured business logic
        """

        # Try LLM-based extraction first if available
        if self.llm_service and self.llm_service.is_configured():
            try:
                llm_plan = self._extract_via_llm(intent, schema_summary)
                if llm_plan:
                    return llm_plan
            except Exception:
                pass  # Fall through to pattern-matching

        # Pattern-matching fallback
        return self._extract_via_patterns(intent)

    def _extract_via_llm(
        self, intent: QueryIntent, schema_summary: str
    ) -> Optional[BusinessIntentPlan]:
        """Use LLM to extract business intent."""
        prompt = f"""
Analyze this user query and extract the business intent as JSON.

Query: {intent.normalized_query}

Schema summary (table/column names only):
{schema_summary}

Return ONLY valid JSON (no markdown, no explanation) with this structure:
{{
  "query_type": "list|aggregate|ranking|trend|comparison|analysis",
  "subject_entities": ["entity1", "entity2"],
  "metrics": ["metric1", "metric2"],
  "dimensions": ["dim1", "dim2"],
  "filters": {{"status": "active", "region": "North"}},
  "temporal_logic": {{"period": "last_30_days", "granularity": "daily"}},
  "join_hints": ["entity1", "entity2"],
  "grouping": {{"by": "department", "having_min_count": 5}},
  "ordering": {{"by": "revenue", "direction": "desc"}},
  "limit_intent": "few|some|all",
  "derived_metrics": [{{"name": "completion_rate", "formula": "count(complete)/count(total)"}}],
  "business_rules": ["sla_breach", "retention_status"],
  "confidence": 0.85
}}
"""
        try:
            content = self.llm_service._chat(prompt)
            parsed = json.loads(content)
            reasoning = [f"LLM extracted: {parsed.get('query_type', 'unknown')}"]
            return BusinessIntentPlan(
                query_type=parsed.get("query_type", "list"),
                subject_entities=parsed.get("subject_entities", []),
                metrics=parsed.get("metrics", []),
                dimensions=parsed.get("dimensions", []),
                filters=parsed.get("filters", {}),
                temporal_logic=parsed.get("temporal_logic", {}),
                join_hints=parsed.get("join_hints", []),
                grouping=parsed.get("grouping", {}),
                ordering=parsed.get("ordering", {}),
                limit_intent=parsed.get("limit_intent", "few"),
                derived_metrics=parsed.get("derived_metrics", []),
                business_rules=parsed.get("business_rules", []),
                confidence=parsed.get("confidence", 0.8),
                reasoning=reasoning,
            )
        except Exception:
            return None

    def _extract_via_patterns(self, intent: QueryIntent) -> BusinessIntentPlan:
        """Pattern-matching fallback for business intent extraction (FULLY DYNAMIC - NO HARDCODING)."""
        tokens_lower = [t.lower() for t in intent.tokens]
        normalized_lower = intent.normalized_query.lower()

        # Detect query type dynamically from keywords
        query_type = self._detect_query_type(tokens_lower)

        # Extract entities, metrics, dimensions DYNAMICALLY from tokens
        entities = intent.entity_tokens
        metrics = self._extract_metrics(tokens_lower)
        dimensions = self._extract_dimensions(tokens_lower)

        # Extract filters and temporal logic DYNAMICALLY
        filters = self._extract_filters(tokens_lower, normalized_lower)
        temporal = self._extract_temporal(tokens_lower, normalized_lower)

        # Extract derived metrics DYNAMICALLY
        derived = self._extract_derived_metrics(tokens_lower, normalized_lower)

        # Extract business rules DYNAMICALLY
        business_rules = self._extract_business_rules(tokens_lower, normalized_lower)

        # Determine limit intent DYNAMICALLY
        limit_intent = self._determine_limit_intent(intent.limit, tokens_lower)

        reasoning = [
            f"Query type: {query_type}",
            f"Entities: {', '.join(entities)}",
            f"Metrics: {', '.join(metrics) if metrics else 'none'}",
            f"Dimensions: {', '.join(dimensions) if dimensions else 'none'}",
            f"Temporal: {temporal if temporal else 'none'}",
        ]

        return BusinessIntentPlan(
            query_type=query_type,
            subject_entities=entities,
            metrics=metrics,
            dimensions=dimensions,
            filters=filters,
            temporal_logic=temporal,
            join_hints=entities,  # Dynamic: join all extracted entities
            grouping={"by": dimensions} if dimensions else {},
            ordering={"by": metrics[0] if metrics else "relevance", "direction": "desc"},
            limit_intent=limit_intent,
            derived_metrics=derived,
            business_rules=business_rules,
            confidence=0.7,  # Pattern-matching with dynamic detection
            reasoning=reasoning,
        )

    def _detect_query_type(self, tokens_lower: list[str]) -> str:
        """Detect query type from tokens - prioritize specific patterns over generic ones."""
        # Check for percentage/ratio/analysis queries FIRST (highest priority)
        if any(t in tokens_lower for t in ["percentage", "%", "ratio", "rate"]):
            return "analysis"
        
        # Then check other specific query types
        for query_type, keywords in self.query_type_keywords.items():
            if query_type != "list":  # Skip "list" for now
                if any(t in tokens_lower for t in keywords):
                    return query_type
        
        # Default to "list" if no specific pattern matched
        return "list"

    def _extract_metrics(self, tokens_lower: list[str]) -> list[str]:
        """Extract metric keywords (count, sum, average, revenue, etc.)."""
        metric_keywords = {
            "count", "total", "sum", "average", "avg", "revenue", "cost",
            "profit", "sales", "quantity", "amount", "value", "rate",
            "percentage", "ratio", "balance",
        }
        return [t for t in tokens_lower if t in metric_keywords]

    def _extract_dimensions(self, tokens_lower: list[str]) -> list[str]:
        """Extract dimension keywords (department, region, date, status, etc.)."""
        dimension_keywords = {
            "department", "region", "date", "month", "year", "week", "day",
            "status", "category", "type", "group", "team", "level",
        }
        return [t for t in tokens_lower if t in dimension_keywords]

    def _extract_filters(self, tokens_lower: list[str], normalized_lower: str) -> dict[str, str]:
        """Extract business filter conditions."""
        filters = {}
        status_values = {"active", "inactive", "pending", "completed", "approved", "rejected"}
        for status in status_values:
            if status in tokens_lower:
                filters["status"] = status
        return filters

    def _extract_temporal(self, tokens_lower: list[str], normalized_lower: str) -> dict[str, str]:
        """Extract temporal logic (date ranges, periods, granularity)."""
        temporal = {}
        if any(t in tokens_lower for t in ["last", "past", "previous"]):
            temporal["period"] = "recent"
        if any(t in tokens_lower for t in ["daily", "day"]):
            temporal["granularity"] = "daily"
        if any(t in tokens_lower for t in ["monthly", "month"]):
            temporal["granularity"] = "monthly"
        return temporal

    def _extract_derived_metrics(
        self, tokens_lower: list[str], normalized_lower: str
    ) -> list[dict[str, str]]:
        """Extract derived metrics (calculations like rate, percentage, ratio)."""
        derived = []
        if "completion" in normalized_lower and any(t in tokens_lower for t in ["rate", "percentage", "%"]):
            derived.append({"name": "completion_rate", "formula": "count(completed) / count(total)"})
        if "conversion" in normalized_lower and any(t in tokens_lower for t in ["rate", "percentage", "%"]):
            derived.append({"name": "conversion_rate", "formula": "count(converted) / count(total)"})
        return derived

    def _extract_business_rules(self, tokens_lower: list[str], normalized_lower: str) -> list[str]:
        """Extract business rules."""
        rules = []
        business_keywords = {
            "sla": "sla_breach",
            "breach": "sla_breach",
            "pending": "pending_status",
            "retained": "retention_status",
            "unreturned": "unreturned_items",
            "significance": "significance_test",
        }
        for keyword, rule in business_keywords.items():
            if keyword in normalized_lower:
                rules.append(rule)
        return rules

    def _determine_limit_intent(self, limit: int, tokens_lower: list[str]) -> str:
        """Determine limit intent: few, some, or all."""
        if any(t in tokens_lower for t in ["all", "every"]):
            return "all"
        if any(t in tokens_lower for t in ["few", "several", "some"]):
            return "few"
        if limit >= 50:
            return "some"
        return "few"

    def to_dict(self, plan: BusinessIntentPlan) -> dict:
        """Convert plan to dictionary."""
        return asdict(plan)

    def to_json(self, plan: BusinessIntentPlan) -> str:
        """Convert plan to JSON string."""
        return json.dumps(asdict(plan), indent=2)
