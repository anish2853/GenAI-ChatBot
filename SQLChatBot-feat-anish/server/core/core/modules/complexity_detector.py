"""
Complexity detector for routing queries to simple or complex pipeline.

Scores queries based on:
- Multiple entities involved
- Calculations/aggregations
- Time-based conditions
- Comparisons/ratios
- Ranking requirements
- Nested logic
- Business-rule phrases

Returns a score 0.0-10.0:
  < 3.0: simple query
  >= 3.0: complex query
"""

from __future__ import annotations

from dataclasses import dataclass

from .entity_value_extractor import QueryIntent


@dataclass
class ComplexityScore:
    score: float  # 0.0 - 10.0
    is_complex: bool  # score >= 3.0
    reasons: list[str]
    indicators: dict[str, float]


class ComplexityDetector:
    """Detects if a query is simple or complex."""

    # Patterns that indicate complex queries
    MULTI_ENTITY_PATTERNS = {
        "by", "per", "each", "across", "among", "between", "versus", "vs",
    }
    CALCULATION_KEYWORDS = {
        "percentage", "percent", "%", "ratio", "rate", "completion", "usage",
        "entitlement", "balance", "gross", "deduction", "net", "total",
        "average", "sum", "count", "variance", "growth", "change",
    }
    TIME_KEYWORDS = {
        "trend", "over", "during", "since", "before", "after", "when",
        "monthly", "weekly", "daily", "yearly", "annual", "quarterly",
        "last", "past", "previous", "prior", "upcoming", "future",
    }
    COMPARISON_KEYWORDS = {
        "above", "below", "greater", "less", "higher", "lower",
        "best", "worst", "top", "bottom", "highest", "lowest",
        "better", "worse", "compare", "vs", "versus",
    }
    RANKING_KEYWORDS = {
        "top", "bottom", "rank", "ranked", "ranking", "first", "last",
        "leading", "highest", "lowest", "most", "least",
    }
    BUSINESS_RULE_KEYWORDS = {
        "sla", "breach", "pending", "retained", "unreturned", "used",
        "won", "lost", "winning", "variant", "significance", "statistically",
        "delinquent", "overdue", "default", "eligible", "ineligible",
    }
    NESTING_KEYWORDS = {
        "where", "group", "having", "subquery", "cte", "with",
    }

    def detect(self, intent: QueryIntent) -> ComplexityScore:
        """
        Detect complexity of a query.

        Args:
            intent: QueryIntent with tokens from normalized query

        Returns:
            ComplexityScore with score, is_complex flag, and reasons
        """
        score = 0.0
        reasons = []
        indicators = {}

        # Normalize tokens for matching
        tokens_lower = [t.lower() for t in intent.tokens]
        normalized_query = intent.normalized_query.lower()

        # 1. Multiple entities
        entity_score = self._score_multiple_entities(intent, tokens_lower)
        score += entity_score
        indicators["multiple_entities"] = entity_score
        if entity_score > 0:
            reasons.append(f"Multiple entities detected ({entity_score:.1f})")

        # 2. Calculations/aggregations beyond simple count/total
        calc_score = self._score_calculations(tokens_lower, normalized_query)
        score += calc_score
        indicators["calculations"] = calc_score
        if calc_score > 0:
            reasons.append(f"Complex calculations/aggregations ({calc_score:.1f})")

        # 3. Time-series/trend indicators
        time_score = self._score_temporal_logic(tokens_lower, normalized_query)
        score += time_score
        indicators["temporal_logic"] = time_score
        if time_score > 0:
            reasons.append(f"Temporal/trend logic detected ({time_score:.1f})")

        # 4. Comparisons and rankings
        comp_score = self._score_comparisons(tokens_lower, normalized_query)
        score += comp_score
        indicators["comparisons"] = comp_score
        if comp_score > 0:
            reasons.append(f"Comparisons and rankings ({comp_score:.1f})")

        # 5. Business rules
        biz_score = self._score_business_rules(tokens_lower, normalized_query)
        score += biz_score
        indicators["business_rules"] = biz_score
        if biz_score > 0:
            reasons.append(f"Business rule logic ({biz_score:.1f})")

        # 6. Query length (longer often = more complex)
        length_score = self._score_query_length(normalized_query)
        score += length_score
        indicators["query_length"] = length_score
        if length_score > 0:
            reasons.append(f"Query complexity by length ({length_score:.1f})")

        # Cap score at 10.0
        score = min(score, 10.0)

        return ComplexityScore(
            score=score,
            is_complex=score >= 2.5,  # Lower threshold to 2.5 for better sensitivity
            reasons=reasons,
            indicators=indicators,
        )

    def _score_multiple_entities(self, intent: QueryIntent, tokens_lower: list[str]) -> float:
        """Score presence of multiple entities."""
        entity_count = len(intent.entity_tokens)
        if entity_count <= 1:
            return 0.0
        if entity_count == 2:
            return 1.5
        return 2.5

    def _score_calculations(self, tokens_lower: list[str], normalized_query: str) -> float:
        """Score presence of calculations/aggregations."""
        score = 0.0

        # Check for calculation keywords
        calc_hits = sum(1 for token in tokens_lower if token in self.CALCULATION_KEYWORDS)
        if calc_hits > 0:
            score += min(calc_hits * 0.5, 2.0)

        # Check for ratio/percentage/completion patterns
        if any(p in normalized_query for p in ["%", "percentage", "completion rate", "usage %"]):
            score += 1.0

        return score

    def _score_temporal_logic(self, tokens_lower: list[str], normalized_query: str) -> float:
        """Score presence of temporal/trend logic."""
        score = 0.0
        time_hits = sum(1 for token in tokens_lower if token in self.TIME_KEYWORDS)
        if time_hits > 0:
            score += min(time_hits * 0.5, 2.0)
        return score

    def _score_comparisons(self, tokens_lower: list[str], normalized_query: str) -> float:
        """Score presence of comparisons and ranking."""
        score = 0.0
        comp_hits = sum(1 for token in tokens_lower if token in self.COMPARISON_KEYWORDS)
        rank_hits = sum(1 for token in tokens_lower if token in self.RANKING_KEYWORDS)
        if comp_hits > 0:
            score += min(comp_hits * 0.4, 1.5)
        if rank_hits > 0:
            score += min(rank_hits * 0.5, 1.5)
        return score

    def _score_business_rules(self, tokens_lower: list[str], normalized_query: str) -> float:
        """Score presence of business rule keywords."""
        score = 0.0
        biz_hits = sum(1 for token in tokens_lower if token in self.BUSINESS_RULE_KEYWORDS)
        if biz_hits > 0:
            score += min(biz_hits * 0.6, 2.0)
        return score

    def _score_query_length(self, normalized_query: str) -> float:
        """Score query by length."""
        query_len = len(normalized_query.split())
        if query_len < 5:
            return 0.0
        if query_len < 10:
            return 0.3
        if query_len < 20:
            return 0.5
        return 1.0
