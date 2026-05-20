from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict


@dataclass
class ScalingSettings:
    retrieval_top_k: int = 25
    max_candidate_tables: int = 5
    value_sample_limit: int = 50
    value_columns_per_table: int = 2
    embedding_batch_size: int = 128
    query_cache_ttl_seconds: int = 300
    execution_cache_ttl_seconds: int = 120
    max_sql_limit: int = 100


def build_scaling_report(settings: ScalingSettings) -> Dict[str, Any]:
    return {
        "bottlenecks": {
            "retrieval_latency": "bounded using top-k pruning, cache, and parallel retrieval channels",
            "embedding_search": "bounded using batched index build and top-k vector scan",
            "sql_execution": "bounded using result cache, limited rows, and safe fallback SQL",
            "value_indexing": "bounded using sampled values instead of full scans",
        },
        "scaling_architecture": {
            "caching": [
                "query result cache",
                "retrieval cache",
                "execution result cache",
            ],
            "parallelism": [
                "bm25 retrieval",
                "dense retrieval",
                "value lookup",
            ],
            "bounded_work": [
                f"retrieval top-k={settings.retrieval_top_k}",
                f"candidate tables<={settings.max_candidate_tables}",
                f"value samples/table<={settings.value_sample_limit}",
                f"embedding batch size={settings.embedding_batch_size}",
            ],
        },
        "optimization_plan": {
            "immediate": [
                "reuse previous query results",
                "limit candidate tables before join resolution",
                "sample values instead of full table scans",
            ],
            "next_stage": [
                "replace placeholder dense search with FAISS",
                "move index building to background jobs",
                "add async database execution",
                "add retry and fallback SQL generation",
            ],
        },
        "settings": asdict(settings),
    }

