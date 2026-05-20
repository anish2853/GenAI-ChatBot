from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Tuple

from ..stores.schema_store import SchemaStore
from ..stores.value_index import ValueIndex
from ..stores.embedding_index import EmbeddingIndex
from .entity_value_extractor import QueryIntent


@dataclass
class RetrievalResults:
    bm25_candidates: List[Tuple[str, float]]
    dense_candidates: List[Tuple[str, float]]
    value_candidates: List[object]


class HybridRetrievalEngine:
    def __init__(
        self,
        schema_store: SchemaStore,
        value_index: ValueIndex,
        embedding_index: EmbeddingIndex,
    ) -> None:
        self.schema_store = schema_store
        self.value_index = value_index
        self.embedding_index = embedding_index
        self.schema_documents: Dict[str, Counter[str]] = {}
        self.max_candidates = 25

    def build(self) -> None:
        self.schema_documents.clear()
        for table in self.schema_store.tables.values():
            tokens: List[str] = [table.name.lower().replace("_", " ")]
            tokens.extend(column.name.lower().replace("_", " ") for column in table.columns)
            tokens.extend(tag.lower() for tag in table.value_tags)
            tokens.extend(table.description.lower().split())
            flattened = " ".join(tokens).split()
            self.schema_documents[table.name] = Counter(flattened)

    def retrieve(self, intent: QueryIntent) -> RetrievalResults:
        with ThreadPoolExecutor(max_workers=3) as executor:
            bm25_future = executor.submit(self._bm25, intent)
            dense_future = executor.submit(
                self.embedding_index.search, intent.tokens, self.max_candidates
            )
            value_future = executor.submit(
                self.value_index.lookup, intent.value_tokens, self.max_candidates
            )
            bm25 = bm25_future.result()
            dense = dense_future.result()
            value_cands = value_future.result()
        return RetrievalResults(
            bm25_candidates=bm25[: self.max_candidates],
            dense_candidates=dense[: self.max_candidates],
            value_candidates=value_cands[: self.max_candidates],
        )

    def _bm25(self, intent: QueryIntent) -> List[Tuple[str, float]]:
        scores: Dict[str, float] = {}
        query_terms = Counter(intent.tokens)
        for table_name, document_terms in self.schema_documents.items():
            score = 0.0
            for term, frequency in query_terms.items():
                if term in document_terms:
                    score += frequency * (1.0 + min(document_terms[term], 3) * 0.5)
            if score > 0:
                scores[table_name] = score
        if not scores:
            scores = {table.name: 0.05 for table in self.schema_store.tables.values()}
        return sorted(scores.items(), key=lambda item: item[1], reverse=True)

