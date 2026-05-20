import pandas as pd
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

class SchemaIndex:
    """Data store for table/column names (BM25)."""
    def __init__(self, table_names):
        self.table_names = table_names
        tokenized_tables = [name.replace('_', ' ').split() for name in table_names]
        self.bm25 = BM25Okapi(tokenized_tables)

    def get_scores(self, query):
        return self.bm25.get_scores(query.split())

class EmbeddingIndex:
    """Data store for semantic vectors (FAISS)."""
    def __init__(self, table_names, model):
        self.table_names = table_names
        self.model = model
        embeddings = model.encode(table_names)
        self.index = faiss.IndexFlatL2(embeddings.shape[1])
        self.index.add(np.array(embeddings).astype('float32'))

    def search(self, query, top_k):
        query_embedding = self.model.encode([query])
        distances, indices = self.index.search(np.array(query_embedding).astype('float32'), top_k)
        return distances[0], indices[0]

class ValueIndex:
    """Data store for actual data values from MySQL."""
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.value_map = {}

    def build(self, tables_info, limit=50):
        for table, columns in tables_info.items():
            for col in columns:
                try:
                    sql = f"SELECT DISTINCT `{col['name']}` FROM `{table}` LIMIT {limit}"
                    rows = self.db_manager.execute_query(sql)
                    for r in rows:
                        val = str(list(r.values())[0]).lower()
                        if val not in self.value_map: self.value_map[val] = []
                        self.value_map[val].append({"table": table, "column": col['name']})
                except: continue

class TableRankingEngine:
    """Calculates fusion scores and ranks candidate tables."""
    def rank(self, bm25_scores, dense_scores, table_names, analysis, value_hits, top_k=5):
        # 1. Normalize primary scores
        bm25_norm = (bm25_scores - np.min(bm25_scores)) / (np.max(bm25_scores) - np.min(bm25_scores) + 1e-9)
        
        final_scores = []
        entities = set(analysis.get('entities', []))
        
        for i, name in enumerate(table_names):
            # Base score: 40% BM25 + 60% Dense
            score = (bm25_norm[i] * 0.4) + (dense_scores[i] * 0.6)
            
            # 2. Value Match Boost (+0.5 per hit)
            if name in value_hits:
                score += 0.5
                
            # 3. Entity Match Boost (+0.3 per entity found in table/column names)
            # (Simplified check: if entity keyword is in table name)
            for entity in entities:
                if entity.lower() in name.lower():
                    score += 0.3
            
            # 4. Penalties (-0.5 for log/history/backup tables)
            penalties = ["log", "history", "audit", "backup", "temp", "tmp"]
            if any(p in name.lower() for p in penalties):
                score -= 0.5
                
            final_scores.append((name, score))
            
        return sorted(final_scores, key=lambda x: x[1], reverse=True)[:top_k]

class HybridRetrievalEngine:
    """Orchestrates retrieval across multiple indices."""
    def __init__(self, db_manager, schema):
        self.table_names = list(schema.keys())
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        
        self.schema_index = SchemaIndex(self.table_names)
        self.embedding_index = EmbeddingIndex(self.table_names, self.model)
        self.value_index = ValueIndex(db_manager)
        self.ranker = TableRankingEngine()

    def retrieve(self, analysis, top_k=5):
        query = analysis.get('normalized_query', '')
        values = analysis.get('values', [])
        
        # 1. Value Index Lookup
        value_hits = set()
        for v in values:
            hits = self.value_index.find_value(v)
            for h in hits:
                value_hits.add(h['table'])
        
        # 2. BM25 & Dense
        bm25_scores = self.schema_index.get_scores(query)
        distances, indices = self.embedding_index.search(query, len(self.table_names))
        
        dense_scores = np.zeros(len(self.table_names))
        max_dist = np.max(distances) + 1e-9
        for i, idx in enumerate(indices):
            dense_scores[idx] = 1 - (distances[i] / max_dist)
            
        # 3. Final Ranking
        ranked_tables = self.ranker.rank(bm25_scores, dense_scores, self.table_names, analysis, value_hits, top_k)
        return [t[0] for t in ranked_tables]
