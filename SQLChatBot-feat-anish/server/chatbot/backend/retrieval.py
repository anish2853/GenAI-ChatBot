from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

class HybridRetriever:
    def __init__(self, schema_loader, value_index):
        self.schema_loader = schema_loader
        self.value_index = value_index
        self.table_texts = [t + ' ' + ' '.join(self.schema_loader.get_columns(t)) for t in self.schema_loader.get_tables()]
        self.vectorizer = TfidfVectorizer().fit(self.table_texts)
        self.table_vectors = self.vectorizer.transform(self.table_texts)

    def retrieve(self, query, top_k=20):
        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.table_vectors).flatten()
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.schema_loader.get_tables()[i], scores[i]) for i in top_indices]
