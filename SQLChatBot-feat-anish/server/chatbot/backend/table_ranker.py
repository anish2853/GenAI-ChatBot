class TableRanker:
    def __init__(self, value_index):
        self.value_index = value_index

    def score(self, table, query_entities, query_values):
        score = 0
        # Value match (highest priority)
        for v in query_values:
            if any(item['table'] == table and item['value'] == v for item in self.value_index.get_index()):
                score += 10
        # Entity match
        if table in query_entities:
            score += 5
        # Penalty for log/history/audit tables
        if any(x in table.lower() for x in ['log', 'history', 'audit']):
            score -= 5
        return score

    def rank(self, candidate_tables, query_entities, query_values):
        ranked = [(t, self.score(t, query_entities, query_values)) for t, _ in candidate_tables]
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked
