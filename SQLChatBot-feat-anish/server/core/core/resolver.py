import networkx as nx

class SchemaJoinResolver:
    def __init__(self, db_manager):
        self.db_manager = db_manager
        self.inspector = db_manager.inspector
        self.graph = nx.Graph()
        self._build_graph()

    def _build_graph(self):
        """Builds a graph where nodes are tables and edges are FK relationships."""
        tables = self.inspector.get_table_names()
        for table in tables:
            self.graph.add_node(table)
            fks = self.inspector.get_foreign_keys(table)
            for fk in fks:
                self.graph.add_edge(table, fk['referred_table'], 
                                    weight=1, 
                                    constrained_columns=fk['constrained_columns'],
                                    referred_columns=fk['referred_columns'])

    def resolve_joins(self, candidate_tables):
        """
        Uses Steiner Tree approximation (simplified) to find a connected 
        subgraph containing all candidate tables.
        """
        if not candidate_tables:
            return []
        
        if len(candidate_tables) == 1:
            return candidate_tables

        resolved_set = set(candidate_tables)
        
        # Simple pathfinding between all pairs of candidate tables
        for i in range(len(candidate_tables)):
            for j in range(i + 1, len(candidate_tables)):
                try:
                    path = nx.shortest_path(self.graph, candidate_tables[i], candidate_tables[j])
                    resolved_set.update(path)
                except nx.NetworkXNoPath:
                    continue
        
        return list(resolved_set)

    def get_join_context(self, tables):
        """Returns JOIN relationship context for the SQL generator."""
        context = []
        for i in range(len(tables)):
            for j in range(i + 1, len(tables)):
                if self.graph.has_edge(tables[i], tables[j]):
                    edge_data = self.graph.get_edge_data(tables[i], tables[j])
                    context.append(f"Table `{tables[i]}` joins with `{tables[j]}` on {edge_data['constrained_columns']} = {edge_data['referred_columns']}")
        return "\n".join(context)
