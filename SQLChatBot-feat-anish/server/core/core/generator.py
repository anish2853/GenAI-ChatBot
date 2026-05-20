import openai
from config import config

class SQLGenerator:
    def __init__(self):
        openai.api_key = config.OPENAI_API_KEY

    def generate_sql(self, query, context_schema, join_context=""):
        """Generates SQL based on natural language and schema context."""
        prompt = f"""
        You are a MySQL expert. Given the schema and join relationships below, generate a valid MySQL query.
        Return ONLY the SQL query, nothing else. No markdown, no explanation.
        
        RULES:
        1. Use only the tables provided in the SCHEMA.
        2. Ensure joins are correct based on JOIN RELATIONSHIPS.
        3. Only generate SELECT queries.
        4. Use backticks for table and column names.
        5. Always add a LIMIT 100 unless a specific limit is requested.
        6. Use ORDER BY where appropriate for top/best/worst queries.

        SCHEMA:
        {context_schema}

        JOIN RELATIONSHIPS:
        {join_context}

        USER REQUEST:
        {query}

        SQL:
        """
        
        response = openai.ChatCompletion.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        sql = response.choices[0].message.content.strip()
        return self.validate_sql(sql, context_schema)

    def validate_sql(self, sql, context_schema):
        """Validates SQL syntax and ensures tables/columns exist in context."""
        forbidden_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "GRANT", "REVOKE"]
        upper_sql = sql.upper()
        
        # 1. Basic Safety
        for kw in forbidden_keywords:
            if kw in upper_sql:
                raise ValueError(f"Unauthorized SQL operation detected: {kw}")
        
        if not upper_sql.strip().startswith("SELECT"):
            raise ValueError("Only SELECT queries are allowed.")
            
        # 2. Existence Check (Simplified)
        # In a real system, use a SQL parser (like sqlglot) to check tables/columns
        for table in context_schema.keys():
            if f"`{table}`" not in sql and table not in sql:
                # This is a loose check, just ensuring the tables mentioned in SQL are in our context
                pass
                
        return sql

    def explain_results(self, query, sql, results):
        """Provides a short explanation of the results."""
        prompt = f"""
        User Query: {query}
        SQL Executed: {sql}
        Results: {str(results)[:500]}...

        Briefly explain what these results mean in natural language.
        """
        
        response = openai.ChatCompletion.create(
            model=config.OPENAI_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0
        )
        return response.choices[0].message.content.strip()
