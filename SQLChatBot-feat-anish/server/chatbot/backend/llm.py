from __future__ import annotations

import json
from typing import Any, Dict, List

import requests

from .config import LLMConfig, load_groq_model_default
from .env_service import EnvService


class GroqLLMService:
    def __init__(self, env_service: EnvService | None = None) -> None:
        self.env_service = env_service or EnvService()
        self.api_key = ""
        self.model = load_groq_model_default()

    def configure(self, api_key: str, model: str) -> None:
        self.api_key = api_key.strip()
        self.model = model.strip()
        if self.api_key:
            self.env_service.save_key("GROQ_API_KEY", self.api_key)
        # persist chosen model as well
        if self.model:
            self.env_service.save_key("GROQ_MODEL", self.model)

    def is_configured(self) -> bool:
        return bool(self.api_key)

    def extract_query_intent(self, query: str) -> Dict[str, Any]:
        if not self.api_key:
            return self._fallback_extract(query)
        prompt = (
            "Extract JSON with keys entities, values, intent from this user question. "
            "Return only JSON.\n"
            f"Question: {query}"
        )
        try:
            content = self._chat(prompt)
            parsed = json.loads(content)
            return {
                "entities": parsed.get("entities", []),
                "values": parsed.get("values", []),
                "intent": parsed.get("intent", "select"),
            }
        except Exception:
            return self._fallback_extract(query)

    def generate_sql(
        self,
        query: str,
        candidate_tables: List[str],
        schema_summary: Dict[str, str],
        join_context: List[str],
    ) -> str:
        if not self.api_key:
            return ""
        prompt = (
            "You are a MySQL SQL generator. Use only the provided tables. "
            "Return only SQL.\n"
            f"Question: {query}\n"
            f"Candidate tables: {candidate_tables}\n"
            f"Schema: {schema_summary}\n"
            f"Join context: {join_context}\n"
        )
        try:
            return self._chat(prompt).strip()
        except Exception:
            return ""

    def explain(self, query: str, sql: str, result_preview: List[List[Any]]) -> str:
        if not self.api_key:
            return f"Executed SQL for: {query}"
        prompt = (
            "Explain this SQL result in 1-2 short sentences.\n"
            f"Question: {query}\nSQL: {sql}\nRows: {result_preview[:3]}"
        )
        try:
            return self._chat(prompt).strip()
        except Exception:
            return f"Executed SQL for: {query}"

    def _chat(self, prompt: str) -> str:
        config = LLMConfig(api_key=self.api_key, model=self.model)
        response = requests.post(
            config.base_url,
            headers={
                "Authorization": f"Bearer {config.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": config.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
            timeout=30,
        )
        response.raise_for_status()
        payload = response.json()
        return payload["choices"][0]["message"]["content"]

    def _fallback_extract(self, query: str) -> Dict[str, Any]:
        # Heuristic-only intent extraction when no LLM key is configured.
        # Goal: ignore filler words ("give me", "who", "which", "knows", etc.)
        # and keep only the core entity (table hint) and value tokens (filters).
        stopwords = {
            "show",
            "find",
            "list",
            "get",
            "count",
            "give",
            "me",
            "details",
            "detail",
            "of",
            "for",
            "the",
            "a",
            "an",
            "and",
            "with",
            "all",
            "please",
            "data",
            "who",
            "which",
            "that",
            "those",
            "these",
            "whose",
            "is",
            "are",
            "was",
            "were",
            "do",
            "does",
            "did",
            "has",
            "have",
            "had",
            "know",
            "knows",
            "known",
            "having",
            "want",
            "needs",
            "need",
            "showing",
            "tell",
            "tellme",
            # Sorting/quantity hints: handled elsewhere, not as filter values.
            "top",
            "latest",
            "recent",
            "newest",
            "oldest",
            "first",
            "last",
            # Domain fillers that often appear before entities.
            "job",
            "jobs",
        }
        tokens = [token.strip(" ?,.()[]{}\"'").lower() for token in query.split() if token.strip()]

        # Common bigram normalization.
        merged_tokens: List[str] = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and tokens[i] == "java" and tokens[i + 1] == "script":
                merged_tokens.append("javascript")
                i += 2
                continue
            merged_tokens.append(tokens[i])
            i += 1

        content_tokens = [token for token in merged_tokens if token and token not in stopwords]
        entity_markers = {
            "employee",
            "employees",
            "customer",
            "customers",
            "order",
            "orders",
            "subscription",
            "subscriptions",
            "user",
            "users",
            "asset",
            "assets",
            "application",
            "applications",
            "bank",
            "account",
            "accounts",
            "campaign",
            "campaigns",
            "receivable",
            "receivables",
            "test",
            "tests",
        }
        entities = [token for token in content_tokens if token in entity_markers or token.endswith("s")]
        values = [token for token in content_tokens if token not in entities]
        intent = "select"
        if any(token in merged_tokens for token in ("count", "total", "how", "many")):
            intent = "count"
        return {"entities": entities[:6], "values": values[:10], "intent": intent}

