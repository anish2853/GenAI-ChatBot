from __future__ import annotations

import os


def default_api_base_url() -> str:
    return os.getenv("SQL_CHATBOT_API_URL", "http://127.0.0.1:8000")


def default_groq_models() -> list[str]:
    models = os.getenv(
        "GROQ_MODELS",
        "llama3-70b-8192,llama3-8b-8192,mixtral-8x7b-32768,gemma2-9b-it",
    )
    return [model.strip() for model in models.split(",") if model.strip()]
