from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv


ROOT_DIR = Path(__file__).resolve().parents[3]
ENV_PATH = ROOT_DIR / ".env"
load_dotenv(ENV_PATH)


@dataclass
class DatabaseConfig:
    host: str
    port: int
    username: str
    password: str
    database: str | None = None

    @property
    def sqlalchemy_uri(self) -> str:
        database_suffix = f"/{self.database}" if self.database else ""
        safe_username = quote_plus(self.username)
        safe_password = quote_plus(self.password)
        return (
            f"mysql+mysqlconnector://{safe_username}:{safe_password}"
            f"@{self.host}:{self.port}{database_suffix}"
        )


@dataclass
class LLMConfig:
    api_key: str
    model: str
    base_url: str = "https://api.groq.com/openai/v1/chat/completions"


def load_groq_api_key() -> str:
    return os.getenv("GROQ_API_KEY", "")


def get_groq_models() -> list[str]:
    models_str = os.getenv(
        "GROQ_MODELS",
        "llama3-70b-8192,llama3-8b-8192,mixtral-8x7b-32768,gemma2-9b-it",
    )
    return [m.strip() for m in models_str.split(",") if m.strip()]


def load_groq_model_default() -> str:
    return os.getenv("GROQ_MODEL", get_groq_models()[0])
