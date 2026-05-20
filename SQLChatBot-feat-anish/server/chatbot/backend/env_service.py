from __future__ import annotations

from pathlib import Path

from .config import ENV_PATH


class EnvService:
    def __init__(self, env_path: Path | None = None) -> None:
        self.env_path = env_path or ENV_PATH

    def save_key(self, key: str, value: str) -> None:
        key = key.strip()
        existing = {}
        if self.env_path.exists():
            for line in self.env_path.read_text(encoding="utf-8").splitlines():
                if "=" in line:
                    current_key, current_value = line.split("=", 1)
                    existing[current_key.strip()] = current_value
        existing[key] = value
        content = "\n".join(f"{current_key}={current_value}" for current_key, current_value in existing.items())
        self.env_path.write_text(content + "\n", encoding="utf-8")

