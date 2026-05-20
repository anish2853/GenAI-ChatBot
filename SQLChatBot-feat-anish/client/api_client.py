from __future__ import annotations

import os
from typing import Any

import requests

from shared.models.api import (
    DatabaseConnectRequest,
    DatabaseConnectResponse,
    HistoryListRequest,
    HistoryListResponse,
    IndexRebuildResponse,
    IndexStatusResponse,
    LLMConfigRequest,
    LLMConfigResponse,
    LoginRequest,
    LoginResponse,
    LogoutRequest,
    LogoutResponse,
    NewChatRequest,
    NewChatResponse,
    QueryRequest,
    QueryResponse,
)


class APIClient:
    def __init__(self, base_url: str | None = None, timeout_seconds: int = 120) -> None:
        self.base_url = (base_url or os.getenv("SQL_CHATBOT_API_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.timeout_seconds = timeout_seconds

    def connect_database(self, request: DatabaseConnectRequest) -> DatabaseConnectResponse:
        payload = self._post("/database/connect", request.model_dump())
        return DatabaseConnectResponse.model_validate(payload)

    def configure_llm(self, request: LLMConfigRequest) -> LLMConfigResponse:
        payload = self._post("/llm/configure", request.model_dump())
        return LLMConfigResponse.model_validate(payload)

    def get_index_status(self) -> IndexStatusResponse:
        payload = self._get("/index/status")
        return IndexStatusResponse.model_validate(payload)

    def rebuild_index(self) -> IndexRebuildResponse:
        payload = self._post("/index/rebuild", {})
        return IndexRebuildResponse.model_validate(payload)

    def run_query(self, request: QueryRequest) -> QueryResponse:
        payload = self._post("/query", request.model_dump())
        return QueryResponse.model_validate(payload)

    def login(self, request: LoginRequest) -> LoginResponse:
        payload = self._post("/login", request.model_dump())
        return LoginResponse.model_validate(payload)

    def logout(self, request: LogoutRequest) -> LogoutResponse:
        payload = self._post("/logout", request.model_dump())
        return LogoutResponse.model_validate(payload)

    def list_history(self, request: HistoryListRequest) -> HistoryListResponse:
        payload = self._post("/history", request.model_dump())
        return HistoryListResponse.model_validate(payload)

    def get_history(self, conversation_id: str) -> QueryResponse:
        payload = self._get(f"/history/{conversation_id}")
        return QueryResponse.model_validate(payload)

    def new_chat(self, request: NewChatRequest) -> NewChatResponse:
        payload = self._post("/new_chat", request.model_dump())
        return NewChatResponse.model_validate(payload)

    def _get(self, path: str) -> dict[str, Any]:
        try:
            response = requests.get(
                f"{self.base_url}{path}",
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise RuntimeError(self._build_error_message(error)) from error
        return response.json()

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        try:
            response = requests.post(
                f"{self.base_url}{path}",
                json=payload,
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as error:
            raise RuntimeError(self._build_error_message(error)) from error
        return response.json()

    def _build_error_message(self, error: requests.RequestException) -> str:
        message = f"API request failed: {error}"
        if error.response is not None:
            try:
                detail = error.response.json()
            except ValueError:
                detail = error.response.text
            message = f"{message}. Response: {detail}"
        return message
