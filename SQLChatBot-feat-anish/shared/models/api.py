from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class DatabaseConnectRequest(BaseModel):
    host: str
    port: int
    username: str
    password: str
    database: str | None = None


class LLMConfigRequest(BaseModel):
    api_key: str
    model: str


class QueryRequest(BaseModel):
    message: str
    conversation_id: str | None = None
    user_id: str | None = None


class LoginRequest(BaseModel):
    username: str = "anonymous"
    password: str = ""


class LogoutRequest(BaseModel):
    session_id: str | None = None


class NewChatRequest(BaseModel):
    user_id: str | None = None


class HistoryListRequest(BaseModel):
    user_id: str | None = None


class ChatMessage(BaseModel):
    role: str
    message: str
    sql: str = ""
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class HistoryConversationResponse(BaseModel):
    conversation_id: str
    title: str
    created_at: str
    updated_at: str
    user_id: str | None = None


class IndexStatusData(BaseModel):
    total_tables: int = 0
    indexed_tables: int = 0
    rows_indexed: int = 0
    last_updated: str = "Never"
    connected: bool = False
    table_overview: list[dict[str, Any]] = Field(default_factory=list)

    @classmethod
    def from_backend(
        cls,
        status: Any,
        *,
        connected: bool,
        table_overview: list[dict[str, Any]],
    ) -> "IndexStatusData":
        return cls(
            total_tables=status.total_tables,
            indexed_tables=status.indexed_tables,
            rows_indexed=status.rows_indexed,
            last_updated=status.last_updated,
            connected=connected,
            table_overview=table_overview,
        )


class DatabaseConnectResponse(BaseModel):
    success: bool
    connected: bool
    database: str
    tables: int
    index_status: IndexStatusData


class LLMConfigResponse(BaseModel):
    success: bool
    configured: bool
    model: str


class QueryResponse(BaseModel):
    success: bool
    conversation_id: str
    message: str
    sql: str
    columns: list[str] = Field(default_factory=list)
    rows: list[list[Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    suggestions: list[str] = Field(default_factory=list)
    execution_time: float = 0


class IndexStatusResponse(IndexStatusData):
    pass


class IndexRebuildResponse(IndexStatusData):
    pass


class LoginResponse(BaseModel):
    success: bool
    user_id: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class LogoutResponse(BaseModel):
    success: bool
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class HistoryListResponse(BaseModel):
    success: bool
    conversations: list[HistoryConversationResponse] = Field(default_factory=list)


class NewChatResponse(BaseModel):
    success: bool
    conversation_id: str
    message: str
