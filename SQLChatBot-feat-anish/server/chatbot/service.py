from __future__ import annotations

from server.chatbot.backend import ChatbotBackend
from shared.models.api import (
    DatabaseConnectRequest,
    DatabaseConnectResponse,
    IndexRebuildResponse,
    IndexStatusData,
    IndexStatusResponse,
    LLMConfigRequest,
    LLMConfigResponse,
    QueryRequest,
    QueryResponse,
)


class ChatbotService:
    def __init__(self) -> None:
        self.backend = ChatbotBackend()

    def connect_database(self, request: DatabaseConnectRequest) -> DatabaseConnectResponse:
        result = self.backend.connect_database(
            host=request.host,
            port=request.port,
            username=request.username,
            password=request.password,
            database=request.database,
        )
        return DatabaseConnectResponse(
            success=True,
            connected=result["connected"],
            database=result.get("database", ""),
            tables=result.get("tables", 0),
            index_status=IndexStatusData.from_backend(
                result["index_status"],
                connected=self.backend.is_connected(),
                table_overview=self.backend.get_table_overview(limit=30),
            ),
        )

    def configure_llm(self, request: LLMConfigRequest) -> LLMConfigResponse:
        result = self.backend.configure_llm(request.api_key, request.model)
        return LLMConfigResponse(success=True, configured=result["configured"], model=result["model"])

    def get_index_status(self) -> IndexStatusResponse:
        status = self.backend.get_index_status()
        return IndexStatusResponse(
            **IndexStatusData.from_backend(
                status,
                connected=self.backend.is_connected(),
                table_overview=self.backend.get_table_overview(limit=30) if self.backend.is_connected() else [],
            ).model_dump()
        )

    def rebuild_index(self) -> IndexRebuildResponse:
        status = self.backend.build_indices()
        return IndexRebuildResponse(
            **IndexStatusData.from_backend(
                status,
                connected=self.backend.is_connected(),
                table_overview=self.backend.get_table_overview(limit=30),
            ).model_dump()
        )

    def run_query(self, request: QueryRequest) -> QueryResponse:
        response = self.backend.run_query(request.message)
        execution_time = response.debug.get("total_ms", 0)
        return QueryResponse(
            success=True,
            conversation_id=request.conversation_id or "",
            message=response.explanation,
            sql=response.sql,
            columns=response.columns,
            rows=response.data,
            metadata={"debug": response.debug},
            suggestions=[],
            execution_time=execution_time,
        )
