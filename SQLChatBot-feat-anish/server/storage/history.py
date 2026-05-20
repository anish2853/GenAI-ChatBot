from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from uuid import uuid4

from shared.models.api import (
    ChatMessage,
    HistoryConversationResponse,
    QueryRequest,
    QueryResponse,
)


class HistoryService:
    """
    In-memory boundary for future SQLite/Postgres history persistence.
    Prepares the API contract without coupling UI session state to server internals.
    """

    def __init__(self) -> None:
        self._conversations: dict[str, HistoryConversationResponse] = {}
        self._messages: dict[str, list[ChatMessage]] = defaultdict(list)
        self._latest_response: dict[str, QueryResponse] = {}

    def new_chat(self, user_id: str | None) -> HistoryConversationResponse:
        conversation_id = str(uuid4())
        conversation = HistoryConversationResponse(
            conversation_id=conversation_id,
            title="New chat",
            created_at=self._now(),
            updated_at=self._now(),
            user_id=user_id,
        )
        self._conversations[conversation_id] = conversation
        return conversation

    def record_query(self, request: QueryRequest, response: QueryResponse) -> None:
        conversation_id = request.conversation_id or self.new_chat(None).conversation_id
        if conversation_id not in self._conversations:
            self._conversations[conversation_id] = HistoryConversationResponse(
                conversation_id=conversation_id,
                title=request.message[:80],
                created_at=self._now(),
                updated_at=self._now(),
                user_id=None,
            )
        self._conversations[conversation_id].updated_at = self._now()
        if self._conversations[conversation_id].title == "New chat":
            self._conversations[conversation_id].title = request.message[:80]
        self._messages[conversation_id].append(ChatMessage(role="user", message=request.message))
        self._messages[conversation_id].append(
            ChatMessage(
                role="assistant",
                message=response.message,
                sql=response.sql,
                columns=response.columns,
                rows=response.rows,
                metadata=response.metadata,
            )
        )
        self._latest_response[conversation_id] = response.model_copy(
            update={"conversation_id": conversation_id}
        )

    def list_conversations(self, user_id: str | None) -> list[HistoryConversationResponse]:
        conversations = list(self._conversations.values())
        if user_id is not None:
            conversations = [item for item in conversations if item.user_id == user_id]
        return sorted(conversations, key=lambda item: item.updated_at, reverse=True)

    def get_conversation(self, conversation_id: str) -> QueryResponse | None:
        return self._latest_response.get(conversation_id)

    def _now(self) -> str:
        return datetime.now(timezone.utc).isoformat()
