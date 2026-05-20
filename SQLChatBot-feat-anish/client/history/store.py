from __future__ import annotations

from shared.models.api import ChatMessage


class ClientHistoryStore:
    def __init__(self) -> None:
        self._placeholder_for_indexeddb = {
            "drafts": [],
            "recent_prompts": [],
            "smart_compose_memory": [],
        }

    def append_message(self, messages: list[ChatMessage], message: ChatMessage) -> list[ChatMessage]:
        return [*messages, message]
