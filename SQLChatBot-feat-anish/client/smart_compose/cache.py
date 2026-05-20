from __future__ import annotations


class SmartComposeCache:
    def __init__(self) -> None:
        self.indexeddb_ready = False

    def snapshot(self) -> dict[str, object]:
        return {
            "indexeddb_ready": self.indexeddb_ready,
            "drafts": [],
            "autocomplete": [],
        }
