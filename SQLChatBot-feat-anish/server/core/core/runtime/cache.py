from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from time import time
from typing import Generic, Hashable, Optional, TypeVar


K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


@dataclass
class CacheEntry(Generic[V]):
    value: V
    expires_at: float


class TTLCache(Generic[K, V]):
    def __init__(self, max_size: int = 128, ttl_seconds: int = 300) -> None:
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[K, CacheEntry[V]] = OrderedDict()

    def get(self, key: K) -> Optional[V]:
        self._purge_expired()
        entry = self._store.get(key)
        if not entry:
            return None
        self._store.move_to_end(key)
        return entry.value

    def set(self, key: K, value: V) -> None:
        self._purge_expired()
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = CacheEntry(
            value=value,
            expires_at=time() + self.ttl_seconds,
        )
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()

    def _purge_expired(self) -> None:
        now = time()
        expired_keys = [
            key for key, entry in self._store.items() if entry.expires_at <= now
        ]
        for key in expired_keys:
            self._store.pop(key, None)

