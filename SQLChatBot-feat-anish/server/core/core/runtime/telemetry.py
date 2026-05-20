from __future__ import annotations

from dataclasses import dataclass, field
from time import perf_counter
from typing import Dict


@dataclass
class QueryTelemetry:
    durations_ms: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    def record_duration(self, name: str, started_at: float) -> None:
        self.durations_ms[name] = round((perf_counter() - started_at) * 1000, 2)

    def set_metadata(self, name: str, value: object) -> None:
        self.metadata[name] = value

