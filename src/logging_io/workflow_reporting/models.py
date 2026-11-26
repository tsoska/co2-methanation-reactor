from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class WorkflowEvent:
    timestamp: str
    level: str
    event_type: str
    section_depth: int
    message: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class WorkflowArtifact:
    name: str
    path: str
    category: str
    description: str = ""

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


__all__ = ["WorkflowArtifact", "WorkflowEvent"]
