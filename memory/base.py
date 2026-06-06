from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import IntEnum


class MemoryLevel(IntEnum):
    L1_WORKING = 1
    L2_EPISODIC = 2
    L3_ARCHIVAL = 3


@dataclass
class MemoryEntry:
    content: str
    level: MemoryLevel = MemoryLevel.L2_EPISODIC
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    summary: str | None = None
    importance: float = 0.5
    timestamp: datetime = field(default_factory=datetime.now)
    last_access: datetime = field(default_factory=datetime.now)
    access_count: int = 0
    embedding: list[float] | None = None
    metadata: dict = field(default_factory=dict)

    @property
    def display_content(self) -> str:
        return self.summary if self.summary else self.content

    def touch(self) -> None:
        self.last_access = datetime.now()
        self.access_count += 1

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "summary": self.summary,
            "importance": self.importance,
            "timestamp": self.timestamp.isoformat(),
            "last_access": self.last_access.isoformat(),
            "access_count": self.access_count,
            "level": self.level.value,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> MemoryEntry:
        return cls(
            id=data["id"],
            content=data["content"],
            summary=data.get("summary"),
            importance=data.get("importance", 0.5),
            timestamp=datetime.fromisoformat(data["timestamp"]),
            last_access=datetime.fromisoformat(data["last_access"]),
            access_count=data.get("access_count", 0),
            level=MemoryLevel(data.get("level", 2)),
            metadata=data.get("metadata", {}),
        )
