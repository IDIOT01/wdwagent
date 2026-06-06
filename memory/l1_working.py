from __future__ import annotations

from memory.base import MemoryEntry, MemoryLevel


class WorkingMemory:
    """L1: 工作记忆 — 始终在 context window 中，存储关键事实的 KV 对。"""

    def __init__(self, max_tokens: int = 2000, max_entries: int = 20):
        self.max_tokens = max_tokens
        self.max_entries = max_entries
        self._entries: dict[str, MemoryEntry] = {}

    def add(self, key: str, content: str, importance: float = 0.7) -> MemoryEntry | None:
        entry = MemoryEntry(
            content=content,
            level=MemoryLevel.L1_WORKING,
            importance=importance,
            metadata={"key": key},
        )

        evicted = None
        if len(self._entries) >= self.max_entries:
            evicted = self._evict_one()

        self._entries[key] = entry
        return evicted

    def get(self, key: str) -> MemoryEntry | None:
        entry = self._entries.get(key)
        if entry:
            entry.touch()
        return entry

    def update(self, key: str, content: str) -> bool:
        if key not in self._entries:
            return False
        self._entries[key].content = content
        self._entries[key].touch()
        return True

    def remove(self, key: str) -> MemoryEntry | None:
        return self._entries.pop(key, None)

    def _evict_one(self) -> MemoryEntry:
        """驱逐重要性最低的条目，返回被驱逐的条目（用于降级到 L2）。"""
        min_key = min(self._entries, key=lambda k: self._entries[k].importance)
        return self._entries.pop(min_key)

    def render(self) -> str:
        """渲染为可注入 prompt 的字符串。"""
        if not self._entries:
            return "[工作记忆为空]"
        lines = []
        for key, entry in self._entries.items():
            lines.append(f"- {key}: {entry.content}")
        return "## 工作记忆\n" + "\n".join(lines)

    @property
    def size(self) -> int:
        return len(self._entries)

    @property
    def entries(self) -> list[MemoryEntry]:
        return list(self._entries.values())

    def keys(self) -> list[str]:
        return list(self._entries.keys())
