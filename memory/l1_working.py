from __future__ import annotations

from memory.base import MemoryEntry, MemoryLevel


class WorkingMemory:
    """L1: 工作记忆 — 始终在 context window 中，存储关键事实的 KV 对。"""

    def __init__(self, max_tokens: int = 2000, max_entries: int = 20):
        self.max_tokens = max_tokens
        self.max_entries = max_entries
        self._entries: dict[str, MemoryEntry] = {}

    def add(self, key: str, content: str, importance: float = 0.7) -> MemoryEntry | None:
        # 去重：如果已有条目包含相同核心内容，合并而非新增
        dup_key = self._find_duplicate(key, content)
        if dup_key:
            existing = self._entries[dup_key]
            if len(content) > len(existing.content):
                existing.content = content
            existing.importance = max(existing.importance, importance)
            existing.touch()
            return None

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

    def _find_duplicate(self, key: str, content: str) -> str | None:
        """检查是否有语义重复的条目。返回重复条目的 key，无则返回 None。"""
        if key in self._entries:
            return key
        content_lower = content.lower()
        for k, entry in self._entries.items():
            existing_lower = entry.content.lower()
            # 新内容是已有内容的子集，或已有内容是新内容的子集
            if content_lower in existing_lower or existing_lower in content_lower:
                return k
        return None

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
