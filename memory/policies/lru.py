from __future__ import annotations

from memory.base import MemoryEntry


class LRUPolicy:
    """最近最少使用：最长时间未被访问的条目最先被驱逐。"""

    def select_victim(self, entries: list[MemoryEntry]) -> MemoryEntry:
        return min(entries, key=lambda e: e.last_access)

    def score(self, entry: MemoryEntry) -> float:
        """返回保留优先级。LRU 下最近访问越晚越高。"""
        return entry.last_access.timestamp()
