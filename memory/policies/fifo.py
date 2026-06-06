from __future__ import annotations

from memory.base import MemoryEntry


class FIFOPolicy:
    """先进先出：最早创建的条目最先被驱逐。"""

    def select_victim(self, entries: list[MemoryEntry]) -> MemoryEntry:
        return min(entries, key=lambda e: e.timestamp)

    def score(self, entry: MemoryEntry) -> float:
        """返回保留优先级（越高越不会被驱逐）。FIFO 下就是创建时间越晚越高。"""
        return entry.timestamp.timestamp()
