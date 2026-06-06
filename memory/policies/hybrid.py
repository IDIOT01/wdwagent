from __future__ import annotations

import time
from memory.base import MemoryEntry


class HybridPolicy:
    """混合策略：score = α×recency + β×importance + γ×frequency

    综合考虑时间衰减、重要性和访问频率，类似 Generative Agents 的评分函数。
    """

    def __init__(
        self,
        recency_weight: float = 0.4,
        importance_weight: float = 0.35,
        frequency_weight: float = 0.25,
        recency_decay: float = 0.995,
    ):
        self.alpha = recency_weight
        self.beta = importance_weight
        self.gamma = frequency_weight
        self.decay = recency_decay

    def select_victim(self, entries: list[MemoryEntry]) -> MemoryEntry:
        return min(entries, key=lambda e: self.score(e))

    def score(self, entry: MemoryEntry) -> float:
        recency = self._recency_score(entry)
        importance = entry.importance
        frequency = self._frequency_score(entry)
        return self.alpha * recency + self.beta * importance + self.gamma * frequency

    def _recency_score(self, entry: MemoryEntry) -> float:
        """指数衰减：距最后访问时间越久，分数越低。"""
        seconds_since_access = time.time() - entry.last_access.timestamp()
        hours_since_access = seconds_since_access / 3600
        return self.decay ** hours_since_access

    def _frequency_score(self, entry: MemoryEntry) -> float:
        """对数频率：避免高频访问条目的分数无限增长。"""
        import math
        return math.log1p(entry.access_count) / math.log1p(100)

    def rank(self, entries: list[MemoryEntry]) -> list[MemoryEntry]:
        """按保留优先级排序（高→低），第一个最该保留，最后一个最该驱逐。"""
        return sorted(entries, key=lambda e: self.score(e), reverse=True)
