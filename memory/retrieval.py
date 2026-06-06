from __future__ import annotations

from dataclasses import dataclass, field
from memory.base import MemoryEntry, MemoryLevel
from memory.l1_working import WorkingMemory
from memory.l2_episodic import EpisodicMemory
from memory.l3_archival import ArchivalMemory


@dataclass
class RetrievalResult:
    entries: list[MemoryEntry] = field(default_factory=list)
    hit_level: MemoryLevel | None = None
    levels_searched: int = 0
    hit: bool = False


class CascadeRetriever:
    """级联检索：L1 → L2 → L3，逐级降级直到找到结果。

    类似 CPU 缓存的查找路径：L1 cache miss → L2 cache → L3 cache → main memory。
    """

    def __init__(
        self,
        l1: WorkingMemory,
        l2: EpisodicMemory,
        l3: ArchivalMemory,
        top_k: int = 5,
    ):
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.top_k = top_k

        self._hit_counts = {MemoryLevel.L1_WORKING: 0, MemoryLevel.L2_EPISODIC: 0, MemoryLevel.L3_ARCHIVAL: 0}
        self._miss_count = 0
        self._total_queries = 0

    def search(self, query: str) -> RetrievalResult:
        """级联搜索：先查 L1，miss 再查 L2，再 miss 查 L3。"""
        self._total_queries += 1
        result = RetrievalResult()

        # L1: 精确键匹配（O(1)）
        l1_results = self._search_l1(query)
        result.levels_searched += 1
        if l1_results:
            result.entries = l1_results
            result.hit_level = MemoryLevel.L1_WORKING
            result.hit = True
            self._hit_counts[MemoryLevel.L1_WORKING] += 1
            return result

        # L2: 关键词搜索
        l2_results = self.l2.search_by_keyword(query, limit=self.top_k)
        result.levels_searched += 1
        if l2_results:
            result.entries = l2_results
            result.hit_level = MemoryLevel.L2_EPISODIC
            result.hit = True
            self._hit_counts[MemoryLevel.L2_EPISODIC] += 1
            return result

        # L3: 语义向量检索
        l3_results = self.l3.search(query, top_k=self.top_k)
        result.levels_searched += 1
        if l3_results:
            result.entries = l3_results
            result.hit_level = MemoryLevel.L3_ARCHIVAL
            result.hit = True
            self._hit_counts[MemoryLevel.L3_ARCHIVAL] += 1
            return result

        self._miss_count += 1
        return result

    def _search_l1(self, query: str) -> list[MemoryEntry]:
        """L1 搜索：检查关键词是否匹配任何 working memory key 或内容。"""
        results = []
        query_lower = query.lower()
        for key in self.l1.keys():
            entry = self.l1.get(key)
            if entry and (query_lower in key.lower() or query_lower in entry.content.lower()):
                results.append(entry)
        return results

    @property
    def hit_rates(self) -> dict[str, float]:
        if self._total_queries == 0:
            return {"l1": 0.0, "l2": 0.0, "l3": 0.0, "miss": 0.0}
        total = self._total_queries
        return {
            "l1": self._hit_counts[MemoryLevel.L1_WORKING] / total,
            "l2": self._hit_counts[MemoryLevel.L2_EPISODIC] / total,
            "l3": self._hit_counts[MemoryLevel.L3_ARCHIVAL] / total,
            "miss": self._miss_count / total,
        }

    @property
    def total_queries(self) -> int:
        return self._total_queries

    def reset_stats(self) -> None:
        self._hit_counts = {level: 0 for level in MemoryLevel}
        self._miss_count = 0
        self._total_queries = 0
