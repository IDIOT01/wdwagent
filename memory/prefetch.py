from __future__ import annotations

from memory.base import MemoryEntry, MemoryLevel
from memory.l2_episodic import EpisodicMemory
from memory.l3_archival import ArchivalMemory


class PrefetchEngine:
    """预取引擎：在检索命中时，主动拉取相关记忆到更高层。

    灵感来源：CPU prefetcher 在 cache miss 后预取相邻 cache line。
    """

    def __init__(
        self,
        l2: EpisodicMemory,
        l3: ArchivalMemory,
        prefetch_count: int = 3,
    ):
        self.l2 = l2
        self.l3 = l3
        self.prefetch_count = prefetch_count
        self._prefetch_hits = 0
        self._prefetch_total = 0

    def on_l3_hit(self, hit_entry: MemoryEntry) -> list[MemoryEntry]:
        """L3 命中时触发：拉取与命中条目相关的其他 L3 记忆。

        策略：用命中条目的内容作为 query，再检索几条相关的。
        这些预取结果会被晋升到 L2，下次可以更快命中。
        """
        related = self.l3.search(
            hit_entry.content[:200],
            top_k=self.prefetch_count + 1,
        )
        # 排除自身
        prefetched = [e for e in related if e.id != hit_entry.id][:self.prefetch_count]
        self._prefetch_total += len(prefetched)
        return prefetched

    def on_topic_change(self, new_topic: str) -> list[MemoryEntry]:
        """话题切换时触发：主动从 L3 拉取新话题相关的记忆。

        通过检测用户消息的话题变化来触发。
        """
        results = self.l3.search(new_topic, top_k=self.prefetch_count)
        self._prefetch_total += len(results)
        return results

    def on_time_reference(self, reference_entry: MemoryEntry) -> list[MemoryEntry]:
        """时间引用时触发：拉取时间相邻的记忆。

        当用户提到"之前说的"/"上次讨论的"，拉取时间窗口内的记忆。
        """
        from datetime import timedelta

        start = reference_entry.timestamp - timedelta(minutes=30)
        end = reference_entry.timestamp + timedelta(minutes=30)
        results = self.l2.search_by_time(start, end, limit=self.prefetch_count)
        results = [e for e in results if e.id != reference_entry.id]
        self._prefetch_total += len(results)
        return results

    def record_prefetch_hit(self) -> None:
        """记录预取命中（预取的内容后续确实被用到了）。"""
        self._prefetch_hits += 1

    @property
    def prefetch_hit_rate(self) -> float:
        if self._prefetch_total == 0:
            return 0.0
        return self._prefetch_hits / self._prefetch_total

    @property
    def stats(self) -> dict:
        return {
            "prefetch_total": self._prefetch_total,
            "prefetch_hits": self._prefetch_hits,
            "prefetch_hit_rate": self.prefetch_hit_rate,
        }
