"""我们的方案：多级记忆策略 — L1/L2/L3 + 可切换驱逐策略 + 级联检索。"""
from __future__ import annotations

import tempfile
from pathlib import Path

from memory.base import MemoryEntry, MemoryLevel
from memory.l1_working import WorkingMemory
from memory.l2_episodic import EpisodicMemory
from memory.l3_archival import ArchivalMemory
from memory.policies.fifo import FIFOPolicy
from memory.policies.lru import LRUPolicy
from memory.policies.importance import ImportancePolicy
from memory.policies.hybrid import HybridPolicy
from memory.retrieval import CascadeRetriever


class MultiLevelStrategy:
    """我们的多级记忆方案，用于评估对比。

    支持切换驱逐策略：fifo / lru / importance / hybrid
    """

    def __init__(
        self,
        l1_max: int = 10,
        l2_max: int = 30,
        policy: str = "hybrid",
    ):
        self.l1_max = l1_max
        self.l2_max = l2_max
        self._total_tokens = 0
        self._policy_name = policy
        self._tmp_dir = None
        self._setup()

    def _setup(self) -> None:
        self._tmp_dir = tempfile.mkdtemp()
        db_path = str(Path(self._tmp_dir) / "eval_episodic.db")
        chroma_path = str(Path(self._tmp_dir) / "eval_chroma")

        self.l1 = WorkingMemory(max_tokens=2000, max_entries=self.l1_max)
        self.l2 = EpisodicMemory(db_path=db_path, max_entries=self.l2_max)
        self.l3 = ArchivalMemory(persist_directory=chroma_path)
        self.retriever = CascadeRetriever(self.l1, self.l2, self.l3)

        policy_map = {
            "fifo": FIFOPolicy(),
            "lru": LRUPolicy(),
            "importance": ImportancePolicy(),
            "hybrid": HybridPolicy(),
        }
        self.policy = policy_map.get(self._policy_name, HybridPolicy())

    def _should_promote_to_l1(self, content: str, importance: float) -> bool:
        """根据驱逐策略决定是否放入 L1。"""
        if self._policy_name == "fifo":
            return False
        if self._policy_name == "lru":
            return importance > 0.5 and self.l1.size < self.l1_max
        if self._policy_name == "importance":
            if self.l1.size < self.l1_max:
                return importance > 0.5
            min_entry = min(self.l1.entries, key=lambda e: e.importance)
            return importance > min_entry.importance
        # hybrid
        if self.l1.size < self.l1_max:
            return importance > 0.6
        min_entry = min(self.l1.entries, key=lambda e: self.policy.score(e))
        return self.policy.score(MemoryEntry(content=content, importance=importance)) > self.policy.score(min_entry)

    def add_message(self, role: str, content: str) -> None:
        self._total_tokens += len(content) // 4
        importance = ImportancePolicy.compute_importance_rule_based(content)

        if self._should_promote_to_l1(content, importance):
            if self.l1.size >= self.l1_max:
                # 驱逐 L1 中最低分条目到 L2
                evicted = self.l1._evict_one()
                if evicted:
                    evicted_entry = MemoryEntry(content=evicted.content, importance=evicted.importance)
                    l2_evicted = self.l2.add(evicted_entry)
                    for e in l2_evicted:
                        self.l3.add(e)
            key = f"fact_{self.l1.size}_{hash(content) % 10000}"
            self.l1.add(key, content, importance)
        else:
            entry = MemoryEntry(content=content, importance=importance)
            evicted = self.l2.add(entry)
            for e in evicted:
                self.l3.add(e)

    def get_context(self, query: str) -> str:
        """级联检索：L1 → L2 → L3。"""
        result = self.retriever.search(query)
        parts = []
        parts.append(self.l1.render())
        if result.entries:
            for entry in result.entries:
                parts.append(entry.content)
        return "\n".join(parts)

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def reset(self) -> None:
        self._total_tokens = 0
        self._setup()
