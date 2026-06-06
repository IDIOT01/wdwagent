from __future__ import annotations

import yaml
from typing import Protocol

from memory.base import MemoryEntry, MemoryLevel
from memory.l1_working import WorkingMemory
from memory.l2_episodic import EpisodicMemory
from memory.l3_archival import ArchivalMemory
from memory.policies.fifo import FIFOPolicy
from memory.policies.lru import LRUPolicy
from memory.policies.importance import ImportancePolicy
from memory.policies.hybrid import HybridPolicy


class EvictionPolicy(Protocol):
    def select_victim(self, entries: list[MemoryEntry]) -> MemoryEntry: ...
    def score(self, entry: MemoryEntry) -> float: ...


POLICY_MAP = {
    "fifo": FIFOPolicy,
    "lru": LRUPolicy,
    "importance": ImportancePolicy,
    "hybrid": HybridPolicy,
}


class MemoryManager:
    """统一管理三级记忆的生命周期：写入、驱逐、晋升、降级。"""

    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path) as f:
            config = yaml.safe_load(f)

        mem_config = config["memory"]
        policy_config = config["policies"]

        self.l1 = WorkingMemory(
            max_tokens=mem_config["l1"]["max_tokens"],
            max_entries=mem_config["l1"]["max_entries"],
        )
        self.l2 = EpisodicMemory(
            db_path=mem_config["l2"]["db_path"],
            max_entries=mem_config["l2"]["max_entries"],
        )
        self.l3 = ArchivalMemory(
            persist_directory=mem_config["l3"]["persist_directory"],
            collection_name=mem_config["l3"]["collection_name"],
        )

        self._init_policy(policy_config)

        self._importance_mode = policy_config.get("importance_scorer", "rule_based")
        self._stats = {"writes": 0, "evictions": 0, "promotions": 0, "demotions": 0}

    def _init_policy(self, policy_config: dict) -> None:
        policy_name = policy_config.get("eviction", "hybrid")
        if policy_name == "hybrid":
            weights = policy_config.get("hybrid_weights", {})
            self.policy: EvictionPolicy = HybridPolicy(
                recency_weight=weights.get("recency", 0.4),
                importance_weight=weights.get("importance", 0.35),
                frequency_weight=weights.get("frequency", 0.25),
            )
        else:
            self.policy = POLICY_MAP[policy_name]()

    def add_to_working(self, key: str, content: str, importance: float | None = None) -> None:
        """写入 L1 工作记忆。如果 L1 满，被驱逐的条目降级到 L2。"""
        if importance is None:
            importance = self._compute_importance(content)

        evicted = self.l1.add(key, content, importance)
        if evicted:
            self._demote_to_l2(evicted)
            self._stats["demotions"] += 1
        self._stats["writes"] += 1

    def add_to_episodic(self, content: str, importance: float | None = None) -> None:
        """写入 L2 情景记忆。如果 L2 满，被驱逐的条目降级到 L3。"""
        if importance is None:
            importance = self._compute_importance(content)

        entry = MemoryEntry(content=content, importance=importance)
        evicted_list = self.l2.add(entry)
        for evicted in evicted_list:
            self._demote_to_l3(evicted)
            self._stats["demotions"] += 1
        self._stats["writes"] += 1

    def add_to_archival(self, content: str, importance: float | None = None) -> None:
        """写入 L3 长期记忆。"""
        if importance is None:
            importance = self._compute_importance(content)

        entry = MemoryEntry(content=content, importance=importance)
        self.l3.add(entry)
        self._stats["writes"] += 1

    def promote(self, entry: MemoryEntry, target_level: MemoryLevel) -> None:
        """晋升：将低层记忆提升到高层。"""
        if target_level == MemoryLevel.L1_WORKING:
            key = entry.metadata.get("key", entry.id[:8])
            self.add_to_working(key, entry.content, entry.importance)
        elif target_level == MemoryLevel.L2_EPISODIC:
            if entry.level == MemoryLevel.L3_ARCHIVAL:
                self.l3.remove(entry.id)
                self.l2.add(entry)
        self._stats["promotions"] += 1

    def _demote_to_l2(self, entry: MemoryEntry) -> None:
        """从 L1 降级到 L2。"""
        entry.level = MemoryLevel.L2_EPISODIC
        evicted_list = self.l2.add(entry)
        for evicted in evicted_list:
            self._demote_to_l3(evicted)
            self._stats["demotions"] += 1

    def _demote_to_l3(self, entry: MemoryEntry) -> None:
        """从 L2 降级到 L3。"""
        entry.level = MemoryLevel.L3_ARCHIVAL
        self.l3.add(entry)

    def _compute_importance(self, content: str) -> float:
        if self._importance_mode == "rule_based":
            return ImportancePolicy.compute_importance_rule_based(content)
        return 0.5

    def get_context_block(self) -> str:
        """生成注入到 prompt 中的记忆上下文块。"""
        parts = [self.l1.render()]
        recent = self.l2.get_recent(limit=5)
        if recent:
            lines = ["## 近期记忆"]
            for entry in recent:
                lines.append(f"- [{entry.timestamp.strftime('%H:%M')}] {entry.display_content}")
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    @property
    def stats(self) -> dict:
        return {
            **self._stats,
            "l1_size": self.l1.size,
            "l2_size": self.l2.size,
            "l3_size": self.l3.size,
        }

    def close(self) -> None:
        self.l2.close()
