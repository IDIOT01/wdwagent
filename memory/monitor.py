from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path


@dataclass
class TurnStats:
    turn: int
    timestamp: str
    l1_hit: bool = False
    l2_hit: bool = False
    l3_hit: bool = False
    miss: bool = False
    evictions: int = 0
    promotions: int = 0
    prefetches: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    memory_tokens: int = 0  # 记忆管理消耗的 token（压缩、评分等）


class MemoryMonitor:
    """监控记忆系统的运行时指标，支持 JSON 日志和可视化。"""

    def __init__(self, log_path: str = "data/monitor.jsonl", enabled: bool = True):
        self.enabled = enabled
        self.log_path = log_path
        self._turn_history: list[TurnStats] = []
        self._current_turn = 0
        self._start_time = time.time()

        if enabled:
            Path(log_path).parent.mkdir(parents=True, exist_ok=True)

    def new_turn(self) -> int:
        self._current_turn += 1
        return self._current_turn

    def record_turn(self, stats: TurnStats) -> None:
        if not self.enabled:
            return
        self._turn_history.append(stats)
        self._append_log(stats)

    def _append_log(self, stats: TurnStats) -> None:
        with open(self.log_path, "a") as f:
            f.write(json.dumps(stats.__dict__, ensure_ascii=False) + "\n")

    @property
    def summary(self) -> dict:
        if not self._turn_history:
            return {"total_turns": 0}

        total = len(self._turn_history)
        l1_hits = sum(1 for s in self._turn_history if s.l1_hit)
        l2_hits = sum(1 for s in self._turn_history if s.l2_hit)
        l3_hits = sum(1 for s in self._turn_history if s.l3_hit)
        misses = sum(1 for s in self._turn_history if s.miss)
        total_evictions = sum(s.evictions for s in self._turn_history)
        total_promotions = sum(s.promotions for s in self._turn_history)
        total_input = sum(s.input_tokens for s in self._turn_history)
        total_output = sum(s.output_tokens for s in self._turn_history)
        total_memory_tokens = sum(s.memory_tokens for s in self._turn_history)

        return {
            "total_turns": total,
            "hit_rate": {
                "l1": l1_hits / total,
                "l2": l2_hits / total,
                "l3": l3_hits / total,
                "miss": misses / total,
                "overall": (l1_hits + l2_hits + l3_hits) / total,
            },
            "evictions_total": total_evictions,
            "promotions_total": total_promotions,
            "tokens": {
                "total_input": total_input,
                "total_output": total_output,
                "total_memory_overhead": total_memory_tokens,
                "memory_overhead_ratio": (
                    total_memory_tokens / (total_input + total_output)
                    if (total_input + total_output) > 0
                    else 0
                ),
            },
            "elapsed_seconds": time.time() - self._start_time,
        }

    def export_for_plot(self) -> dict:
        """导出适合 matplotlib 绘图的数据格式。"""
        turns = list(range(1, len(self._turn_history) + 1))
        cumulative_hit_rate = []
        hits_so_far = 0

        for i, stats in enumerate(self._turn_history):
            if stats.l1_hit or stats.l2_hit or stats.l3_hit:
                hits_so_far += 1
            cumulative_hit_rate.append(hits_so_far / (i + 1))

        return {
            "turns": turns,
            "cumulative_hit_rate": cumulative_hit_rate,
            "per_turn_tokens": [s.input_tokens + s.output_tokens for s in self._turn_history],
            "evictions_per_turn": [s.evictions for s in self._turn_history],
            "hit_levels": [
                "l1" if s.l1_hit else "l2" if s.l2_hit else "l3" if s.l3_hit else "miss"
                for s in self._turn_history
            ],
        }

    def print_summary(self) -> None:
        s = self.summary
        if s["total_turns"] == 0:
            print("[Monitor] No data recorded yet.")
            return
        hr = s["hit_rate"]
        tk = s["tokens"]
        print(f"\n{'='*50}")
        print(f"  Memory Monitor Summary ({s['total_turns']} turns)")
        print(f"{'='*50}")
        print(f"  Hit Rate:  L1={hr['l1']:.1%}  L2={hr['l2']:.1%}  L3={hr['l3']:.1%}  Miss={hr['miss']:.1%}")
        print(f"  Overall Hit Rate: {hr['overall']:.1%}")
        print(f"  Evictions: {s['evictions_total']}  Promotions: {s['promotions_total']}")
        print(f"  Tokens:    Input={tk['total_input']}  Output={tk['total_output']}")
        print(f"  Memory Overhead: {tk['memory_overhead_ratio']:.1%}")
        print(f"{'='*50}\n")
