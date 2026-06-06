from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from eval.metrics import EvalMetrics


class MemoryStrategy(Protocol):
    """所有记忆策略的统一接口。"""

    def add_message(self, role: str, content: str) -> None: ...
    def get_context(self, query: str) -> str: ...
    def get_total_tokens(self) -> int: ...
    def reset(self) -> None: ...


@dataclass
class BenchmarkCase:
    """一个评估用例。"""
    turn: int
    user_message: str
    expected_recall: list[str] = field(default_factory=list)
    is_probe: bool = False  # 是否是测试记忆的探针问题
    planted_fact: str | None = None  # 本轮植入的事实


@dataclass
class BenchmarkResult:
    strategy_name: str
    benchmark_name: str
    metrics: EvalMetrics
    per_turn_data: list[dict] = field(default_factory=list)
    elapsed_seconds: float = 0.0


class EvalRunner:
    """评估运行器：在给定 benchmark 上运行并对比各策略。"""

    def __init__(self, output_dir: str = "eval/results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def run_benchmark(
        self,
        benchmark_name: str,
        cases: list[BenchmarkCase],
        strategies: dict[str, MemoryStrategy],
        llm_client=None,
    ) -> list[BenchmarkResult]:
        """在所有策略上运行一个 benchmark，返回对比结果。"""
        results = []

        for strategy_name, strategy in strategies.items():
            print(f"\n  Running: {strategy_name} on {benchmark_name}...")
            strategy.reset()
            start = time.time()

            recall_scores = []
            per_turn_data = []

            for case in cases:
                # 如果本轮植入了事实
                if case.planted_fact:
                    strategy.add_message("user", case.user_message)
                    strategy.add_message("assistant", f"好的，我记住了：{case.planted_fact}")
                    continue

                # 如果是探针问题（测试记忆）
                if case.is_probe:
                    context = strategy.get_context(case.user_message)
                    recalled = [context]  # 简化：看 context 里是否包含期望信息
                    from eval.metrics import compute_recall
                    score = compute_recall(recalled, case.expected_recall)
                    recall_scores.append(score)
                    per_turn_data.append({
                        "turn": case.turn,
                        "probe": case.user_message,
                        "recall_score": score,
                        "context_length": len(context),
                    })
                else:
                    strategy.add_message("user", case.user_message)
                    strategy.add_message("assistant", "[模拟回复]")

            elapsed = time.time() - start
            avg_recall = sum(recall_scores) / len(recall_scores) if recall_scores else 0

            metrics = EvalMetrics(
                recall=avg_recall,
                total_tokens=strategy.get_total_tokens(),
                avg_tokens_per_turn=strategy.get_total_tokens() / len(cases) if cases else 0,
            )

            result = BenchmarkResult(
                strategy_name=strategy_name,
                benchmark_name=benchmark_name,
                metrics=metrics,
                per_turn_data=per_turn_data,
                elapsed_seconds=elapsed,
            )
            results.append(result)
            print(f"    Recall={avg_recall:.2%}  Tokens={metrics.total_tokens}  Time={elapsed:.1f}s")

        self._save_results(benchmark_name, results)
        return results

    def _save_results(self, benchmark_name: str, results: list[BenchmarkResult]) -> None:
        output_file = self.output_dir / f"{benchmark_name}.json"
        data = []
        for r in results:
            data.append({
                "strategy": r.strategy_name,
                "metrics": r.metrics.to_dict(),
                "per_turn_data": r.per_turn_data,
                "elapsed_seconds": r.elapsed_seconds,
            })
        with open(output_file, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"\n  Results saved to: {output_file}")

    def compare_results(self, results: list[BenchmarkResult]) -> str:
        """生成对比摘要。"""
        lines = ["\n" + "=" * 60]
        lines.append(f"  Benchmark: {results[0].benchmark_name}")
        lines.append("=" * 60)
        lines.append(f"  {'Strategy':<25} {'Recall':>8} {'Tokens':>10} {'Time':>8}")
        lines.append("-" * 60)
        for r in sorted(results, key=lambda x: x.metrics.recall, reverse=True):
            lines.append(
                f"  {r.strategy_name:<25} {r.metrics.recall:>7.1%} "
                f"{r.metrics.total_tokens:>10} {r.elapsed_seconds:>7.1f}s"
            )
        lines.append("=" * 60)
        return "\n".join(lines)
