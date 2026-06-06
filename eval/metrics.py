from __future__ import annotations

from dataclasses import dataclass


@dataclass
class EvalMetrics:
    """评估指标汇总。"""
    recall: float = 0.0          # 记忆召回率
    precision: float = 0.0       # 检索精确度
    consistency: float = 0.0     # 一致性得分
    total_tokens: int = 0        # 总 token 消耗
    avg_tokens_per_turn: float = 0.0
    memory_overhead_ratio: float = 0.0  # 记忆管理 token 占比
    hit_rate: float = 0.0        # 总命中率
    l1_hit_rate: float = 0.0
    l2_hit_rate: float = 0.0
    l3_hit_rate: float = 0.0

    def to_dict(self) -> dict:
        return self.__dict__


def compute_recall(retrieved: list[str], ground_truth: list[str]) -> float:
    """计算召回率：ground_truth 中有多少被成功检索到。"""
    if not ground_truth:
        return 1.0
    hits = sum(1 for gt in ground_truth if any(gt.lower() in r.lower() for r in retrieved))
    return hits / len(ground_truth)


def compute_consistency(responses: list[str], facts: dict[str, str]) -> float:
    """计算一致性：agent 的回复是否与已知事实矛盾。

    简化实现：检查关键事实是否在后续回复中被正确引用。
    """
    if not facts:
        return 1.0

    consistent = 0
    total_checks = 0
    for fact_key, fact_value in facts.items():
        for response in responses:
            if fact_key.lower() in response.lower():
                total_checks += 1
                if fact_value.lower() in response.lower():
                    consistent += 1

    if total_checks == 0:
        return 1.0
    return consistent / total_checks


def compute_token_efficiency(total_tokens: int, num_turns: int, baseline_tokens: int) -> float:
    """计算 token 效率：相对于 baseline 节省了多少。

    返回值 > 1 表示比 baseline 省，< 1 表示比 baseline 费。
    """
    if total_tokens == 0:
        return 0.0
    return baseline_tokens / total_tokens
