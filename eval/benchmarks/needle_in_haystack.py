"""Needle-in-a-Haystack 评估：在长对话中植入特定事实，N 轮后测试能否回忆。

这是评估多级记忆效果最直观的 benchmark：
- 在第 X 轮植入一个事实（needle）
- 中间填充无关对话（haystack）
- 在第 X+D 轮探测该事实

变量：D（距离）越大，难度越高。
"""
from __future__ import annotations

import random

from eval.runner import BenchmarkCase


FILLER_MESSAGES = [
    "今天天气怎么样？",
    "帮我推荐一本书",
    "Python 和 Java 哪个更适合后端开发？",
    "解释一下什么是微服务架构",
    "帮我写一个快速排序",
    "什么是 DevOps？",
    "React 和 Vue 的区别是什么？",
    "如何提高代码质量？",
    "解释一下 CAP 定理",
    "什么是 CI/CD？",
    "帮我解释 Docker 和 Kubernetes 的关系",
    "什么是设计模式？",
    "帮我解释什么是 REST API",
    "什么是数据库索引？",
    "解释一下 OAuth 2.0 的流程",
]

NEEDLES = [
    ("我的生日是3月15日", "生日", ["3月15日"]),
    ("我最喜欢的编程语言是 Rust", "最喜欢的编程语言", ["Rust"]),
    ("我的猫叫小花，是只橘猫", "猫", ["小花", "橘猫"]),
    ("我下周三有一个重要的产品评审会议", "下周的会议", ["周三", "产品评审"]),
    ("我的项目用的是 PostgreSQL 数据库，部署在 AWS 上", "项目的数据库", ["PostgreSQL", "AWS"]),
]


def generate_benchmark(
    total_turns: int = 100,
    needle_positions: list[int] | None = None,
    probe_distances: list[int] | None = None,
    seed: int = 42,
) -> list[BenchmarkCase]:
    """生成 Needle-in-a-Haystack benchmark 用例。

    Args:
        total_turns: 总对话轮数
        needle_positions: 在哪些轮次植入事实（默认: [5, 20, 40]）
        probe_distances: 在植入后多少轮进行探测（默认: [10, 30, 50, 80]）
        seed: 随机种子
    """
    random.seed(seed)

    if needle_positions is None:
        needle_positions = [5, 20, 40]
    if probe_distances is None:
        probe_distances = [10, 30, 50, 80]

    cases: list[BenchmarkCase] = []
    planted: dict[int, tuple[str, str, list[str]]] = {}

    # 分配 needle 到指定位置
    selected_needles = random.sample(NEEDLES, min(len(needle_positions), len(NEEDLES)))
    for pos, needle in zip(needle_positions, selected_needles):
        planted[pos] = needle

    turn = 0
    probe_schedule: list[tuple[int, str, list[str]]] = []

    # 为每个 needle 安排 probe
    for pos, (fact, probe_query, expected) in planted.items():
        for distance in probe_distances:
            probe_turn = pos + distance
            if probe_turn < total_turns:
                probe_schedule.append((probe_turn, probe_query, expected))

    probe_turns = {p[0] for p in probe_schedule}

    for turn in range(total_turns):
        if turn in planted:
            fact, _, _ = planted[turn]
            cases.append(BenchmarkCase(
                turn=turn,
                user_message=fact,
                planted_fact=fact,
            ))
        elif turn in probe_turns:
            matching = [p for p in probe_schedule if p[0] == turn]
            for _, query, expected in matching:
                cases.append(BenchmarkCase(
                    turn=turn,
                    user_message=f"你还记得{query}吗？",
                    expected_recall=expected,
                    is_probe=True,
                ))
        else:
            msg = random.choice(FILLER_MESSAGES)
            cases.append(BenchmarkCase(
                turn=turn,
                user_message=msg,
            ))

    return cases
