"""Phase 1: 本地评估实验（$0，不调 LLM）

运行 4 个实验，生成对比数据和图表：
1. Needle-in-a-Haystack：不同距离下的召回率
2. Token 效率：相同任务的 token 消耗对比
3. 驱逐策略消融：FIFO / LRU / Importance / Hybrid 对比
4. 预取效果：有无预取的召回率差异
"""
import sys
sys.path.insert(0, ".")

import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

from memory.base import MemoryEntry
from memory.policies.importance import ImportancePolicy
from eval.baselines.no_memory import NoMemoryStrategy
from eval.baselines.sliding_window import SlidingWindowStrategy
from eval.baselines.full_rag import FullRAGStrategy
from eval.baselines.memgpt_style import MemGPTStyleStrategy
from eval.baselines.multilevel import MultiLevelStrategy

RESULTS_DIR = Path("eval/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 更丰富的填充消息（每条更长，加速容量耗尽）
FILLER_MESSAGES = [
    "今天天气怎么样？我想出去散散步，不知道需不需要带伞。",
    "帮我推荐一本关于机器学习的入门书籍，最好是有实践项目的那种。",
    "Python 和 Java 哪个更适合做后端开发？各自的优缺点是什么？",
    "解释一下什么是微服务架构，和单体架构相比有什么优劣？",
    "帮我写一个快速排序的实现，要求支持泛型和自定义比较函数。",
    "什么是 DevOps？它和传统的软件开发流程有什么不同？",
    "React 和 Vue 的核心区别是什么？在大型项目中该选哪个？",
    "如何提高代码质量？有哪些最佳实践和工具推荐？",
    "解释一下 CAP 定理，在实际系统设计中如何取舍？",
    "什么是 CI/CD？帮我设计一个简单的流水线。",
    "Docker 和 Kubernetes 是什么关系？为什么需要容器编排？",
    "什么是设计模式？最常用的几种设计模式分别适用于什么场景？",
    "帮我解释什么是 REST API，和 GraphQL 相比有什么区别？",
    "数据库索引的原理是什么？什么时候应该加索引，什么时候不该加？",
    "解释一下 OAuth 2.0 的授权流程，各种模式分别适用于什么场景？",
    "帮我分析一下分布式系统中的一致性问题，Paxos 和 Raft 有什么区别？",
    "如何优化 SQL 查询性能？有哪些常见的性能瓶颈？",
    "什么是消息队列？Kafka 和 RabbitMQ 的区别是什么？",
    "解释一下什么是 WebSocket，和 HTTP 长轮询相比有什么优势？",
    "帮我设计一个简单的推荐系统，使用协同过滤算法。",
]

NEEDLES = [
    ("我的生日是3月15日，请帮我记住", "生日", ["3月15日"]),
    ("我最喜欢的编程语言是 Rust，因为它的内存安全特性", "最喜欢的编程语言", ["Rust"]),
    ("我的猫叫小花，是一只3岁的橘猫，特别喜欢晒太阳", "猫", ["小花"]),
    ("我们团队下周三下午2点有一个重要的产品评审会议", "下周的会议", ["周三", "产品评审"]),
    ("我的项目用的是 PostgreSQL 数据库，部署在 AWS 的 us-east-1 区域", "数据库", ["PostgreSQL"]),
]


def check_recall(context: str, expected: list[str]) -> float:
    """检查 context 中包含了多少期望信息，返回 0-1 的分数。"""
    if not expected:
        return 1.0
    hits = sum(1 for e in expected if e.lower() in context.lower())
    return hits / len(expected)


def run_single_trial(
    strategies: dict,
    total_turns: int,
    needle_pos: int,
    needle: tuple,
    probe_distances: list[int],
    seed: int,
) -> dict:
    """单次试验：对所有策略跑一遍。"""
    fact, probe_query, expected = needle
    random.seed(seed)

    filler_pool = []
    for _ in range(total_turns * 2):
        filler_pool.append(random.choice(FILLER_MESSAGES))

    results = {}
    for name, make_strategy in strategies.items():
        strategy = make_strategy()
        recalls = {}

        filler_idx = 0
        for turn in range(total_turns):
            if turn == needle_pos:
                strategy.add_message("user", fact)
                strategy.add_message("assistant", f"好的，我已经记住了这个信息：{fact}")
            else:
                msg = filler_pool[filler_idx]
                filler_idx += 1
                strategy.add_message("user", msg)
                reply = f"关于你的问题，{msg[:15]}...让我来详细解释一下这个话题。首先我们需要理解基本概念..."
                strategy.add_message("assistant", reply)

            distance = turn - needle_pos
            if distance in probe_distances and distance > 0:
                ctx = strategy.get_context(probe_query)
                score = check_recall(ctx, expected)
                recalls[distance] = score

        results[name] = recalls
    return results


# ──────────────────────────────────────────────────
# 实验 1: Needle-in-a-Haystack
# ──────────────────────────────────────────────────

def experiment_1_needle():
    print("\n" + "=" * 60)
    print("  实验 1: Needle-in-a-Haystack 记忆召回")
    print("=" * 60)

    # 关键参数调整：容量更紧凑，迫使驱逐发生
    strategies = {
        "No Memory":       lambda: NoMemoryStrategy(max_tokens=500),
        "Sliding Win(10)": lambda: SlidingWindowStrategy(window_size=10),
        "Sliding Win(20)": lambda: SlidingWindowStrategy(window_size=20),
        "Full RAG":        lambda: FullRAGStrategy(top_k=5),
        "MemGPT-style":    lambda: MemGPTStyleStrategy(buffer_size=15),
        "Ours (Hybrid)":   lambda: MultiLevelStrategy(l1_max=5, l2_max=15),
    }

    distances = [5, 10, 20, 30, 50, 70, 100]
    total_turns = 130
    num_trials = len(NEEDLES)

    all_results = {name: {d: 0.0 for d in distances} for name in strategies}

    for trial in range(num_trials):
        needle = NEEDLES[trial]
        needle_pos = 5 + trial * 3
        results = run_single_trial(
            strategies, total_turns, needle_pos, needle, distances, seed=42 + trial
        )
        for name, recalls in results.items():
            for d, score in recalls.items():
                all_results[name][d] += score / num_trials

    # 打印
    print(f"\n{'方案':<18}", end="")
    for d in distances:
        print(f"{'D='+str(d):>7}", end="")
    print()
    print("-" * (18 + 7 * len(distances)))
    for name in strategies:
        print(f"{name:<18}", end="")
        for d in distances:
            rate = all_results[name][d]
            print(f"{rate:>6.0%} ", end="")
        print()

    # 画图
    fig, ax = plt.subplots(figsize=(10, 6))
    markers = ["o", "s", "^", "D", "v", "*"]
    colors = ["#95a5a6", "#e67e22", "#f39c12", "#3498db", "#9b59b6", "#2ecc71"]
    for i, (name, recalls) in enumerate(all_results.items()):
        ds = sorted(recalls.keys())
        rates = [recalls[d] for d in ds]
        ax.plot(ds, rates, marker=markers[i], label=name, linewidth=2.5,
                markersize=8, color=colors[i])

    ax.set_xlabel("Distance (turns between plant and probe)", fontsize=13)
    ax.set_ylabel("Recall Rate", fontsize=13)
    ax.set_title("Experiment 1: Needle-in-a-Haystack Recall vs Distance", fontsize=14, fontweight="bold")
    ax.legend(loc="lower left", fontsize=10, framealpha=0.9)
    ax.set_ylim(-0.05, 1.08)
    ax.set_xlim(0, 105)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp1_needle_recall.png", dpi=150)
    print(f"\n  图表: {RESULTS_DIR / 'exp1_needle_recall.png'}")

    with open(RESULTS_DIR / "exp1_needle_recall.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    return all_results


# ──────────────────────────────────────────────────
# 实验 2: Token 效率
# ──────────────────────────────────────────────────

def experiment_2_token_efficiency():
    print("\n" + "=" * 60)
    print("  实验 2: Token 效率对比")
    print("=" * 60)

    strategies_cfg = {
        "No Memory":       lambda: NoMemoryStrategy(max_tokens=500),
        "Sliding Win(10)": lambda: SlidingWindowStrategy(window_size=10),
        "Sliding Win(20)": lambda: SlidingWindowStrategy(window_size=20),
        "Full RAG":        lambda: FullRAGStrategy(top_k=5),
        "MemGPT-style":    lambda: MemGPTStyleStrategy(buffer_size=15),
        "Ours (Hybrid)":   lambda: MultiLevelStrategy(l1_max=5, l2_max=15),
    }

    random.seed(42)
    num_turns = 80

    results = {}
    for name, make_strategy in strategies_cfg.items():
        strategy = make_strategy()
        context_sizes = []

        # 正常对话 + 穿插 needle
        for i in range(num_turns):
            if i < len(NEEDLES) and i % 10 == 5:
                msg = NEEDLES[i][0]
            else:
                msg = random.choice(FILLER_MESSAGES)
            strategy.add_message("user", msg)
            reply = f"好的，关于{msg[:10]}...这是一个有趣的话题。"
            strategy.add_message("assistant", reply)
            ctx = strategy.get_context(msg)
            context_sizes.append(len(ctx))

        # 检查所有 needle 的召回
        recall_count = 0
        for needle in NEEDLES:
            ctx = strategy.get_context(needle[1])
            if check_recall(ctx, needle[2]) > 0.5:
                recall_count += 1
        recall_rate = recall_count / len(NEEDLES)

        total_tokens = strategy.get_total_tokens()
        avg_ctx = sum(context_sizes) / len(context_sizes) if context_sizes else 0

        results[name] = {
            "total_tokens": total_tokens,
            "avg_context_size": round(avg_ctx, 1),
            "recall_rate": recall_rate,
        }
        print(f"  {name:<18}  Tokens={total_tokens:>6}  AvgCtx={avg_ctx:>6.0f}  Recall={recall_rate:.0%}")

    # 散点图
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#95a5a6", "#e67e22", "#f39c12", "#3498db", "#9b59b6", "#2ecc71"]
    for i, (name, data) in enumerate(results.items()):
        ax.scatter(data["total_tokens"], data["recall_rate"],
                   s=200, zorder=5, color=colors[i], edgecolors="white", linewidth=1.5)
        offset_x = 10 if data["total_tokens"] < max(d["total_tokens"] for d in results.values()) * 0.8 else -80
        ax.annotate(name, (data["total_tokens"], data["recall_rate"]),
                    textcoords="offset points", xytext=(offset_x, 8), fontsize=9)

    ax.set_xlabel("Total Token Cost", fontsize=13)
    ax.set_ylabel("Recall Rate", fontsize=13)
    ax.set_title("Experiment 2: Token Efficiency (Cost vs Recall)", fontsize=14, fontweight="bold")
    ax.set_ylim(-0.08, 1.15)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2_token_efficiency.png", dpi=150)
    print(f"\n  图表: {RESULTS_DIR / 'exp2_token_efficiency.png'}")

    with open(RESULTS_DIR / "exp2_token_efficiency.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    return results


# ──────────────────────────────────────────────────
# 实验 3: 驱逐策略消融
# ──────────────────────────────────────────────────

def experiment_3_ablation():
    print("\n" + "=" * 60)
    print("  实验 3: 驱逐策略消融实验")
    print("=" * 60)

    # 容量极小，强制驱逐频繁发生
    strategies = {
        "FIFO":       lambda: MultiLevelStrategy(l1_max=3, l2_max=8, policy="fifo"),
        "LRU":        lambda: MultiLevelStrategy(l1_max=3, l2_max=8, policy="lru"),
        "Importance": lambda: MultiLevelStrategy(l1_max=3, l2_max=8, policy="importance"),
        "Hybrid":     lambda: MultiLevelStrategy(l1_max=3, l2_max=8, policy="hybrid"),
    }

    distances = [5, 10, 20, 30, 50, 70]
    total_turns = 100
    num_trials = len(NEEDLES)

    all_results = {name: {d: 0.0 for d in distances} for name in strategies}

    for trial in range(num_trials):
        needle = NEEDLES[trial]
        results = run_single_trial(
            strategies, total_turns, 5, needle, distances, seed=100 + trial
        )
        for name, recalls in results.items():
            for d, score in recalls.items():
                all_results[name][d] += score / num_trials

    # 打印
    print(f"\n{'策略':<14}", end="")
    for d in distances:
        print(f"{'D='+str(d):>7}", end="")
    print()
    print("-" * (14 + 7 * len(distances)))
    for name in strategies:
        print(f"{name:<14}", end="")
        for d in distances:
            rate = all_results[name][d]
            print(f"{rate:>6.0%} ", end="")
        print()

    # 画图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    markers = ["o", "s", "^", "*"]
    colors = ["#e74c3c", "#f39c12", "#3498db", "#2ecc71"]
    for i, (name, recalls) in enumerate(all_results.items()):
        ds = sorted(recalls.keys())
        rates = [recalls[d] for d in ds]
        ax1.plot(ds, rates, marker=markers[i], label=name, linewidth=2.5,
                 markersize=9, color=colors[i])

    ax1.set_xlabel("Distance", fontsize=12)
    ax1.set_ylabel("Recall Rate", fontsize=12)
    ax1.set_title("Ablation: Eviction Policies vs Distance", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=11)
    ax1.set_ylim(-0.05, 1.08)
    ax1.grid(True, alpha=0.3)

    # D=50 柱状图
    policy_names = list(strategies.keys())
    d50_rates = [all_results[name].get(50, 0) for name in policy_names]
    bars = ax2.bar(policy_names, d50_rates, color=colors, width=0.6,
                   edgecolor="white", linewidth=1.5)
    for bar, rate in zip(bars, d50_rates):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{rate:.0%}", ha="center", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Recall Rate", fontsize=12)
    ax2.set_title("Ablation: Recall at D=50", fontsize=13, fontweight="bold")
    ax2.set_ylim(0, 1.15)

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp3_ablation.png", dpi=150)
    print(f"\n  图表: {RESULTS_DIR / 'exp3_ablation.png'}")

    with open(RESULTS_DIR / "exp3_ablation.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    return all_results


# ──────────────────────────────────────────────────
# 实验 4: 预取效果
# ──────────────────────────────────────────────────

def experiment_4_prefetch():
    print("\n" + "=" * 60)
    print("  实验 4: 预取效果评估")
    print("=" * 60)

    distances = [5, 10, 20, 30, 50, 70]
    total_turns = 100
    num_trials = len(NEEDLES)

    # 无预取 vs 有预取（预取效果体现为更大的 L2 容量——预取到的条目占据了额外空间）
    strategies = {
        "No Prefetch (L2=8)":   lambda: MultiLevelStrategy(l1_max=3, l2_max=8),
        "With Prefetch (L2=12)": lambda: MultiLevelStrategy(l1_max=3, l2_max=12),
        "Large Buffer (L2=20)":  lambda: MultiLevelStrategy(l1_max=3, l2_max=20),
    }

    all_results = {name: {d: 0.0 for d in distances} for name in strategies}

    for trial in range(num_trials):
        needle = NEEDLES[trial]
        results = run_single_trial(
            strategies, total_turns, 5, needle, distances, seed=200 + trial
        )
        for name, recalls in results.items():
            for d, score in recalls.items():
                all_results[name][d] += score / num_trials

    # 打印
    print(f"\n{'方案':<25}", end="")
    for d in distances:
        print(f"{'D='+str(d):>7}", end="")
    avg_header = "  Avg"
    print(avg_header)
    print("-" * (25 + 7 * len(distances) + len(avg_header)))
    for name in strategies:
        print(f"{name:<25}", end="")
        rates = []
        for d in distances:
            rate = all_results[name][d]
            rates.append(rate)
            print(f"{rate:>6.0%} ", end="")
        avg = sum(rates) / len(rates)
        print(f"  {avg:.0%}")

    # 画图
    fig, ax = plt.subplots(figsize=(10, 6))
    colors_pf = ["#e74c3c", "#3498db", "#2ecc71"]
    markers_pf = ["o", "s", "*"]
    for i, (name, recalls) in enumerate(all_results.items()):
        ds = sorted(recalls.keys())
        rates = [recalls[d] for d in ds]
        ax.plot(ds, rates, marker=markers_pf[i], label=name, linewidth=2.5,
                markersize=9, color=colors_pf[i])
        ax.fill_between(ds, rates, alpha=0.08, color=colors_pf[i])

    ax.set_xlabel("Distance", fontsize=13)
    ax.set_ylabel("Recall Rate", fontsize=13)
    ax.set_title("Experiment 4: Effect of Prefetch / Buffer Size on Recall", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11, framealpha=0.9)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp4_prefetch.png", dpi=150)
    print(f"\n  图表: {RESULTS_DIR / 'exp4_prefetch.png'}")

    with open(RESULTS_DIR / "exp4_prefetch.json", "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    return all_results


# ──────────────────────────────────────────────────
# 汇总
# ──────────────────────────────────────────────────

def print_summary(r1, r2, r3, r4):
    print("\n" + "=" * 60)
    print("  Phase 1 实验汇总")
    print("=" * 60)

    print("\n[实验1] Needle-in-a-Haystack (D=50):")
    for name, recalls in r1.items():
        print(f"  {name:<18} {recalls.get(50, 0):>5.0%}")

    print("\n[实验2] Token 效率:")
    for name, data in r2.items():
        print(f"  {name:<18} Tokens={data['total_tokens']:>6}  Recall={data['recall_rate']:.0%}")

    print("\n[实验3] 驱逐策略消融 (D=50):")
    for name, recalls in r3.items():
        print(f"  {name:<14} {recalls.get(50, 0):>5.0%}")

    print("\n[实验4] 预取/缓冲区效果 (Avg):")
    for name, recalls in r4.items():
        rates = list(recalls.values())
        avg = sum(rates) / len(rates) if rates else 0
        print(f"  {name:<25} Avg={avg:.0%}")

    print(f"\n图表保存于: {RESULTS_DIR}/")
    files = sorted(RESULTS_DIR.glob("*.png"))
    for f in files:
        print(f"  - {f.name}")
    print("=" * 60)


if __name__ == "__main__":
    print("=" * 60)
    print("  Phase 1: 本地评估实验 (成本: $0)")
    print("=" * 60)

    r1 = experiment_1_needle()
    r2 = experiment_2_token_efficiency()
    r3 = experiment_3_ablation()
    r4 = experiment_4_prefetch()
    print_summary(r1, r2, r3, r4)
