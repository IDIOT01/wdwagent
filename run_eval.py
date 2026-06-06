"""运行评估实验的入口脚本。"""
import sys
sys.path.insert(0, ".")

from eval.runner import EvalRunner
from eval.benchmarks.needle_in_haystack import generate_benchmark
from eval.baselines.no_memory import NoMemoryStrategy
from eval.baselines.sliding_window import SlidingWindowStrategy
from eval.baselines.full_rag import FullRAGStrategy
from eval.baselines.memgpt_style import MemGPTStyleStrategy
from eval.baselines.multilevel import MultiLevelStrategy


def main():
    print("=" * 60)
    print("  多级记忆 Agent 评估实验")
    print("=" * 60)

    runner = EvalRunner(output_dir="eval/results")

    # 策略定义
    strategies = {
        "no_memory": NoMemoryStrategy(max_tokens=4000),
        "sliding_window_10": SlidingWindowStrategy(window_size=10),
        "sliding_window_20": SlidingWindowStrategy(window_size=20),
        "full_rag": FullRAGStrategy(top_k=5),
        "memgpt_style": MemGPTStyleStrategy(buffer_size=20),
        "multilevel_ours": MultiLevelStrategy(l1_max=10, l2_max=30),
    }

    # Benchmark 1: Needle-in-a-Haystack
    print("\n\n--- Benchmark: Needle-in-a-Haystack ---")
    cases = generate_benchmark(total_turns=100)
    results = runner.run_benchmark("needle_in_haystack", cases, strategies)
    print(runner.compare_results(results))

    # Benchmark 2: 更长的对话
    print("\n\n--- Benchmark: Needle-in-a-Haystack (200 turns) ---")
    cases_long = generate_benchmark(total_turns=200, needle_positions=[10, 50, 100])
    results_long = runner.run_benchmark("needle_200_turns", cases_long, strategies)
    print(runner.compare_results(results_long))

    print("\n\n实验完成！结果保存在 eval/results/ 目录。")


if __name__ == "__main__":
    main()
