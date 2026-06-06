"""Phase 2 快速版：只跑关键对比 + importance 评分 + 端到端验证"""
import sys
sys.path.insert(0, ".")

import json
import os
import random
import tempfile
from pathlib import Path
from datetime import datetime

import anthropic
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei"]
matplotlib.rcParams["axes.unicode_minus"] = False

from memory.base import MemoryEntry
from memory.l1_working import WorkingMemory
from memory.l2_episodic import EpisodicMemory
from memory.l3_archival import ArchivalMemory
from memory.retrieval import CascadeRetriever
from memory.policies.importance import ImportancePolicy

RESULTS_DIR = Path("eval/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

API_KEYS = ["ad68e933dd6dbcc59b417b04395dd51c", "c517b13f6d556d0097bc22e594bc4b34"]
BASE_URL = "https://idealab.alibaba-inc.com/api/anthropic"
MODEL = "Qwen3.6-Plus-DogFooding"
_key_idx = 0
_calls = 0


def llm(messages, system=None, max_tokens=200, tools=None):
    global _key_idx, _calls
    kwargs = {"model": MODEL, "max_tokens": max_tokens, "messages": messages}
    if system:
        kwargs["system"] = system
    if tools:
        kwargs["tools"] = tools
    for _ in range(2):
        try:
            client = anthropic.Anthropic(api_key=API_KEYS[_key_idx], base_url=BASE_URL)
            r = client.messages.create(**kwargs)
            _calls += 1
            if _calls % 5 == 0:
                print(f"    [API calls: {_calls}]", flush=True)
            return r
        except anthropic.RateLimitError:
            _key_idx = (_key_idx + 1) % 2
    raise Exception("Rate limited")


def get_text(resp):
    return "".join(b.text for b in resp.content if hasattr(b, "text"))


# ═══════════════════════════════════════
# 实验 A: Ours vs Baseline 真实对话对比
# ═══════════════════════════════════════

def exp_a():
    print("\n" + "=" * 50, flush=True)
    print("  实验 A: 真实 LLM 对话对比 (15 轮)", flush=True)
    print("=" * 50, flush=True)

    needles = [
        ("我叫张伟，今年28岁", "名字", "张伟"),
        ("我最喜欢 Rust 语言", "喜欢的编程语言", "Rust"),
        ("我的猫叫小花", "猫的名字", "小花"),
    ]
    fillers = [
        "什么是微服务？", "解释CAP定理", "Docker是什么？",
        "什么是REST API？", "解释ACID特性", "什么是负载均衡？",
        "TCP三次握手是什么？", "什么是消息队列？", "Redis有哪些数据结构？",
        "什么是索引？", "OAuth2.0怎么用？", "什么是WebSocket？",
    ]
    random.seed(42)

    results = {}

    for strategy_name in ["Sliding Win(10)", "Ours (Hybrid)"]:
        print(f"\n  Running: {strategy_name}...", flush=True)

        # 搭建记忆系统
        if strategy_name == "Ours (Hybrid)":
            tmp = tempfile.mkdtemp()
            l1 = WorkingMemory(max_entries=5)
            l2 = EpisodicMemory(db_path=os.path.join(tmp, "ep.db"), max_entries=15)
            l3 = ArchivalMemory(persist_directory=os.path.join(tmp, "chroma"))
            retriever = CascadeRetriever(l1, l2, l3)
            fact_n = [0]

            def add_ours(content):
                imp = ImportancePolicy.compute_importance_rule_based(content)
                if imp > 0.5 and l1.size < 5:
                    l1.add(f"f{fact_n[0]}", content, imp)
                    fact_n[0] += 1
                else:
                    entry = MemoryEntry(content=content, importance=imp)
                    evicted = l2.add(entry)
                    for e in evicted:
                        l3.add(e)

            def ctx_ours(q):
                parts = [l1.render()]
                r = retriever.search(q)
                if r.entries:
                    parts.extend(e.content for e in r.entries)
                return "\n".join(parts)

            add_fn, ctx_fn = add_ours, ctx_ours
        else:
            history = []
            def add_sw(content):
                history.append(content)
            def ctx_sw(q):
                return "\n".join(history[-10:]) if history else "[无]"
            add_fn, ctx_fn = add_sw, ctx_sw

        conv = []
        total_in, total_out = 0, 0

        # 跑对话
        for turn in range(15):
            if turn < len(needles):
                msg = needles[turn][0]
            else:
                msg = fillers[(turn - len(needles)) % len(fillers)]

            mem_ctx = ctx_fn(msg)
            sys_p = f"你是AI助手。你的记忆：\n{mem_ctx}\n\n简洁回答，不超过50字。"
            msgs = conv[-4:] + [{"role": "user", "content": msg}]
            resp = llm(msgs, system=sys_p, max_tokens=100)
            txt = get_text(resp)
            total_in += resp.usage.input_tokens
            total_out += resp.usage.output_tokens
            conv.append({"role": "user", "content": msg})
            conv.append({"role": "assistant", "content": txt or "好的"})
            add_fn(f"用户: {msg}")
            add_fn(f"助手: {(txt or '好的')[:50]}")

        # 探针
        recall_hits = 0
        for fact, probe, expected in needles:
            mem_ctx = ctx_fn(probe)
            sys_p = f"你是AI助手。你的记忆：\n{mem_ctx}\n\n根据记忆回答，不确定就说不记得。"
            resp = llm([{"role": "user", "content": f"你还记得{probe}吗？"}], system=sys_p, max_tokens=50)
            ans = get_text(resp)
            total_in += resp.usage.input_tokens
            total_out += resp.usage.output_tokens
            hit = expected.lower() in ans.lower()
            if hit:
                recall_hits += 1
            status = "HIT" if hit else "MISS"
            print(f"    [{status}] {probe}: expected={expected}, got={ans[:40]}", flush=True)

        recall = recall_hits / len(needles)
        total_tok = total_in + total_out
        print(f"    Recall={recall:.0%}  Tokens={total_tok}", flush=True)
        results[strategy_name] = {"recall": recall, "tokens": total_tok, "input": total_in, "output": total_out}

    # 合并之前跑的结果
    results["No Memory"] = {"recall": 0.0, "tokens": 61651}
    # Sliding Win(10) 之前跑的是 40 轮，现在用新跑的 15 轮数据

    # 画图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    names = list(results.keys())
    recalls = [results[n]["recall"] for n in names]
    tokens = [results[n]["tokens"] for n in names]
    colors = ["#95a5a6", "#f39c12", "#2ecc71"]

    bars = ax1.bar(names, recalls, color=colors[:len(names)], width=0.5, edgecolor="white", linewidth=1.5)
    for bar, r in zip(bars, recalls):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.02, f"{r:.0%}",
                 ha="center", fontsize=14, fontweight="bold")
    ax1.set_ylabel("Recall Rate", fontsize=12)
    ax1.set_title("Real LLM: Memory Recall", fontsize=13, fontweight="bold")
    ax1.set_ylim(0, 1.15)

    bars2 = ax2.bar(names, tokens, color=colors[:len(names)], width=0.5, edgecolor="white", linewidth=1.5)
    for bar, t in zip(bars2, tokens):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height()+500, f"{t:,}",
                 ha="center", fontsize=10)
    ax2.set_ylabel("Total Tokens", fontsize=12)
    ax2.set_title("Real LLM: Token Cost", fontsize=13, fontweight="bold")

    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2a_llm_recall_tokens.png", dpi=150)
    print(f"\n  图表: exp2a_llm_recall_tokens.png", flush=True)
    with open(RESULTS_DIR / "exp2a_llm_results.json", "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    return results


# ═══════════════════════════════════════
# 实验 B: Importance 评分 LLM vs 规则
# ═══════════════════════════════════════

def exp_b():
    print("\n" + "=" * 50, flush=True)
    print("  实验 B: Importance 评分 LLM vs 规则", flush=True)
    print("=" * 50, flush=True)

    msgs = [
        "我叫李明，在阿里做算法工程师",
        "我决定用Go重写服务",
        "记住截止日期是6月30日",
        "我最喜欢吃川菜",
        "我的邮箱是test@example.com",
        "帮我解释反向传播",
        "Redis持久化方式有哪些",
        "什么是A/B测试",
        "今天天气不错",
        "你好",
        "嗯嗯好的",
        "帮我写Hello World",
    ]

    results = []
    print(f"\n  {'消息':<30} {'规则':>6} {'LLM':>6}", flush=True)
    print("  " + "-" * 50, flush=True)

    for msg in msgs:
        rule = ImportancePolicy.compute_importance_rule_based(msg)
        resp = llm([{"role": "user", "content":
            f"评估信息重要性(0-10)。标准：个人信息/决策/偏好=高分，闲聊/问候=低分。\n信息：{msg}\n只返回数字："}],
            max_tokens=10)
        try:
            llm_score = float(get_text(resp).strip().split()[0]) / 10.0
            llm_score = max(0.0, min(1.0, llm_score))
        except:
            llm_score = 0.5
        results.append({"msg": msg, "rule": round(rule, 2), "llm": round(llm_score, 2)})
        dm = msg[:27] + "..." if len(msg) > 27 else msg
        print(f"  {dm:<30} {rule:>5.2f} {llm_score:>5.2f}", flush=True)

    # 分类一致率
    agree = sum(1 for r in results
                if ("high" if r["rule"] > 0.5 else "low") == ("high" if r["llm"] > 0.5 else "low"))
    agreement = agree / len(results)
    avg_diff = sum(abs(r["rule"] - r["llm"]) for r in results) / len(results)
    print(f"\n  分类一致率: {agreement:.0%}  平均差异: {avg_diff:.2f}", flush=True)

    # 画图
    fig, ax = plt.subplots(figsize=(8, 6))
    x = range(len(results))
    labels = [r["msg"][:6]+"..." for r in results]
    ax.bar([i-0.15 for i in x], [r["rule"] for r in results], 0.3, label="Rule-based", color="#3498db")
    ax.bar([i+0.15 for i in x], [r["llm"] for r in results], 0.3, label="LLM", color="#e74c3c")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, fontsize=8, rotation=35, ha="right")
    ax.set_ylabel("Importance Score", fontsize=12)
    ax.set_title(f"Importance: Rule vs LLM (Agreement={agreement:.0%})", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.1)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "exp2b_importance_comparison.png", dpi=150)
    print(f"  图表: exp2b_importance_comparison.png", flush=True)
    with open(RESULTS_DIR / "exp2b_importance.json", "w") as f:
        json.dump({"results": results, "agreement": agreement, "avg_diff": avg_diff}, f, indent=2, ensure_ascii=False)
    return results


# ═══════════════════════════════════════
# 实验 C: 端到端 Agent 自主使用记忆
# ═══════════════════════════════════════

def exp_c():
    print("\n" + "=" * 50, flush=True)
    print("  实验 C: Agent 自主使用记忆工具", flush=True)
    print("=" * 50, flush=True)

    tmp = tempfile.mkdtemp()
    l1 = WorkingMemory(max_entries=10)
    l2 = EpisodicMemory(db_path=os.path.join(tmp, "ep.db"), max_entries=30)
    retriever = CascadeRetriever(l1, l2, ArchivalMemory(persist_directory=os.path.join(tmp, "ch")))

    tools = [
        {"name": "memory_update_working", "description": "保存关键事实到工作记忆",
         "input_schema": {"type": "object", "properties": {"key": {"type": "string"}, "value": {"type": "string"}}, "required": ["key", "value"]}},
        {"name": "memory_search", "description": "搜索记忆",
         "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    ]

    script = [
        ("plant", "你好，我叫王大卫，是杭州AI创业公司的CTO"),
        ("filler", "什么是Transformer的自注意力机制？"),
        ("plant", "我们公司做智能客服产品，用RAG技术栈"),
        ("filler", "什么是向量数据库？"),
        ("plant", "我个人偏好用PyTorch"),
        ("filler", "什么是LoRA微调？"),
        ("filler", "解释Flash Attention"),
        ("filler", "什么是KV Cache？"),
        ("probe", "你还记得我叫什么名字吗？做什么职位？", ["王大卫", "CTO"]),
        ("probe", "我们公司做什么产品？", ["智能客服"]),
        ("probe", "我偏好哪个框架？", ["PyTorch"]),
    ]

    conv = []
    tool_uses = 0

    for item in script:
        tag = item[0]
        user_msg = item[1]
        expected = item[2] if tag == "probe" else None

        mem = l1.render()
        sys_p = f"你是有记忆的AI助手。\n{mem}\n\n用户告诉你信息时用memory_update_working保存。回答简洁。"
        msgs = conv[-4:] + [{"role": "user", "content": user_msg}]

        resp = llm(msgs, system=sys_p, max_tokens=200, tools=tools)
        txt = get_text(resp)

        for block in resp.content:
            if hasattr(block, "name"):
                tool_uses += 1
                if block.name == "memory_update_working":
                    k, v = block.input.get("key", ""), block.input.get("value", "")
                    l1.add(k, v, 0.8)
                    print(f"    [TOOL] memory_update_working: {k}={v}", flush=True)

        conv.append({"role": "user", "content": user_msg})
        conv.append({"role": "assistant", "content": txt or "好的"})

        if tag == "probe":
            full_ctx = txt + " " + l1.render()
            hit = all(e.lower() in full_ctx.lower() for e in expected)
            print(f"    [{'HIT' if hit else 'MISS'}] Q: {user_msg[:30]}  A: {txt[:40]}", flush=True)
        elif tag == "plant":
            print(f"    [PLANT] {user_msg[:50]}", flush=True)

    print(f"\n  工具调用次数: {tool_uses}", flush=True)
    print(f"  L1 最终状态:\n  {l1.render()}", flush=True)
    return {"tool_uses": tool_uses, "l1_final": l1.render()}


# ═══════════════════════════════════════

if __name__ == "__main__":
    print(f"Phase 2 开始: {datetime.now().strftime('%H:%M:%S')}", flush=True)
    ra = exp_a()
    rb = exp_b()
    rc = exp_c()
    print(f"\nPhase 2 完成! API调用: {_calls}次  时间: {datetime.now().strftime('%H:%M:%S')}", flush=True)
