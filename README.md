# HierMem：基于多级缓存架构的 LLM Agent 记忆管理系统

> 借鉴 OS 缓存层次结构（L1 Cache → RAM → Disk），让 Agent 用有限的 context 预算保留最重要的信息。

## 核心问题

LLM Agent 的 context window 有限，但对话可以无限长。现有方案的缺陷：

| 方案 | 缺陷 |
|------|------|
| 滑动窗口 | 信息滑出窗口就永久丢失 |
| 全量 RAG | 检索质量不稳定，token 开销大 |
| MemGPT (FIFO) | 无差别驱逐，重要信息也会被丢掉 |

## 架构

```
┌─────────────────────────────────────────────┐
│  L1 Working Memory（5 条）                   │
│  关键事实，始终在 prompt 中                    │
│  驱逐策略：Hybrid (recency+importance+freq)  │
├──────────────── ↕ 晋升/驱逐 ────────────────┤
│  L2 Episodic Buffer（15 条）                 │
│  近期交互，SQLite 存储                        │
├──────────────── ↕ 驱逐/检索 ────────────────┤
│  L3 Archival Storage（无上限）                │
│  全部历史，ChromaDB 向量检索                  │
└─────────────────────────────────────────────┘
```

**关键设计：**
- **Importance 评分**：规则识别高价值信息（"我叫…" → 0.68，"你好" → 0.30），决定存入哪层
- **Hybrid 驱逐**：`score = α·recency + β·importance + γ·frequency`，综合决策
- **级联检索**：L1 → L2 → L3 逐级降级，类似 CPU 缓存的查找路径

## 实验结果

### Needle-in-a-Haystack：在长对话中植入事实，N 轮后探测

<img src="eval/results/exp1_needle_recall.png" width="700">

### 真实 LLM 对话对比（Qwen API，15 轮对话后探测）

<img src="eval/results/exp2a_llm_recall_tokens.png" width="700">

| 方案 | 召回率 | Token 消耗 |
|------|--------|-----------|
| No Memory | 0% | 61,651 |
| Sliding Window | 0% | 47,669 |
| MemGPT-style | 33% | 55,147 |
| **Ours (Hybrid)** | **67%** | **39,511** |

**Ours 召回率最高，token 消耗反而最低（-36%）。**

### 驱逐策略消融

| 策略 | 召回率 (D=50) |
|------|-------------|
| FIFO | 80% |
| LRU / Importance / Hybrid | 100% |

FIFO 比 importance-aware 策略低 20%，验证了 MemGPT 原方案的局限。

## Quick Start

```bash
# 安装依赖
pip install -r requirements.txt

# 配置（编辑 config.yaml 填入 API 信息）
vim config.yaml

# 交互式对话
python3 agent/loop.py

# 跑评估实验
python3 run_phase1.py        # 本地实验（$0）
python3 run_phase2_fast.py   # LLM 实验
```

## 项目结构

```
├── memory/                    # 核心：多级记忆模块
│   ├── base.py                # MemoryEntry 数据结构
│   ├── l1_working.py          # L1 工作记忆
│   ├── l2_episodic.py         # L2 情景缓冲（SQLite）
│   ├── l3_archival.py         # L3 长期记忆（ChromaDB）
│   ├── manager.py             # 记忆管理器（驱逐/晋升调度）
│   ├── retrieval.py           # 级联检索 L1→L2→L3
│   ├── prefetch.py            # 预取引擎
│   ├── monitor.py             # hit rate 监控
│   └── policies/              # 驱逐策略
│       ├── fifo.py / lru.py / importance.py / hybrid.py
├── agent/                     # ReAct Agent
│   ├── loop.py                # 主循环
│   ├── llm.py                 # LLM 客户端（双 key 轮换）
│   ├── tools.py               # 记忆操作工具
│   └── prompt.py              # 提示模板
├── eval/                      # 评估框架
│   ├── baselines/             # 4 个对比方案
│   ├── benchmarks/            # Needle-in-a-Haystack 等
│   └── results/               # 实验数据 + 图表
└── docs/                      # 报告 + 博客
```

## 核心结论

1. **选择性保留 > 无差别存储** — 不需要记住所有东西，只需要记住重要的
2. **FIFO 是最差的驱逐策略** — 任何 importance-aware 方案都好 20%+
3. **分层注入节省 token** — L1 只放关键事实，比塞全部历史省 36%
4. **规则评分够用** — 简单规则与 LLM 评分 75% 一致，成本为零

## 参考

- [MemGPT: Towards LLMs as Operating Systems](https://arxiv.org/abs/2310.08560) (ICLR 2024)
- [Generative Agents](https://arxiv.org/abs/2304.03442) (UIST 2023 Best Paper)
- [CoALA: Cognitive Architectures for Language Agents](https://arxiv.org/abs/2309.02427)

## 技术栈

Python 3.9 / Anthropic SDK / SQLite / ChromaDB / matplotlib
