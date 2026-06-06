# 基于多级缓存架构的 LLM Agent 记忆管理系统

## 动机

Agent 的核心瓶颈是上下文管理——context window 有限，但对话可以无限长。现有方案要么粗暴截断（sliding window），要么无差别存储（full RAG）。

本项目借鉴 OS 缓存层次结构（L1 Cache → RAM → Disk），构建了一个多级记忆管理系统，让 agent 用有限的 context 预算保留最重要的信息。

## 架构

```
L1 Working Memory（5 条）  ← 关键事实，始终在 prompt 中
       ↕ 晋升/驱逐
L2 Episodic Buffer（15 条） ← 近期交互，SQLite 存储
       ↕ 驱逐/检索
L3 Archival Storage（无上限）← 全部历史，ChromaDB 向量检索
```

核心机制：
- **Importance 评分**：规则识别个人信息/决策/偏好（"我叫…" → 0.68，"你好" → 0.30）
- **Hybrid 驱逐**：score = α·recency + β·importance + γ·frequency，综合决定驱逐谁
- **级联检索**：L1 精确匹配 → L2 关键词 → L3 语义向量，逐级降级

## 实验结果

### 实验 1：Needle-in-a-Haystack（本地模拟，130 轮对话）

在对话中植入事实，N 轮后探测能否回忆。

![](../eval/results/exp1_needle_recall.png)

| 方案 | D=10 | D=30 | D=50 | D=100 |
|------|------|------|------|-------|
| Sliding Window | 0% | 0% | 0% | 0% |
| MemGPT-style (FIFO) | 80% | 80% | 80% | 80% |
| **Ours (Hybrid)** | **100%** | **100%** | **100%** | **100%** |

**结论**：Importance-aware 驱逐保护了高价值信息不被淘汰，全距离保持 100% 召回。

### 实验 2：真实 LLM 对话（Qwen API，15 轮）

![](../eval/results/exp2a_llm_recall_tokens.png)

| 方案 | Recall | Tokens |
|------|--------|--------|
| No Memory | 0% | 61,651 |
| Sliding Win(10) | 0% | 51,468 |
| Sliding Win(20) | 0% | 47,669 |
| MemGPT-style | 33% | 55,147 |
| **Ours (Hybrid)** | **67%** | **39,511** |

**结论**：Ours 召回率最高的同时 token 消耗最低（-36% vs No Memory），因为 L1 只注入精简事实而非全部历史。

### 实验 3：驱逐策略消融

![](../eval/results/exp3_ablation.png)

| 策略 | D=50 召回率 |
|------|-----------|
| FIFO | 80% |
| LRU / Importance / Hybrid | 100% |

**结论**：FIFO 比 importance-aware 策略低 20%，验证了 MemGPT 原方案（FIFO-only）的局限。

### 实验 4：Importance 评分方式对比

![](../eval/results/exp2b_importance_comparison.png)

| 方式 | 高低分类一致率 | 成本 |
|------|-------------|------|
| 规则评分 | 75%（vs LLM） | $0 |
| LLM 评分 | 基准 | ~$0.5/500条 |

**结论**：规则评分与 LLM 评分 75% 一致，足以用于驱逐决策，成本为零。

### 实验 5：Agent 自主使用记忆工具

Agent（Qwen）在无额外指令下，自动完成了：
1. 识别用户个人信息 → 调用 `memory_update_working` 存入 L1
2. 多轮追加信息时 → 自动合并到同一条记忆中
3. 探针问答 → **3/3 全部命中**

```
L1 最终状态:
  user_profile: 姓名：王大卫，职位：CTO，公司：杭州AI创业公司，
                业务：智能客服产品，技术栈：RAG，框架偏好：PyTorch
```

## 关键 Takeaway

1. **选择性保留 > 无差别存储**：不需要记住所有东西，只需要记住重要的
2. **FIFO 是最差的驱逐策略**：任何 importance-aware 方案都比它好 20%+
3. **分层注入节省 token**：L1 只放关键事实，比塞全部历史省 36% token
4. **规则评分够用**：不需要为每条消息调 LLM 打分，简单规则 75% 一致率

## 技术栈

Python 3.9 / Anthropic SDK / SQLite / ChromaDB / Qwen API (Anthropic 兼容)
