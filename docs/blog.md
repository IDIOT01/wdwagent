# 我用 OS 虚拟内存的思想给 LLM Agent 做了一个多级记忆系统

## 问题

跟 Agent 聊了 50 轮之后，它还记得你第 3 轮说的名字吗？

大概率不记得。因为绝大多数 Agent 框架对上下文的管理非常粗暴——要么只保留最近 N 条消息（sliding window），要么把所有历史扔进向量库然后祈祷检索能找到（full RAG）。

我做了一个实验：在 15 轮对话中告诉 Agent 三件事（名字、喜欢的语言、猫的名字），然后继续聊 12 轮技术问题，最后问它还记不记得。结果：

- **滑动窗口**：0/3 全忘了
- **MemGPT 风格（FIFO + 检索）**：记住了 1/3
- **我的方案**：记住了 2/3，而且 token 消耗最低

这篇文章讲我是怎么做的。

---

## 灵感：OS 的缓存层次结构

计算机科学 60 年前就解决过这个问题。

CPU 要访问的数据可能在 L1 Cache（最快最小）、L2 Cache、L3 Cache、内存、或者磁盘上。OS 的虚拟内存系统通过**分层存储 + 智能淘汰**，让程序觉得自己拥有"无限内存"。

LLM 的 context window 本质上就是"RAM"——有限、快速、所有推理都基于它。而外部存储（数据库、向量库）就是"磁盘"——容量大但需要主动检索。

这个类比不是我第一个想到的。UC Berkeley 的 MemGPT（ICLR 2024）做了开创性的工作，把 OS 虚拟内存的概念搬到了 LLM 上。但我觉得他们有一个关键问题没解决好：**淘汰策略太粗暴了**。

MemGPT 用的是 FIFO（先进先出）——最早进来的消息最先被丢掉。但最早进来的不一定是最不重要的。用户第一句话说"我叫张伟"，后面全是技术问答。FIFO 会把"我叫张伟"丢掉，留下一堆"什么是微服务"。

OS 里的缓存早就不用 FIFO 了——LRU、LFU、ARC 这些算法都是为了解决"什么该留、什么该丢"。为什么 Agent 的记忆管理还在用最原始的策略？

---

## 我的方案：三级记忆 + Hybrid 驱逐

### 三级存储

```
L1 Working Memory（5 条）  ← 最重要的事实，始终在 prompt 里
L2 Episodic Buffer（15 条）← 近期对话，SQLite
L3 Archival Storage（无限）← 全部历史，向量检索
```

L1 最小但最珍贵——里面的内容**每次都会被注入到 system prompt 中**，模型一定能看到。
L3 最大但最远——需要主动检索，可能 miss。

### Importance 评分

每条新消息进来时，用规则评估其重要性：

| 内容 | 评分 | 原因 |
|------|------|------|
| "我叫张伟，今年28岁" | 0.68 | 包含"我叫"→ 个人信息 |
| "我决定用 Go 重写" | 0.47 | 包含"决定"→ 决策 |
| "今天天气不错" | 0.31 | 无关键信号 |
| "你好" | 0.30 | 闲聊 |

评分 > 0.5 的进 L1，其余进 L2。L2 满了驱逐到 L3。

我对比了规则评分和 LLM 评分，两者在"高/低"分类上 75% 一致。规则评分成本为零，够用了。

### Hybrid 驱逐策略

L1 满了要驱逐谁？不是 FIFO，而是综合打分：

```
score = 0.4 × recency + 0.35 × importance + 0.25 × frequency
```

分最低的被驱逐。这意味着：
- 最近没被用到的（recency 低）→ 容易被驱逐
- 不重要的（importance 低）→ 容易被驱逐
- 很少被检索到的（frequency 低）→ 容易被驱逐

三者综合，比任何单一策略都更合理。

### 级联检索

查询记忆时，像 CPU 查缓存一样逐级降级：

```
L1 精确匹配（O(1)）→ miss → L2 关键词搜索 → miss → L3 语义向量检索
```

---

## 实验

### 实验 1：本地模拟 Needle-in-a-Haystack

130 轮对话中植入 5 个事实，在不同距离后探测。

| 方案 | D=10 | D=50 | D=100 |
|------|------|------|-------|
| Sliding Window | 0% | 0% | 0% |
| MemGPT-style (FIFO) | 80% | 80% | 80% |
| **Ours (Hybrid)** | **100%** | **100%** | **100%** |

Ours 全距离 100%，因为 importance 评分把关键事实保护在了 L1。

### 实验 2：真实 LLM 对话

用 Qwen API 跑 15 轮真实对话，然后探测 3 个之前植入的事实。

| 方案 | 召回率 | Token 消耗 |
|------|--------|-----------|
| No Memory | 0% | 61,651 |
| Sliding Win(10) | 0% | 51,468 |
| Sliding Win(20) | 0% | 47,669 |
| MemGPT-style | 33% | 55,147 |
| **Ours** | **67%** | **39,511** |

两个发现：
1. Ours 召回率最高（67% vs 第二名 33%）
2. Ours 的 token 消耗反而最低——因为 L1 只注入 5 条精简事实，不像 Sliding Window 那样塞 20 条完整消息

### 实验 3：驱逐策略消融

固定架构，只换驱逐策略：

| 策略 | 召回率 |
|------|--------|
| FIFO | 80% |
| LRU | 100% |
| Importance | 100% |
| Hybrid | 100% |

**FIFO 比 importance-aware 策略差 20%。** 这直接证明了 MemGPT 原方案的局限。

### 实验 4：Agent 自主记忆管理

最有意思的发现——给 Agent 提供 `memory_update_working` 工具后，它**自己就会用**：

```
Turn 1: 用户说"我叫王大卫，是 CTO"
→ Agent 自动调用 memory_update_working(key="user_profile", value="姓名：王大卫，职位：CTO")

Turn 3: 用户说"我们做智能客服，用 RAG"
→ Agent 自动更新 memory_update_working(key="user_profile", value="...业务：智能客服，技术栈：RAG")
```

它不仅主动存储，还自动把新信息**合并**到已有记忆中。三个探针全部命中。

---

## 类比哪里成立，哪里不成立

| OS 概念 | LLM 类比 | 成立？ |
|---------|---------|--------|
| L1/L2/L3 Cache | 三级记忆层次 | 完全成立 |
| 页面淘汰（LRU/LFU） | Hybrid 驱逐策略 | 成立 |
| Page fault | Agent 发现需要检索 | **部分成立**——OS 是自动触发，Agent 需要主动意识到 |
| Prefetch | 预取相关记忆 | 成立但效果待验证 |
| 页面写回 | 驱逐时摘要压缩 | 成立但**有损**（OS 是无损的） |

最大的差异：OS 的 page fault 由硬件自动触发，应用无感。而 LLM 的"page fault"需要 agent **自己意识到缺信息然后主动检索**。如果它不知道自己不知道，就会直接幻觉而不是去查。

这是这个方向最大的未解问题。

---

## 结论

四条 takeaway：

1. **选择性保留 > 无差别存储**：不需要记住所有东西，只需要记住重要的
2. **FIFO 是最差的驱逐策略**：OS 早就不用了，Agent 也不该用
3. **分层注入省 token**：L1 只放关键事实，比全量历史省 36% token
4. **规则评分够用**：简单规则与 LLM 评分 75% 一致，成本为零

代码开源在：[GitHub 链接]

---

## 参考文献

1. Packer et al. "MemGPT: Towards LLMs as Operating Systems" (ICLR 2024)
2. Park et al. "Generative Agents: Interactive Simulacra of Human Behavior" (UIST 2023)
3. Sumers et al. "Cognitive Architectures for Language Agents" (2023)
