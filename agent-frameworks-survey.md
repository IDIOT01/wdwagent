# AI Agent 框架与架构前沿调研

> 最后更新：2026.06  
> 目标：梳理当前主流 agent 框架、核心架构模式、上下文/记忆管理策略，为自研 agent 提供技术选型参考。

---

## 目录

1. [核心概念：什么是 Agent](#1-核心概念)
2. [主流框架全景](#2-主流框架全景)
3. [架构模式](#3-架构模式)
4. [上下文与记忆管理](#4-上下文与记忆管理)
5. [工具调用与协议](#5-工具调用与协议)
6. [多 Agent 编排](#6-多-agent-编排)
7. [前沿趋势与开放问题](#7-前沿趋势与开放问题)
8. [关键论文与资源](#8-关键论文与资源)
9. [选型建议](#9-选型建议)

---

## 1. 核心概念

### 什么是 Agent？

Agent = LLM + 感知（输入） + 行动（工具调用） + 记忆（状态管理） + 规划（推理）

与普通 LLM 对话的区别：
- 普通对话：一问一答，无状态
- Agent：**循环执行**，能使用工具改变外部环境，有持久记忆，能自主决策下一步

### 核心抽象（所有框架共通）

```
┌──────────────────────────────────────────────┐
│                 Agent Loop                    │
│                                              │
│   输入(用户/环境) → 思考(LLM推理) → 行动     │
│        ↑                              │      │
│        └──── 观察(工具结果) ←─────────┘      │
│                                              │
│   循环直到：任务完成 / 交出控制权 / 失败       │
└──────────────────────────────────────────────┘
```

### 本质问题

> **Agent 的一切问题，归根结底都是上下文管理问题。**

- 模型只能看到 context window 内的信息
- 给什么上下文，决定了模型做什么决策
- 框架的核心价值 = 帮你管好 context window 里放什么

---

## 2. 主流框架全景

### 2.1 OpenAI Agents SDK

| 属性 | 内容 |
|------|------|
| 仓库 | github.com/openai/openai-agents-python |
| 发布 | 2025.03（替代早期 Swarm 实验项目） |
| 语言 | Python |
| 模型 | OpenAI 系列（GPT-4o, o1, o3 等） |

**核心抽象：**

```python
from agents import Agent, Runner, function_tool

@function_tool
def search_database(query: str) -> str:
    """搜索数据库"""
    return db.search(query)

agent = Agent(
    name="Research Assistant",
    instructions="你是一个研究助手...",
    tools=[search_database],
    output_type=ResearchReport,  # 结构化输出（Pydantic model）
)

result = Runner.run(agent, "帮我调研 X 领域的最新进展")
```

**关键设计：**
- **Handoff（交接）**：agent 之间的一等公民原语。一个 agent 可以把控制权交给另一个 agent，对话上下文随之转移。
- **Guardrails（护栏）**：输入/输出验证器，与 agent 并行运行，可中止执行。
- **Tracing（追踪）**：内建可观测性，每次运行产出完整的调用链追踪。
- **Agent-as-Tool**：一个 agent 可以被当作工具被另一个 agent 调用（与 handoff 不同——handoff 转移控制权，tool 返回结果）。

**上下文管理：**
- 无内建裁剪/压缩——依赖模型原生 context window
- Handoff 时默认传递完整对话历史
- 开发者自行管理 context 大小

**适合场景：** 客服路由、多角色对话、简单工作流

---

### 2.2 Anthropic 的 Agent 方法论 / Claude Code

| 属性 | 内容 |
|------|------|
| 参考实现 | Claude Code（CLI/Desktop/Web） |
| 文档 | docs.anthropic.com/en/docs/build-with-claude/agentic |
| 模型 | Claude 系列（Opus, Sonnet, Haiku） |

**设计哲学：**
> "从单个 agent 开始，只在必要时增加复杂度。"

Anthropic 没有发布独立的 "Agents SDK"，而是通过 Claude Code 展示了其 agent 架构的参考实现。

**架构特点：**
- 单 agent + ReAct 循环 + 强大工具集
- 工具包括：bash 执行、文件读写编辑、web 搜索、notebook 编辑、子 agent 派生
- Extended thinking：模型在行动前可以使用"思考区块"做复杂推理
- 子 agent：通过 Agent tool 派生轻量子 agent 处理并行任务

**上下文管理（重点）：**

```
对话增长 → 接近 context 上限 → 触发 Compaction
                                    ↓
             模型自己摘要前面的对话内容
                                    ↓
             摘要 + 最近消息 替换 原始完整历史
                                    ↓
             可以多次压缩，支撑极长会话
```

- **CLAUDE.md 文件**：项目级的持久化记忆，agent 启动时读入，作为长期 context
- **Memory 系统**：文件级的持久记忆，分类存储（user / feedback / project / reference）

**适合场景：** 编程任务、长会话、需要深度推理的复杂任务

---

### 2.3 LangGraph（LangChain 生态）

| 属性 | 内容 |
|------|------|
| 仓库 | github.com/langchain-ai/langgraph |
| 语言 | Python / JavaScript |
| 模型 | 模型无关 |

**核心思想：Agent 是一个状态机图**

```python
from langgraph.graph import StateGraph

# 定义状态
class AgentState(TypedDict):
    messages: list
    next_step: str

# 构建图
graph = StateGraph(AgentState)
graph.add_node("think", think_node)
graph.add_node("act", act_node)
graph.add_node("reflect", reflect_node)
graph.add_conditional_edges("think", route_function)
app = graph.compile(checkpointer=MemorySaver())
```

**关键特性：**
- **图结构**：节点（函数/LLM 调用）+ 边（条件路由），显式控制流
- **Checkpointing**：每一步都可以持久化，支持暂停/恢复、时间旅行调试、human-in-the-loop
- **Subgraph**：图可以嵌套组合
- **Command 原语**（2025 新增）：节点可以同时发送状态更新和控制路由
- **LangGraph Platform**：托管部署平台

**上下文管理：**
- **`trim_messages` 工具**：按 token 数裁剪消息历史
- **MemoryStore**：跨会话的命名空间 KV 存储，支持语义/情景/程序记忆
- **开发者自选策略**：裁剪 / 摘要 / 检索，框架不强制

**适合场景：** 复杂工作流、需要精确控制流的应用、需要持久化和恢复的长运行任务

---

### 2.4 CrewAI

| 属性 | 内容 |
|------|------|
| 仓库 | github.com/crewAIInc/crewAI |
| 语言 | Python |
| 模型 | 模型无关 |

**核心思想：角色扮演式多 agent 协作**

```python
from crewai import Agent, Task, Crew

researcher = Agent(
    role="高级研究员",
    goal="发现 AI 领域最新突破",
    backstory="你是一位资深 AI 研究员...",
    tools=[search_tool, paper_reader],
)

writer = Agent(
    role="技术作家",
    goal="将研究成果转化为易懂文章",
    backstory="你擅长将复杂概念简单化...",
)

research_task = Task(description="调研...", agent=researcher)
write_task = Task(description="撰写...", agent=writer)

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, write_task],
    process=Process.sequential,  # 或 hierarchical
)
result = crew.kickoff()
```

**关键特性：**
- **Agent 有"人设"**：role（角色）、goal（目标）、backstory（背景故事）
- **Task 驱动**：工作以 Task 为单位分配给 Agent
- **Process 模式**：sequential（顺序执行）/ hierarchical（管理者分派）
- **Flow**（2025 新增）：事件驱动的工作流编排，可以编排多个 Crew

**记忆系统（内建四种）：**

| 记忆类型 | 用途 | 持久性 |
|---------|------|--------|
| Short-term | 当前任务上下文 | 会话内 |
| Long-term | 跨任务执行的经验 | 持久化（本地 DB） |
| Entity | 跟踪提到的实体信息 | 持久化 |
| User | 存储用户偏好 | 持久化 |

**上下文管理：**
- 每个 Task 拿到的是**任务相关的上下文**，而非完整对话历史
- 隐式的上下文隔离——通过任务粒度来控制每个 agent 看到什么

**适合场景：** 多角色协作、内容生产、需要"团队协作"隐喻的业务流程

---

### 2.5 Microsoft AutoGen

| 属性 | 内容 |
|------|------|
| 仓库 | github.com/microsoft/autogen |
| 语言 | Python / .NET |
| 模型 | 模型无关 |

**重大重写：** AutoGen 0.4（2024 末 / 2025 初）是完全重构，从对话驱动变为事件驱动。

**0.4 架构：**
- **Core**：异步事件驱动运行时，agent 通过消息总线通信
- **AgentChat**：高层 API，封装常见模式（双人对话、群组聊天等）
- **Teams**：`RoundRobinGroupChat`、`SelectorGroupChat`（LLM 选下一个发言者）、`Swarm`、`MagenticOneGroupChat`

**Magentic-One（微软的参考多 agent 系统）：**

```
       ┌─────────────┐
       │ Orchestrator │ ← 维护 ledger（事实 + 计划 + 进度）
       └──────┬──────┘
              │ 分派任务
    ┌─────────┼─────────┐──────────┐
    ↓         ↓         ↓          ↓
WebSurfer  FileSurfer  Coder  ComputerTerminal
(浏览网页)  (读文件)   (写代码)  (执行命令)
```

**上下文管理：**
- `MessageTokenLimiter`：按 token 上限裁剪旧消息
- Team 级别的 state save/load
- 分布式运行时：agent 可以跨进程/机器通信（gRPC）

**适合场景：** 企业级多 agent 系统、分布式部署、需要严格控制的工作流

---

### 2.6 Google ADK (Agent Development Kit)

| 属性 | 内容 |
|------|------|
| 仓库 | github.com/google/adk-python |
| 发布 | 2025.04 |
| 模型 | Gemini（默认）/ Claude / GPT（via LiteLLM） |

**核心特性：**
- **层级 agent 树**：agent 可以有子 agent，形成树形结构
- **Session + State**：内建会话管理 + KV 状态存储
- **Memory**：集成 Vertex AI Memory 服务，支持跨会话长期记忆
- **工具生态**：原生支持 Google Cloud 服务、MCP 工具、LangChain 工具、自定义函数
- **Callbacks**：agent 调用、LLM 调用、工具调用前后的钩子
- **部署**：Vertex AI Agent Engine / Cloud Run / 本地

**适合场景：** Google 生态集成、企业级部署、需要模型无关能力

---

### 2.7 其他值得关注的框架

| 框架 | 特点 | 仓库 |
|------|------|------|
| **Pydantic AI** | 类型安全、Pydantic 原生、依赖注入 | github.com/pydantic/pydantic-ai |
| **Smolagents** (HuggingFace) | 极简、"Code Agent"（写代码而非 JSON tool call） | github.com/huggingface/smolagents |
| **Letta** (MemGPT) | 完整虚拟内存模型、自管理记忆 | github.com/letta-ai/letta |
| **Agno** (原 Phidata) | 高性能、多模态、团队编排 | github.com/agno-agi/agno |
| **AG2** (AutoGen 社区 fork) | 保持 AutoGen 0.2 API 兼容性 | github.com/ag2ai/ag2 |
| **Atomic Agents** | 模块化、Pydantic I/O、强调可测试性 | github.com/BrainBlend-AI/atomic-agents |

---

## 3. 架构模式

### 3.1 ReAct（Reasoning + Acting）

**最基础、最广泛使用的模式。**

```
循环 {
    1. Thought: 模型思考当前状态和下一步
    2. Action:  选择并调用一个工具
    3. Observation: 获取工具返回结果
} 直到任务完成
```

**使用者：** Claude Code、OpenAI Agents SDK、大部分单 agent 系统

**2025 演进：**
- Extended Thinking（Anthropic）：在 Action 前有专门的思考区块
- Reasoning Models（OpenAI o1/o3）：模型内部做多步推理再输出
- 本质上是把 Thought 步骤做得更深、更结构化

**优点：** 简单鲁棒、易调试、适应性强  
**缺点：** 容易迷失方向（短视，没有全局规划）

---

### 3.2 Plan-and-Execute

```
1. Planner: 制定完整计划（步骤列表）
2. Executor: 逐步执行计划
3. Re-planner: 每步后评估，必要时修改计划
```

**变体：**
- 静态规划：规划一次，执行所有步骤
- 动态重规划：每步后可能修改计划
- 层级规划：高层计划分解为子计划

**使用者：** Magentic-One（Orchestrator 维护 ledger）、Devin、部分 LangGraph 实现

**优点：** 适合长步骤任务、有全局视野  
**缺点：** 计划可能因环境变化失效、重规划成本高

**ReAct vs Plan-and-Execute 选择标准：**
- 任务步骤 < 5：用 ReAct
- 任务步骤 > 5 且有明确目标：用 Plan-and-Execute
- 任务探索性强、目标模糊：用 ReAct

---

### 3.3 Reflection / Self-Critique

```
1. Generator: 产出初始结果
2. Critic: 评估结果质量
3. 如果不满意 → 返回 Generator 重新生成
```

**使用者：** 代码 agent（写代码→跑测试→修bug→循环）、写作 agent

**可以嵌入到 ReAct 或 Plan-and-Execute 中作为子模式。**

---

## 4. 上下文与记忆管理

> **这是所有框架的核心难题，也是你自研 agent 最该深入理解的部分。**

### 4.1 问题定义

```
Context Window = 有限资源（8K ~ 1M+ tokens）
Agent 运行时间 → ∞
需要的信息总量 → 远超任何 context window

核心问题：在有限窗口内，放什么、丢什么、怎么组织？
```

### 4.2 六种主流策略

#### 策略 1：滑动窗口 / 消息裁剪（Sliding Window）

```
保留: [system prompt] + [最近 N 条消息]
丢弃: 中间的旧消息
```

- 实现：AutoGen `MessageTokenLimiter`、LangGraph `trim_messages`
- 优点：最简单、可预测
- 缺点：丢失早期关键信息（比如用户的初始需求）
- 改良：保留第一条 + 最后 N 条（"首尾保留"策略）

#### 策略 2：对话压缩 / Compaction

```
上下文快满 → LLM 摘要旧对话 → 摘要替换原文 → 继续对话
可以多次压缩（嵌套摘要）
```

- 实现：**Claude Code**（主策略）、Zep（自动摘要）
- 优点：保留语义、支撑极长会话
- 缺点：有损（细节丢失）、摘要本身消耗 tokens

#### 策略 3：RAG 式检索记忆

```
历史交互 → embedding → 向量数据库
每轮对话 → 用当前上下文检索最相关片段 → 注入 prompt
```

- 实现：CrewAI（长期记忆）、mem0、自定义 RAG pipeline
- 优点：理论上无限历史、按相关性召回
- 缺点：检索质量不稳定、可能遗漏关键信息、增加延迟

#### 策略 4：结构化 / 显式记忆

```
不存原始对话，而是提取结构化事实：
{"user_name": "大卫", "preference": "偏好简洁", "current_task": "搭建 agent"}
```

- 实现：Google ADK（Session State）、Claude Code（CLAUDE.md）、LangGraph MemoryStore
- 优点：精确、无噪声、可以精确查询
- 缺点：依赖 agent 知道"该存什么"、提取逻辑复杂

#### 策略 5：分层记忆（Multi-Level Memory）

```
L1: Working Context  ← 关键事实摘要（始终在 context 里）
L2: Message Buffer   ← 最近 N 条消息（在 context 里）
L3: Recall Storage   ← 完整历史（需要工具调用检索）
L4: Archival Storage ← 长期知识（需要语义检索）
```

- 实现：**MemGPT / Letta**（最完整）
- 优点：最接近理想的内存层次结构
- 缺点：实现复杂、agent 需要自管理能力

#### 策略 6：任务级上下文隔离

```
主 agent 分派子任务 → 子 agent 只拿任务相关上下文
子 agent 返回精简结果 → 主 agent 不需要看子 agent 完整执行轨迹
```

- 实现：CrewAI（Task 隔离）、Claude Code（sub-agent）
- 优点：最好的上下文管理是让每个单元根本不需要那么多
- 缺点：任务拆分本身需要设计

### 4.3 各框架策略对比

| 框架 | 主策略 | 辅助策略 | 是否需要开发者自己实现 |
|------|--------|---------|---------------------|
| OpenAI Agents SDK | 全量传递（不管理） | 无 | 是，完全自行管理 |
| Claude Code | Compaction（自动摘要） | 结构化记忆（CLAUDE.md） | 否，框架内建 |
| LangGraph | 开发者自选 | trim / summarize / MemoryStore | 是，提供工具但需自行编排 |
| CrewAI | 任务级隔离 | 四种内建 Memory 类型 | 部分，内建但可扩展 |
| AutoGen | MessageTokenLimiter | Team state save/load | 部分 |
| Google ADK | 结构化 Session State | Vertex AI Memory（跨会话） | 否，平台内建 |
| Letta (MemGPT) | 完整分层虚拟内存 | Agent 自管理 | 否，这就是框架的核心 |

### 4.4 记忆管理的核心难题

**难题 1：Agent 不知道自己不知道**
- OS 里 page fault 由硬件自动触发
- LLM 里 agent 必须自己意识到缺信息 → 否则直接幻觉
- 没有完美解决方案，当前最佳实践：系统提示强调 + 强制检索规则

**难题 2：驱逐是有损的**
- OS 页面写入 swap 后取回完全一致
- LLM 摘要压缩是有损的，细节会丢失
- 缓解：保存原始数据到外部存储，摘要只影响 context window 内的表示

**难题 3：检索是模糊的**
- OS 用精确地址寻址
- LLM 用 embedding 语义检索，可能 miss 或返回无关信息
- 缓解：混合检索（关键词 + 语义 + 时间范围）

**难题 4：Thrashing（抖动）**
- 如果 agent 频繁检索/驱逐同一信息，大量 token 花在内存管理而非任务
- 需要监控 page fault rate 并动态调整策略

---

## 5. 工具调用与协议

### 5.1 Function Calling（主流方式）

模型输出结构化 JSON 指定要调用的函数和参数：

```json
{
  "function": "search_database",
  "arguments": {"query": "最新 AI agent 论文", "limit": 10}
}
```

框架负责：校验参数 → 执行函数 → 将结果放回 context → 继续推理

所有主流 API（OpenAI / Anthropic / Google）都原生支持。

### 5.2 Code Acts（代码执行方式）

Agent 直接写并执行代码，而非调用预定义函数：

```python
# Agent 生成的代码
results = requests.get("https://api.example.com/search", params={"q": query})
data = results.json()
relevant = [item for item in data["items"] if item["score"] > 0.8]
```

- 使用者：Smolagents（HuggingFace）、部分 AutoGen 配置
- 优点：更灵活、能组合任意逻辑
- 缺点：安全风险大、需要强沙箱

### 5.3 MCP（Model Context Protocol）

**2025 年最重要的标准化进展。**

```
Agent (MCP Client) ←→ MCP Server (暴露工具/资源/提示)
                   JSON-RPC
                   传输层: stdio (本地) 或 HTTP+SSE (远程)
```

**MCP Server 暴露三种能力：**
- **Tools**：可调用的函数（类似 function calling，但跨框架标准化）
- **Resources**：可读取的数据源（文件、数据库内容、API 数据）
- **Prompts**：预定义的提示模板

**为什么 MCP 重要：**
- 写一次 MCP Server → 所有兼容客户端都能用（Claude Code、Cursor、VS Code、OpenAI 等）
- 类似 "USB-C"——统一了工具集成的接口标准
- 2025 年已成为事实标准

**仓库：**
- 协议规范：github.com/modelcontextprotocol/specification
- 参考实现：github.com/modelcontextprotocol/servers

### 5.4 A2A（Agent-to-Agent Protocol）

Google 2025.04 推出，补充 MCP：

```
MCP = Agent ↔ Tool（agent 调用工具）
A2A = Agent ↔ Agent（agent 之间通信）
```

- Agent 发布 "Agent Card"（JSON 元数据，描述能力）
- 通过 Task 进行通信，支持流式传输
- 面向企业级多 agent 编排，跨厂商 agent 互操作

---

## 6. 多 Agent 编排

### 6.1 四种基本模式

#### Supervisor（中央调度）

```
         ┌──────────┐
         │Supervisor│
         └──┬───┬───┘
            │   │
     ┌──────┘   └──────┐
     ↓                  ↓
  Worker A           Worker B
 (专长: 搜索)       (专长: 写作)
```

- Supervisor 接收任务 → 决定分配给谁 → 审核结果
- 使用者：CrewAI (hierarchical)、LangGraph supervisor 模板
- 优点：控制流清晰、易审计
- 缺点：Supervisor 是瓶颈、需要广泛能力

#### Handoff（点对点交接）

```
Agent A → "这个问题我处理不了，交给 Agent B" → Agent B → ...
```

- 当前 agent 决定下一个该谁接手，控制权转移
- 使用者：**OpenAI Agents SDK**（主推模式）、AutoGen Swarm
- 优点：去中心化、自然、可扩展
- 缺点：可能死循环、难保证任务完成

#### Hierarchical（层级树）

```
       Top Supervisor
       /            \
   Mid-A           Mid-B
   / \              / \
W1   W2           W3   W4
```

- 多级委派，适合大型复杂任务
- 使用者：Google ADK（agent/sub-agent 树）
- 优点：可处理大量子任务类型
- 缺点：深层级增加延迟和成本

#### Fan-out / Map-Reduce（并行分发）

```
Parent Agent
    │ 拆分为 N 个子任务
    ├→ Sub-agent 1 ──┐
    ├→ Sub-agent 2 ──┤→ 聚合结果
    └→ Sub-agent 3 ──┘
```

- 适合可并行的工作
- 使用者：Claude Code（sub-agent spawning）、LangGraph（Send API）
- 优点：快（并行执行）、每个子 agent 上下文小
- 缺点：需要好的任务拆分和结果聚合策略

### 6.2 选择建议

| 场景 | 推荐模式 |
|------|---------|
| 简单路由（如客服转接） | Handoff |
| 有明确流程的工作流 | Supervisor |
| 大量可并行子任务 | Fan-out |
| 复杂企业流程 | Hierarchical |
| 其实不需要多 agent | **单 Agent + 好工具**（Anthropic 建议） |

---

## 7. 前沿趋势与开放问题

### 7.1 当前趋势

**1. "少即是多"——单 agent 回归**

业界经验表明：大部分情况下，一个足够强的 agent + 丰富的工具 > 复杂的多 agent 编排。多 agent 引入的协调开销、上下文同步问题往往 > 分工带来的收益。

> Anthropic 的建议：先单 agent，遇到瓶颈再加 agent。

**2. MCP 成为基础设施**

2025 年 MCP 已被主流工具普遍采纳。如果你要构建工具集成，直接写 MCP Server。

**3. Handoff 成为多 agent 的共识原语**

OpenAI、Google、LangGraph 不约而同收敛到 handoff 作为多 agent 的基本交互方式。

**4. 长期记忆仍未解决**

没有框架有"开箱即用的完美记忆"。最佳实践是混合多种策略（compaction + 结构化 + RAG）。

**5. 评估（Eval）成为核心基础设施**

Agent 是非确定性系统，没有系统化的评估就无法知道改动是改善还是退化。评估框架（LangSmith、Braintrust 等）正在快速发展。

### 7.2 开放研究问题

| 问题 | 当前最佳方案 | 理想状态 |
|------|------------|---------|
| Agent 不知道自己不知道 | 提示工程 + 强制检索 | 自动 page fault |
| 记忆一致性（旧信息 vs 新信息） | 时间戳 + 手动更新 | 自动失效 + 版本控制 |
| 评估 agent 质量 | 任务特定 benchmark | 通用 agent 评估标准 |
| 成本控制（token 消耗） | 模型路由 + 缓存 | 自适应成本优化 |
| Thrashing 检测与预防 | 无标准方案 | 自动工作集分析 |

---

## 8. 关键论文与资源

### 核心论文

| 论文 | 年份 | 关键贡献 |
|------|------|---------|
| ReAct: Synergizing Reasoning and Acting | 2022 | 奠定 agent 循环基础 |
| Generative Agents: Interactive Simulacra of Human Behavior | 2023 | 记忆流 + 检索 + 反思机制 |
| **MemGPT: Towards LLMs as Operating Systems** | 2023 | **多级记忆、虚拟内存类比** |
| Cognitive Architectures for Language Agents (CoALA) | 2023 | 系统化认知架构分析 |
| Toolformer | 2023 | LLM 自主学习使用工具 |
| A Survey on the Memory Mechanism of LLM-based Agents | 2024 | 记忆机制综述 |

### 官方文档

- Anthropic Agent 指南: docs.anthropic.com/en/docs/build-with-claude/agentic
- OpenAI Agents SDK: github.com/openai/openai-agents-python
- LangGraph 文档: langchain-ai.github.io/langgraph/
- MCP 协议: modelcontextprotocol.io

### 推荐阅读顺序（针对你的目标）

1. **先读 MemGPT 论文**（arxiv: 2310.08560）——理解多级记忆的完整思路
2. **Generative Agents 论文**（arxiv: 2304.03442）——理解记忆检索评分机制
3. **CoALA 论文**（arxiv: 2309.02427）——建立认知架构的系统视角
4. **Anthropic Agent 指南**——理解工业界的实用主义方法论
5. **Letta 源码**（github.com/letta-ai/letta）——看多级记忆如何工程化实现

---

## 9. 选型建议

### 如果你想"先用现成的，跑起来再说"

```
简单场景:  OpenAI Agents SDK（最少概念、快速上手）
复杂工作流: LangGraph（灵活但需要自己编排）
多角色协作: CrewAI（开箱即用的团队模式）
记忆为核心: Letta（最完整的记忆管理）
```

### 如果你想"自研 agent 框架"

建议你的架构分层：

```
Layer 5: 应用层（具体业务逻辑）
Layer 4: 编排层（单 agent / 多 agent / 任务管理）
Layer 3: 记忆层（多级记忆管理 ← 你最感兴趣的部分）
Layer 2: 工具层（MCP 集成 + 自定义工具）
Layer 1: 模型层（LLM API 调用 + 结构化输出）
Layer 0: 基础设施（存储、检索、向量数据库）
```

**最小可行实现路径：**

1. 先搭 Layer 1（模型调用 + function calling）
2. 加 Layer 2（几个简单工具）
3. 实现 Layer 4 的 ReAct 循环（最小 agent loop）
4. **重点攻克 Layer 3**——多级记忆管理
5. 根据需要扩展到多 agent

---

## 附录：框架对比速查表

| 维度 | OpenAI SDK | Claude Code | LangGraph | CrewAI | AutoGen | ADK | Letta |
|------|-----------|-------------|-----------|--------|---------|-----|-------|
| 学习曲线 | 低 | N/A(产品) | 中高 | 低中 | 高 | 中 | 中 |
| 模型绑定 | OpenAI | Anthropic | 无 | 无 | 无 | Gemini优先 | 多模型 |
| 多 agent | Handoff | Sub-agent | 全模式 | Crew | Team | 树形 | 多agent |
| 记忆管理 | 无 | Compaction | 可选 | 内建4种 | 基础 | Session State | **完整分层** |
| 持久化 | 无 | 文件系统 | Checkpoint | DB | State save | Session | DB |
| 生产就绪 | 中 | 高 | 高 | 中 | 中 | 中高 | 中 |
| MCP 支持 | 计划中 | 原生 | 插件 | 部分 | 无 | 原生 | 部分 |

---

*下一步：当你读完这份文档并对各方向有了判断后，我们可以一起设计你自己的 agent 架构，特别是多级记忆系统的具体实现方案。*
