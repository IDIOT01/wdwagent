from __future__ import annotations

from agent.llm import LLMClient
from agent.tools import MEMORY_TOOLS, ToolExecutor
from agent.prompt import build_system_prompt
from memory.manager import MemoryManager
from memory.monitor import MemoryMonitor, TurnStats
from memory.prefetch import PrefetchEngine
from memory.base import MemoryLevel


class AgentLoop:
    """ReAct 主循环：集成多级记忆系统的对话 agent。"""

    def __init__(self, config_path: str = "config.yaml"):
        self.llm = LLMClient(config_path)
        self.memory = MemoryManager(config_path)
        self.tools = ToolExecutor(self.memory)
        self.monitor = MemoryMonitor()
        self.prefetcher = PrefetchEngine(self.memory.l2, self.memory.l3)
        self.messages: list[dict] = []
        self._last_topic: str | None = None

    def chat(self, user_input: str) -> str:
        """处理一轮用户输入，返回 agent 的回复。"""
        turn = self.monitor.new_turn()
        turn_stats = TurnStats(
            turn=turn,
            timestamp=__import__("datetime").datetime.now().isoformat(),
        )

        self.messages.append({"role": "user", "content": user_input})

        # 在处理前，先将用户消息写入 L2 情景记忆
        self.memory.add_to_episodic(f"用户: {user_input}")

        # 话题预取：检测话题变化时主动拉取相关记忆
        topic_keywords = user_input[:20]
        if self._last_topic and topic_keywords != self._last_topic:
            prefetched = self.prefetcher.on_topic_change(topic_keywords)
            for entry in prefetched:
                if entry.importance > 0.5:
                    self.memory.promote(entry, MemoryLevel.L2_EPISODIC)
        self._last_topic = topic_keywords

        # 构建系统提示（注入当前记忆上下文）
        system = build_system_prompt(
            working_memory=self.memory.l1.render(),
            recent_memory=self._get_recent_memory_text(),
        )

        # ReAct 循环：可能多次工具调用
        max_iterations = 5
        for _ in range(max_iterations):
            response = self.llm.chat(
                messages=self.messages,
                system=system,
                tools=MEMORY_TOOLS,
            )
            turn_stats.input_tokens += response.input_tokens
            turn_stats.output_tokens += response.output_tokens

            if not response.has_tool_calls:
                # 最终回复
                assistant_content = response.content
                self.messages.append({"role": "assistant", "content": assistant_content})
                self.memory.add_to_episodic(f"助手: {assistant_content[:200]}")
                break

            # 处理工具调用
            tool_results = []
            for tool_call in response.tool_calls:
                result = self.tools.execute(tool_call["name"], tool_call["input"])
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": tool_call["id"],
                    "content": result,
                })

                # 记录命中统计
                if tool_call["name"] == "memory_search":
                    retriever_result = self.tools.retriever.search(tool_call["input"]["query"])
                    if retriever_result.hit_level:
                        level_attr = f"l{retriever_result.hit_level}_hit"
                        setattr(turn_stats, level_attr, True)
                    else:
                        turn_stats.miss = True

            # 将工具调用和结果追加到消息历史
            self.messages.append({
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["input"]}
                    for tc in response.tool_calls
                ] + ([{"type": "text", "text": response.content}] if response.content else []),
            })
            self.messages.append({"role": "user", "content": tool_results})
        else:
            assistant_content = "抱歉，我需要更多步骤来处理这个请求。"
            self.messages.append({"role": "assistant", "content": assistant_content})

        # 记录本轮统计
        turn_stats.evictions = self.memory.stats["evictions"] if turn == 1 else 0
        self.monitor.record_turn(turn_stats)

        return assistant_content

    def _get_recent_memory_text(self) -> str:
        recent = self.memory.l2.get_recent(limit=3)
        if not recent:
            return "[暂无近期记忆]"
        lines = []
        for entry in recent:
            lines.append(f"- {entry.display_content}")
        return "\n".join(lines)

    def run_interactive(self) -> None:
        """交互式命令行运行。"""
        print("多级记忆 Agent 已启动（输入 'quit' 退出，'stats' 查看统计）\n")
        while True:
            try:
                user_input = input("你: ").strip()
            except (EOFError, KeyboardInterrupt):
                break

            if not user_input:
                continue
            if user_input.lower() == "quit":
                break
            if user_input.lower() == "stats":
                self.monitor.print_summary()
                continue

            response = self.chat(user_input)
            print(f"\n助手: {response}\n")

        self.monitor.print_summary()
        self.memory.close()
        print("会话结束。")


if __name__ == "__main__":
    agent = AgentLoop()
    agent.run_interactive()
