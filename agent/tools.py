from __future__ import annotations

from typing import Any

MEMORY_TOOLS = [
    {
        "name": "memory_search",
        "description": "搜索记忆系统中的信息。当你不确定之前讨论过的内容时使用。",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "搜索关键词或问题",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_save",
        "description": "将重要信息保存到长期记忆。用于保存用户偏好、关键决定、重要事实等。",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "要保存的信息内容",
                },
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_update_working",
        "description": "更新工作记忆中的关键事实。用于记住当前最重要的上下文信息。",
        "input_schema": {
            "type": "object",
            "properties": {
                "key": {
                    "type": "string",
                    "description": "记忆的键名（如 user_name, current_task, preference）",
                },
                "value": {
                    "type": "string",
                    "description": "要存储的值",
                },
            },
            "required": ["key", "value"],
        },
    },
]


class ToolExecutor:
    """工具执行器：处理 agent 的工具调用请求。"""

    def __init__(self, memory_manager):
        self.memory_manager = memory_manager
        from memory.retrieval import CascadeRetriever
        self.retriever = CascadeRetriever(
            l1=memory_manager.l1,
            l2=memory_manager.l2,
            l3=memory_manager.l3,
        )

    def execute(self, tool_name: str, tool_input: dict[str, Any]) -> str:
        if tool_name == "memory_search":
            return self._memory_search(tool_input["query"])
        elif tool_name == "memory_save":
            return self._memory_save(tool_input["content"])
        elif tool_name == "memory_update_working":
            return self._memory_update_working(tool_input["key"], tool_input["value"])
        else:
            return f"未知工具: {tool_name}"

    def _memory_search(self, query: str) -> str:
        result = self.retriever.search(query)
        if not result.hit:
            return "未找到相关记忆。"

        # 晋升：从 L3 命中的高频/高重要性条目提升到 L2
        from memory.base import MemoryLevel
        if result.hit_level == MemoryLevel.L3_ARCHIVAL:
            for entry in result.entries:
                if entry.access_count >= 2 or entry.importance > 0.6:
                    self.memory_manager.promote(entry, MemoryLevel.L2_EPISODIC)

        level_names = {1: "工作记忆", 2: "情景记忆", 3: "长期记忆"}
        level_name = level_names.get(result.hit_level, "未知")
        lines = [f"从{level_name}中找到 {len(result.entries)} 条相关记忆："]
        for entry in result.entries:
            lines.append(f"- {entry.display_content}")
        return "\n".join(lines)

    def _memory_save(self, content: str) -> str:
        self.memory_manager.add_to_archival(content)
        return f"已保存到长期记忆: {content[:50]}..."

    def _memory_update_working(self, key: str, value: str) -> str:
        if self.memory_manager.l1.get(key):
            self.memory_manager.l1.update(key, value)
            return f"已更新工作记忆: {key} = {value}"
        else:
            self.memory_manager.add_to_working(key, value)
            return f"已添加到工作记忆: {key} = {value}"
