"""Baseline: 滑动窗口策略 — 只保留最近 N 条消息。"""
from __future__ import annotations


class SlidingWindowStrategy:
    """最简单的上下文管理：保留最近 N 条消息，其余丢弃。"""

    def __init__(self, window_size: int = 20, tokens_per_message: int = 50):
        self.window_size = window_size
        self.tokens_per_message = tokens_per_message
        self._messages: list[dict[str, str]] = []
        self._total_tokens = 0

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})
        self._total_tokens += len(content) // 4  # 粗略 token 估算

    def get_context(self, query: str) -> str:
        """返回当前可见的上下文。"""
        visible = self._messages[-self.window_size:]
        return "\n".join(f"{m['role']}: {m['content']}" for m in visible)

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def reset(self) -> None:
        self._messages.clear()
        self._total_tokens = 0
