"""Baseline: 无记忆管理 — context 满了直接截断最早的消息。"""
from __future__ import annotations


class NoMemoryStrategy:
    """不做任何记忆管理，全靠 context window 原始容量。超出后从头截断。"""

    def __init__(self, max_tokens: int = 8000, tokens_per_message: int = 50):
        self.max_tokens = max_tokens
        self.tokens_per_message = tokens_per_message
        self._messages: list[dict[str, str]] = []
        self._total_tokens = 0

    def add_message(self, role: str, content: str) -> None:
        self._messages.append({"role": role, "content": content})
        est_tokens = len(content) // 4
        self._total_tokens += est_tokens

        # 超出容量时从头截断
        while self._estimate_context_tokens() > self.max_tokens and len(self._messages) > 2:
            self._messages.pop(0)

    def get_context(self, query: str) -> str:
        return "\n".join(f"{m['role']}: {m['content']}" for m in self._messages)

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def _estimate_context_tokens(self) -> int:
        return sum(len(m["content"]) // 4 for m in self._messages)

    def reset(self) -> None:
        self._messages.clear()
        self._total_tokens = 0
