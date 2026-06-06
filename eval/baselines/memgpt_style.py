"""Baseline: MemGPT 风格 — FIFO 驱逐 + 简化的分层存储。"""
from __future__ import annotations

from collections import deque


class MemGPTStyleStrategy:
    """简化版 MemGPT：FIFO 消息缓冲 + 摘要 + 外部存储检索。

    与我们的多级记忆相比：
    - 只有 FIFO 驱逐（无 importance/LRU）
    - 无预取机制
    - 无晋升机制（被驱逐后不会自动回来）
    """

    def __init__(
        self,
        buffer_size: int = 20,
        tokens_per_message: int = 50,
    ):
        self.buffer_size = buffer_size
        self.tokens_per_message = tokens_per_message
        self._buffer: deque[dict[str, str]] = deque(maxlen=buffer_size)
        self._archive: list[dict[str, str]] = []
        self._working_context: dict[str, str] = {}
        self._total_tokens = 0

    def add_message(self, role: str, content: str) -> None:
        msg = {"role": role, "content": content}
        self._total_tokens += len(content) // 4

        if len(self._buffer) >= self.buffer_size:
            # FIFO 驱逐：最早的消息移到 archive
            evicted = self._buffer[0]
            self._archive.append(evicted)

        self._buffer.append(msg)

    def get_context(self, query: str) -> str:
        """返回：工作上下文 + 缓冲区 + 从 archive 检索的相关内容。"""
        parts = []

        # 工作上下文（类似 MemGPT 的 core memory）
        if self._working_context:
            parts.append("Working Memory: " + str(self._working_context))

        # 当前缓冲区
        buffer_text = "\n".join(f"{m['role']}: {m['content']}" for m in self._buffer)
        parts.append(buffer_text)

        # 从 archive 中简单检索
        if self._archive:
            query_lower = query.lower()
            relevant = [
                m for m in self._archive
                if any(term in m["content"].lower() for term in query_lower.split())
            ][:3]
            if relevant:
                archive_text = "\n".join(f"[archived] {m['role']}: {m['content']}" for m in relevant)
                parts.append(archive_text)
            # 检索成本
            self._total_tokens += len(query) // 4

        return "\n".join(parts)

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def reset(self) -> None:
        self._buffer.clear()
        self._archive.clear()
        self._working_context.clear()
        self._total_tokens = 0
