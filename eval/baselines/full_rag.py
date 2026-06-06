"""Baseline: 全量 RAG — 所有消息都存入向量库，每轮检索 top-k。"""
from __future__ import annotations

import hashlib


class FullRAGStrategy:
    """所有历史消息都做 embedding 存储，每轮检索最相关的 top-k 条。

    这里用简化的 BM25 式关键词匹配模拟向量检索（避免评估时依赖外部服务）。
    """

    def __init__(self, top_k: int = 5, tokens_per_message: int = 50):
        self.top_k = top_k
        self.tokens_per_message = tokens_per_message
        self._store: list[dict[str, str]] = []
        self._total_tokens = 0

    def add_message(self, role: str, content: str) -> None:
        self._store.append({"role": role, "content": content})
        self._total_tokens += len(content) // 4

    def get_context(self, query: str) -> str:
        """基于关键词重叠的简化检索。"""
        if not self._store:
            return ""

        query_terms = set(query.lower().split())
        scored = []
        for msg in self._store:
            content_terms = set(msg["content"].lower().split())
            overlap = len(query_terms & content_terms)
            scored.append((overlap, msg))

        scored.sort(key=lambda x: x[0], reverse=True)
        top_results = scored[:self.top_k]

        # 额外 token 成本：每次检索的 embedding + 比较
        self._total_tokens += len(query) // 4  # 查询 embedding 成本

        relevant = [(score, msg) for score, msg in top_results if score > 0]
        if relevant:
            return "\n".join(f"{msg['role']}: {msg['content']}" for _, msg in relevant)
        return "\n".join(f"{msg['role']}: {msg['content']}" for _, msg in top_results[:3])

    def get_total_tokens(self) -> int:
        return self._total_tokens

    def reset(self) -> None:
        self._store.clear()
        self._total_tokens = 0
