from __future__ import annotations

from pathlib import Path

import chromadb
from chromadb.config import Settings

from memory.base import MemoryEntry, MemoryLevel


class ArchivalMemory:
    """L3: 长期记忆 — 向量数据库存储，支持语义检索，无容量上限。"""

    def __init__(
        self,
        persist_directory: str = "data/chroma",
        collection_name: str = "archival_memory",
        embedding_function=None,
    ):
        Path(persist_directory).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False),
        )

        kwargs = {"name": collection_name}
        if embedding_function:
            kwargs["embedding_function"] = embedding_function
        self._collection = self._client.get_or_create_collection(**kwargs)

    def add(self, entry: MemoryEntry) -> None:
        entry.level = MemoryLevel.L3_ARCHIVAL
        self._collection.upsert(
            ids=[entry.id],
            documents=[entry.content],
            metadatas=[{
                "summary": entry.summary or "",
                "importance": entry.importance,
                "timestamp": entry.timestamp.isoformat(),
                "last_access": entry.last_access.isoformat(),
                "access_count": entry.access_count,
            }],
        )

    def search(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        count = self._collection.count()
        if count == 0:
            return []
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, count),
        )

        entries = []
        if not results["ids"] or not results["ids"][0]:
            return entries

        for i, doc_id in enumerate(results["ids"][0]):
            meta = results["metadatas"][0][i]
            from datetime import datetime
            entry = MemoryEntry(
                id=doc_id,
                content=results["documents"][0][i],
                summary=meta.get("summary") or None,
                importance=meta.get("importance", 0.5),
                timestamp=datetime.fromisoformat(meta["timestamp"]),
                last_access=datetime.fromisoformat(meta["last_access"]),
                access_count=meta.get("access_count", 0),
                level=MemoryLevel.L3_ARCHIVAL,
            )
            entries.append(entry)

        return entries

    def get_by_id(self, entry_id: str) -> MemoryEntry | None:
        results = self._collection.get(ids=[entry_id])
        if not results["ids"]:
            return None
        meta = results["metadatas"][0]
        from datetime import datetime
        return MemoryEntry(
            id=entry_id,
            content=results["documents"][0],
            summary=meta.get("summary") or None,
            importance=meta.get("importance", 0.5),
            timestamp=datetime.fromisoformat(meta["timestamp"]),
            last_access=datetime.fromisoformat(meta["last_access"]),
            access_count=meta.get("access_count", 0),
            level=MemoryLevel.L3_ARCHIVAL,
        )

    def remove(self, entry_id: str) -> None:
        self._collection.delete(ids=[entry_id])

    @property
    def size(self) -> int:
        return self._collection.count()
