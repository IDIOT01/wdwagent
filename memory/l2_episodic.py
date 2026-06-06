from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from memory.base import MemoryEntry, MemoryLevel


class EpisodicMemory:
    """L2: 情景缓冲 — 近期对话历史，支持关键词和时间范围检索。"""

    def __init__(self, db_path: str = "data/episodic.db", max_entries: int = 50):
        self.max_entries = max_entries
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path)
        self._init_db()

    def _init_db(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                summary TEXT,
                importance REAL DEFAULT 0.5,
                timestamp TEXT NOT NULL,
                last_access TEXT NOT NULL,
                access_count INTEGER DEFAULT 0,
                metadata TEXT DEFAULT '{}'
            )
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_timestamp ON episodes(timestamp)
        """)
        self._conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_importance ON episodes(importance)
        """)
        self._conn.commit()

    def add(self, entry: MemoryEntry) -> list[MemoryEntry]:
        """添加记忆条目，返回因容量溢出而被驱逐的条目列表。"""
        entry.level = MemoryLevel.L2_EPISODIC
        self._conn.execute(
            """INSERT OR REPLACE INTO episodes
               (id, content, summary, importance, timestamp, last_access, access_count, metadata)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                entry.id,
                entry.content,
                entry.summary,
                entry.importance,
                entry.timestamp.isoformat(),
                entry.last_access.isoformat(),
                entry.access_count,
                json.dumps(entry.metadata),
            ),
        )
        self._conn.commit()

        evicted = []
        while self.size > self.max_entries:
            removed = self._evict_one()
            if removed:
                evicted.append(removed)
            else:
                break
        return evicted

    def search_by_keyword(self, keyword: str, limit: int = 5) -> list[MemoryEntry]:
        # 先用原始关键词精确匹配
        cursor = self._conn.execute(
            """SELECT * FROM episodes WHERE content LIKE ?
               ORDER BY timestamp DESC LIMIT ?""",
            (f"%{keyword}%", limit),
        )
        results = [self._row_to_entry(row) for row in cursor.fetchall()]

        # 精确匹配不够时，用 jieba 分词做扩展搜索
        if len(results) < limit:
            try:
                import jieba
                tokens = [t for t in jieba.cut(keyword) if len(t) > 1]
                for token in tokens:
                    if len(results) >= limit:
                        break
                    seen_ids = {e.id for e in results}
                    cursor = self._conn.execute(
                        """SELECT * FROM episodes WHERE content LIKE ?
                           ORDER BY timestamp DESC LIMIT ?""",
                        (f"%{token}%", limit - len(results)),
                    )
                    for row in cursor.fetchall():
                        entry = self._row_to_entry(row)
                        if entry.id not in seen_ids:
                            results.append(entry)
            except ImportError:
                pass

        for entry in results:
            self._touch(entry.id)
        return results

    def search_by_time(
        self, start: datetime, end: datetime, limit: int = 10
    ) -> list[MemoryEntry]:
        cursor = self._conn.execute(
            """SELECT * FROM episodes
               WHERE timestamp BETWEEN ? AND ?
               ORDER BY timestamp DESC LIMIT ?""",
            (start.isoformat(), end.isoformat(), limit),
        )
        return [self._row_to_entry(row) for row in cursor.fetchall()]

    def get_recent(self, limit: int = 10) -> list[MemoryEntry]:
        cursor = self._conn.execute(
            "SELECT * FROM episodes ORDER BY timestamp DESC LIMIT ?",
            (limit,),
        )
        return [self._row_to_entry(row) for row in cursor.fetchall()]

    def get_by_id(self, entry_id: str) -> MemoryEntry | None:
        cursor = self._conn.execute(
            "SELECT * FROM episodes WHERE id = ?", (entry_id,)
        )
        row = cursor.fetchone()
        if row:
            entry = self._row_to_entry(row)
            self._touch(entry.id)
            return entry
        return None

    def remove(self, entry_id: str) -> bool:
        self._conn.execute("DELETE FROM episodes WHERE id = ?", (entry_id,))
        self._conn.commit()
        return self._conn.total_changes > 0

    def _evict_one(self) -> MemoryEntry | None:
        """驱逐重要性最低且最旧的条目。"""
        cursor = self._conn.execute(
            """SELECT * FROM episodes
               ORDER BY importance ASC, timestamp ASC LIMIT 1"""
        )
        row = cursor.fetchone()
        if row:
            entry = self._row_to_entry(row)
            self._conn.execute("DELETE FROM episodes WHERE id = ?", (entry.id,))
            self._conn.commit()
            return entry
        return None

    def _touch(self, entry_id: str) -> None:
        self._conn.execute(
            """UPDATE episodes SET last_access = ?, access_count = access_count + 1
               WHERE id = ?""",
            (datetime.now().isoformat(), entry_id),
        )
        self._conn.commit()

    def _row_to_entry(self, row: tuple) -> MemoryEntry:
        return MemoryEntry(
            id=row[0],
            content=row[1],
            summary=row[2],
            importance=row[3],
            timestamp=datetime.fromisoformat(row[4]),
            last_access=datetime.fromisoformat(row[5]),
            access_count=row[6],
            metadata=json.loads(row[7]),
            level=MemoryLevel.L2_EPISODIC,
        )

    @property
    def size(self) -> int:
        cursor = self._conn.execute("SELECT COUNT(*) FROM episodes")
        return cursor.fetchone()[0]

    def close(self) -> None:
        self._conn.close()
