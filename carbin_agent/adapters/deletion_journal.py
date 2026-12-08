"""An append-only SQLite deletion journal kept separately from memory snapshots."""

from hashlib import sha256
import json
from pathlib import Path
import sqlite3


def deletion_journal_path(database: Path) -> Path:
    return database.with_name(f"{database.name}.deletions.sqlite3")


class DeletionJournal:
    def __init__(self, path: Path | None, store_id: str, *, create: bool) -> None:
        if path is not None and not create and not path.is_file():
            raise ValueError("找不到配套删除日志，请使用记忆恢复命令")
        self._db = sqlite3.connect(path if path is not None else ":memory:", isolation_level=None)
        try:
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS deletion_identity (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1), store_id TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS deletion_entries (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    scope TEXT NOT NULL, kind TEXT NOT NULL, value TEXT NOT NULL, chain_hash TEXT NOT NULL
                );
                COMMIT;
            """)
            self._db.execute("INSERT OR IGNORE INTO deletion_identity VALUES (1,?)", (store_id,))
            recorded = self._db.execute("SELECT store_id FROM deletion_identity WHERE singleton=1").fetchone()
            if recorded != (store_id,):
                raise ValueError("删除日志与记忆库不属于同一个存储")
        except BaseException:
            self.close()
            raise

    def append(self, entries: list[tuple[str, str, str]]) -> tuple[int, str]:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            sequence = self.head()
            anchor = self.anchor(sequence)
            for scope, kind, value in entries:
                anchor = sha256(json.dumps([anchor, scope, kind, value], ensure_ascii=False).encode()).hexdigest()
                row = self._db.execute("INSERT INTO deletion_entries (scope,kind,value,chain_hash) VALUES (?,?,?,?)",
                                       (scope, kind, value, anchor))
                sequence = row.lastrowid
            return sequence, anchor

    def head(self) -> int:
        return self._db.execute("SELECT COALESCE(MAX(seq),0) FROM deletion_entries").fetchone()[0]

    def anchor(self, sequence: int) -> str:
        if not sequence:
            return ""
        row = self._db.execute("SELECT chain_hash FROM deletion_entries WHERE seq=?", (sequence,)).fetchone()
        if row is None:
            raise ValueError("删除日志缺少记忆库记录的删除位置")
        return row[0]

    def after(self, watermark: int) -> list[tuple[int, str, str, str]]:
        return self._db.execute("SELECT seq,scope,kind,value FROM deletion_entries WHERE seq>? ORDER BY seq",
                                (watermark,)).fetchall()

    def close(self) -> None:
        self._db.close()
