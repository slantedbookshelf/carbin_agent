"""Durable local delivery of allowlisted task outcomes to the evolution inbox."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3


def deliver_pending(store, destination: Path, *, limit: int = 100) -> dict:
    """Commit to the inbox before acknowledging, so a retry can safely redeliver."""
    if not 1 <= limit <= 1000:
        raise ValueError("事件投递批量需要在 1 到 1000 之间")
    events = store.pending_evolution_events(limit)
    inserted = 0
    with closing(sqlite3.connect(destination, isolation_level=None)) as inbox, inbox:
        inbox.execute("BEGIN IMMEDIATE")
        tables = {row[0] for row in inbox.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if tables - {"evolution_inbox"}:
            raise ValueError("目标需要是独立的 Evolution 收件库或新文件")
        inbox.execute("CREATE TABLE IF NOT EXISTS evolution_inbox (event_id TEXT PRIMARY KEY, payload TEXT NOT NULL)")
        for event in events:
            payload = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            updated = inbox.execute("INSERT OR IGNORE INTO evolution_inbox VALUES (?,?)", (event["event_id"], payload))
            if updated.rowcount:
                inserted += 1
            else:
                previous = inbox.execute("SELECT payload FROM evolution_inbox WHERE event_id=?", (event["event_id"],)).fetchone()
                if previous != (payload,):
                    raise ValueError("收件库已有同一事件编号的不同内容")
    store.acknowledge_evolution_events([event["event_id"] for event in events])
    return {"selected": len(events), "inserted": inserted, "duplicates": len(events) - inserted}
