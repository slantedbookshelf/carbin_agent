"""Maintain a local cabin memory database."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from time import monotonic, perf_counter, time

from .adapters.deletion_journal import deletion_journal_path
from .adapters.evolution_delivery import deliver_pending
from .adapters.memory_store import MemoryStore
from .adapters.personal_memory import _RETENTION_SECONDS


def _read_only(path: Path) -> sqlite3.Connection:
    path = path.resolve(strict=True)
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True, isolation_level=None)


def _copy_database(source: Path, destination: Path) -> None:
    deadline = monotonic() + 30

    def progress(_status: int, remaining: int, _total: int) -> None:
        if remaining and monotonic() >= deadline:
            raise TimeoutError("数据库备份等待超过 30 秒")

    with closing(_read_only(source)) as original, closing(sqlite3.connect(destination)) as copy:
        original.backup(copy, pages=128, progress=progress, sleep=0.05)


def _verify(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA quick_check").fetchall() != [("ok",)]:
        raise ValueError("数据库未通过 SQLite 一致性检查")
    if connection.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("数据库未通过外键检查")


def _verify_source(path: Path, *, snapshot: bool) -> tuple[str, int]:
    with closing(_read_only(path)) as connection:
        if not connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_schema'").fetchone():
            raise ValueError("输入文件不是座舱记忆库")
        meta = connection.execute("SELECT store_id,deletion_watermark,is_snapshot FROM memory_recovery_meta WHERE singleton=1").fetchone()
        if meta is None or bool(meta[2]) != snapshot:
            raise ValueError("恢复需要由 backup 生成的快照；备份和检查需要正在使用的记忆库")
        return meta[0], meta[1]


def _new_destination(path: Path) -> Path:
    target = path.absolute()
    if target.exists() or target.is_symlink():
        raise FileExistsError(f"目标已存在，请使用新文件：{target}")
    return target


def create_backup(database: Path, destination: Path) -> dict:
    """Take a consistent snapshot. The live deletion journal stays independent."""
    started = perf_counter()
    database = database.resolve(strict=True)
    destination = _new_destination(destination)
    with closing(_read_only(database)) as source:
        if not source.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='memory_schema'").fetchone():
            raise ValueError("输入文件不是座舱记忆库")
    # Opening an existing pre-Phase-3 store assigns its recovery identity and journal.
    with closing(MemoryStore(database)):
        pass
    _verify_source(database, snapshot=False)
    with TemporaryDirectory(prefix=".carbin-backup-", dir=destination.parent) as directory:
        staged = Path(directory) / "snapshot.sqlite3"
        _copy_database(database, staged)
        with closing(sqlite3.connect(staged)) as snapshot, snapshot:
            snapshot.execute("UPDATE memory_recovery_meta SET is_snapshot=1 WHERE singleton=1")
            _verify(snapshot)
        os.link(staged, destination)
    return {"snapshot": str(destination), "deletion_journal": str(deletion_journal_path(database)),
            "elapsed_ms": round((perf_counter() - started) * 1000, 2)}


def restore_backup(snapshot: Path, journal: Path, destination: Path) -> dict:
    """Restore into a new path and reap all deletions newer than the snapshot."""
    started = perf_counter()
    destination = _new_destination(destination)
    destination_journal = _new_destination(deletion_journal_path(destination))
    store_id, previous = _verify_source(snapshot, snapshot=True)
    with TemporaryDirectory(prefix=".carbin-restore-", dir=destination.parent) as directory:
        staged = Path(directory) / "restored.sqlite3"
        staged_journal = deletion_journal_path(staged)
        _copy_database(snapshot, staged)
        _copy_database(journal, staged_journal)
        with closing(sqlite3.connect(staged_journal)) as copied_journal:
            _verify(copied_journal)
            identity = copied_journal.execute("SELECT store_id FROM deletion_identity WHERE singleton=1").fetchone()
            if identity != (store_id,):
                raise ValueError("删除日志与备份快照不属于同一个存储")
            latest = copied_journal.execute("SELECT COALESCE(MAX(seq),0) FROM deletion_entries").fetchone()[0]
            if latest < previous:
                raise ValueError("删除日志早于备份记录的删除位置，请使用最新日志")
        with closing(sqlite3.connect(staged)) as copy, copy:
            copy.execute("UPDATE memory_recovery_meta SET is_snapshot=0 WHERE singleton=1")
        with closing(MemoryStore(staged)) as recovered:
            retired = recovered.prepare_restored_copy()
        with closing(_read_only(staged)) as check:
            _verify(check)
        _publish_memory_pair(staged, destination, destination_journal)
    return {"database": str(destination), "deletion_journal": str(destination_journal),
            "deletion_markers_applied": latest - previous, "tasks_archived": retired,
            "elapsed_ms": round((perf_counter() - started) * 1000, 2)}


def _publish_memory_pair(staged: Path, destination: Path, destination_journal: Path) -> None:
    staged_journal = deletion_journal_path(staged)
    os.link(staged_journal, destination_journal)
    try:
        os.link(staged, destination)
    except OSError:
        if destination_journal.exists() and destination_journal.samefile(staged_journal):
            destination_journal.unlink()
        raise


def migrate_legacy(source: Path, destination: Path) -> dict:
    """Preserve legacy history in a new database without assigning it to a driver."""
    destination = _new_destination(destination)
    journal = _new_destination(deletion_journal_path(destination))
    with TemporaryDirectory(prefix=".carbin-migrate-", dir=destination.parent) as directory:
        staged = Path(directory) / "migrated.sqlite3"
        _copy_database(source, staged)
        with closing(_read_only(staged)) as copy:
            _verify(copy)
            tables = {row[0] for row in copy.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if not {"trips", "runs", "conversations"}.issubset(tables) or "memory_schema" in tables:
                raise ValueError("迁移源需要是旧版座舱数据库")
            latest = copy.execute("SELECT state FROM trips ORDER BY rowid DESC LIMIT 1").fetchone()
            if latest and json.loads(latest[0])["status"] not in {"completed", "cancelled"}:
                raise ValueError("请先在旧版入口完成或取消当前行程")
        with closing(MemoryStore(staged, _import_legacy=True)):
            pass
        with closing(_read_only(staged)) as copy:
            _verify(copy)
        _publish_memory_pair(staged, destination, journal)
    return {"database": str(destination), "deletion_journal": str(journal)}


def check_database(database: Path, *, samples: int = 50) -> dict:
    if not 1 <= samples <= 1000:
        raise ValueError("查询样本数需要在 1 到 1000 之间")
    _verify_source(database, snapshot=False)
    clock = time()
    with closing(_read_only(database)) as connection:
        _verify(connection)
        scope = connection.execute("SELECT scope FROM memory_tasks ORDER BY updated_at DESC LIMIT 1").fetchone()
        elapsed = []
        for _ in range(samples):
            started = perf_counter()
            connection.execute("SELECT task_id,status,run_id FROM memory_tasks WHERE scope=? AND domain='navigation' "
                               "AND status NOT IN ('COMPLETED','FAILED','CANCELLED','EXPIRED') "
                               "ORDER BY updated_at DESC LIMIT 30", scope or ("",)).fetchall()
            elapsed.append((perf_counter() - started) * 1000)
        expired = connection.execute("SELECT COUNT(*),MIN(expires_at) FROM personal_episodes WHERE expires_at<=?", (clock,)).fetchone()
        evidence = connection.execute("SELECT COUNT(*) FROM personal_evidence WHERE observed_at<=?", (clock - _RETENTION_SECONDS,)).fetchone()[0]
        waiting = connection.execute("SELECT COUNT(*) FROM memory_tasks WHERE reason IN ('receipt','submitted') "
                                     "AND status IN ('WAITING_EVENT','PAUSED')").fetchone()[0]
        pending_events = connection.execute("SELECT COUNT(*) FROM memory_evolution_outbox WHERE delivered_at IS NULL").fetchone()[0]
    elapsed.sort()
    return {"integrity": "ok", "samples": samples, "active_task_query_p95_ms": round(elapsed[math.ceil(samples * .95) - 1], 3),
            "expired_episodes": expired[0], "oldest_expiry_lag_seconds": round(clock - expired[1]) if expired[1] else 0,
            "expired_evidence": evidence, "tasks_awaiting_reconciliation": waiting, "pending_evolution_events": pending_events}


def main() -> int:
    parser = argparse.ArgumentParser(description="车端记忆 SQLite 维护")
    commands = parser.add_subparsers(dest="command", required=True)
    backup = commands.add_parser("backup", help="生成一致性快照")
    backup.add_argument("database", type=Path)
    backup.add_argument("snapshot", type=Path)
    restore = commands.add_parser("restore", help="使用最新删除日志恢复到新文件")
    restore.add_argument("snapshot", type=Path)
    restore.add_argument("database", type=Path)
    restore.add_argument("--deletion-journal", required=True, type=Path)
    migrate = commands.add_parser("migrate-legacy", help="复制旧版座舱数据库并初始化工作记忆")
    migrate.add_argument("source", type=Path)
    migrate.add_argument("database", type=Path)
    check = commands.add_parser("check", help="检查数据库、查询基线和清理积压")
    check.add_argument("database", type=Path)
    check.add_argument("--samples", default=50, type=int)
    deliver = commands.add_parser("deliver-events", help="将脱敏任务结果投递到本地 Evolution 收件库")
    deliver.add_argument("database", type=Path)
    deliver.add_argument("inbox", type=Path)
    deliver.add_argument("--limit", default=100, type=int)
    args = parser.parse_args()
    try:
        if args.command == "backup":
            result = create_backup(args.database, args.snapshot)
        elif args.command == "restore":
            result = restore_backup(args.snapshot, args.deletion_journal, args.database)
        elif args.command == "migrate-legacy":
            result = migrate_legacy(args.source, args.database)
        elif args.command == "deliver-events":
            _verify_source(args.database, snapshot=False)
            with closing(MemoryStore(args.database)) as store:
                result = deliver_pending(store, args.inbox, limit=args.limit)
        else:
            result = check_database(args.database, samples=args.samples)
    except (OSError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"记忆维护失败：{error}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
