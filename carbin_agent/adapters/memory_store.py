"""Durable working memory for the cabin simulator."""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from time import time
from uuid import NAMESPACE_URL, uuid4, uuid5

from .deletion_journal import DeletionJournal, deletion_journal_path
from .sqlite_store import Run, SqliteStore, StoreConflict, _encode
from .personal_memory import PersonalMemory
from ..cabin.domain import SongRequest, Trip, VEHICLE_WINDOW_LABELS
from ..cabin.vehicle import validate_vehicle_action


@dataclass(frozen=True)
class Session:
    session_id: str
    scope: str


_TRACE_TURN: ContextVar[tuple[Session, str] | None] = ContextVar("memory_trace_turn", default=None)
_NAVIGATION_CLAIM: ContextVar[tuple[object, str, str, str] | None] = ContextVar("memory_navigation_claim", default=None)
VEHICLE_FOCUS_TTL_SECONDS = 300
_VEHICLE_FIELD_LABELS = {
    "climate.temperature_c": "空调目标温度",
    "climate.on": "空调开关",
    **{f"windows.{window}": f"{label}开度" for window, label in VEHICLE_WINDOW_LABELS.items()},
}
_DEMO_PLACES = frozenset({"公司", "超市", "家", "商场", "学校", "医院", "机场", "火车站", "充电站"})
_FRAME_NAMES = {"song_title": "歌曲名称", "song_version": "歌曲版本", "climate_temperature": "空调目标温度",
                "personal_choice": "个人记忆候选"}
_MEMORY_TYPES = {"episode": "episodic", "entity": "semantic", "preference": "preference"}
_PUBLIC_FAILURE_CODES = {"place_confirmation_required", "security_denied", "rework_limit", "choice_invalid", "failed"}
_STATUS_LABELS = {"CREATED": "已建档", "READY": "待执行", "RUNNING": "执行中", "WAITING_EVENT": "等待事件",
                  "WAITING_USER": "等待确认", "WAITING": "等待事件", "PAUSED": "已暂停", "COMPLETED": "已完成",
                  "FAILED": "失败", "CANCELLED": "已取消", "EXPIRED": "已过期", "PENDING": "待执行"}
_EVENT_LABELS = {"leg_started": "保存当前路段", "route_confirmed": "保存路线确认与到站等待", "arrived": "保存到站结果",
                 "continuation_confirmed": "保存续程确认", "music_started": "保存播放任务执行状态",
                 "music_result": "保存播放任务结果", "paused": "保存暂停状态", "resumed": "保存恢复状态",
                 "current_stop_replaced": "保存当前路段改线", "cancel_requested": "保存取消请求",
                 "navigation_stopped": "保存导航停止结果", "receipt_pending": "保存待核对回执状态"}


def _visible_route(goals: list[str]) -> str:
    return " → ".join(goal if goal in _DEMO_PLACES else f"站点 {index}（地点已隐藏）"
                      for index, goal in enumerate(goals, 1))


TERMINAL = frozenset({"COMPLETED", "CANCELLED", "FAILED", "EXPIRED"})
TRANSITIONS = {
    "CREATED": {"READY", "FAILED", "EXPIRED"},
    "READY": {"RUNNING", "PAUSED", "FAILED", "CANCELLED", "EXPIRED"},
    "RUNNING": {"WAITING_EVENT", "WAITING_USER", "PAUSED", "COMPLETED", "FAILED", "EXPIRED", "CANCELLED"},
    "WAITING_EVENT": {"RUNNING", "WAITING_USER", "PAUSED", "COMPLETED", "CANCELLED", "FAILED", "EXPIRED"},
    "WAITING_USER": {"READY", "RUNNING", "CANCELLED", "PAUSED", "EXPIRED"},
    "PAUSED": {"WAITING_EVENT", "WAITING_USER", "RUNNING", "CANCELLED", "FAILED", "EXPIRED"},
}


class RunLeaseLost(StoreConflict):
    """A worker has lost authority to write results or dispatch navigation."""


class MemoryStore(SqliteStore):
    def __init__(self, path, *, clock=time, _import_legacy: bool = False) -> None:
        super().__init__(path, memory_mode=True, accept_legacy_data=_import_legacy)
        self._deletion_journal: DeletionJournal | None = None
        self.clock = clock
        self.database_name = "内存数据库" if str(path) == ":memory:" else Path(path).name
        try:
            self._db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS memory_schema (version INTEGER PRIMARY KEY CHECK (version = 1));
                INSERT OR IGNORE INTO memory_schema VALUES (1);
                CREATE TABLE IF NOT EXISTS memory_recovery_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    store_id TEXT NOT NULL, deletion_watermark INTEGER NOT NULL DEFAULT 0, deletion_anchor TEXT NOT NULL DEFAULT '',
                    journal_ready INTEGER NOT NULL DEFAULT 0 CHECK (journal_ready IN (0,1)),
                    is_snapshot INTEGER NOT NULL DEFAULT 0 CHECK (is_snapshot IN (0,1))
                );
                CREATE TABLE IF NOT EXISTS memory_sessions (
                    session_id TEXT PRIMARY KEY, scope TEXT NOT NULL, token_hash TEXT NOT NULL UNIQUE,
                    expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_frames (
                    session_id TEXT NOT NULL REFERENCES memory_sessions(session_id),
                    kind TEXT NOT NULL, slots TEXT NOT NULL, expires_at REAL NOT NULL,
                    PRIMARY KEY (session_id, kind)
                );
                CREATE TABLE IF NOT EXISTS memory_vehicle_focus (
                    session_id TEXT PRIMARY KEY REFERENCES memory_sessions(session_id),
                    source_turn_id TEXT NOT NULL, source_turn_seq INTEGER NOT NULL,
                    receipts_by_field TEXT NOT NULL, expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS memory_requests (
                    session_id TEXT NOT NULL REFERENCES memory_sessions(session_id),
                    request_id TEXT NOT NULL, digest TEXT NOT NULL, reply TEXT,
                    PRIMARY KEY (session_id, request_id)
                );
                CREATE TABLE IF NOT EXISTS memory_tasks (
                    task_id TEXT PRIMARY KEY, scope TEXT NOT NULL,
                    session_id TEXT NOT NULL REFERENCES memory_sessions(session_id),
                    parent_task_id TEXT REFERENCES memory_tasks(task_id), priority INTEGER NOT NULL DEFAULT 0,
                    domain TEXT NOT NULL, goal TEXT NOT NULL, status TEXT NOT NULL, reason TEXT,
                    current_step INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL DEFAULT 0,
                    run_id TEXT REFERENCES runs(task_id), lease_token TEXT, lease_until REAL,
                    created_at REAL NOT NULL, updated_at REAL NOT NULL, expires_at REAL NOT NULL, completed_at REAL
                );
                CREATE INDEX IF NOT EXISTS memory_tasks_by_scope ON memory_tasks(scope, domain, status, updated_at);
                CREATE UNIQUE INDEX IF NOT EXISTS memory_one_navigation ON memory_tasks(domain)
                    WHERE domain = 'navigation' AND status NOT IN ('COMPLETED','FAILED','CANCELLED','EXPIRED');
                CREATE UNIQUE INDEX IF NOT EXISTS memory_one_music_dispatch ON memory_tasks(domain)
                    WHERE domain = 'music' AND status = 'RUNNING';
                CREATE TABLE IF NOT EXISTS memory_steps (
                    task_id TEXT NOT NULL REFERENCES memory_tasks(task_id), position INTEGER NOT NULL,
                    goal TEXT NOT NULL, status TEXT NOT NULL, run_id TEXT UNIQUE REFERENCES runs(task_id),
                    PRIMARY KEY (task_id, position)
                );
                CREATE TABLE IF NOT EXISTS memory_events (
                    task_id TEXT NOT NULL REFERENCES memory_tasks(task_id), version INTEGER NOT NULL,
                    kind TEXT NOT NULL, detail TEXT NOT NULL, at REAL NOT NULL,
                    PRIMARY KEY (task_id, version)
                );
                CREATE TABLE IF NOT EXISTS memory_progress (
                    run_id TEXT PRIMARY KEY REFERENCES runs(task_id), remaining_m INTEGER NOT NULL CHECK(remaining_m >= 0)
                );
                CREATE TABLE IF NOT EXISTS memory_audit (
                    id INTEGER PRIMARY KEY, session_id TEXT NOT NULL REFERENCES memory_sessions(session_id),
                    turn_id TEXT, task_id TEXT REFERENCES memory_tasks(task_id),
                    direction TEXT NOT NULL CHECK (direction IN ('read','write','live','reuse')),
                    component TEXT NOT NULL, title TEXT NOT NULL, fields TEXT NOT NULL, at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS memory_audit_by_session ON memory_audit(session_id, id DESC);
                CREATE INDEX IF NOT EXISTS memory_audit_by_task ON memory_audit(task_id, id DESC);
                CREATE INDEX IF NOT EXISTS memory_audit_by_time ON memory_audit(at);
                CREATE TABLE IF NOT EXISTS memory_evolution_outbox (
                    event_id TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at REAL NOT NULL, delivered_at REAL
                );
                CREATE INDEX IF NOT EXISTS memory_evolution_pending ON memory_evolution_outbox(delivered_at,created_at);
                COMMIT;
            """)
            self.personal = PersonalMemory(self._db, self._write, self.clock, self._persist_deletions)
            journal_path = None if str(path) == ":memory:" else deletion_journal_path(Path(path).resolve())
            with self._write():
                self._db.execute("INSERT OR IGNORE INTO memory_recovery_meta (singleton,store_id) VALUES (1,?)",
                                 (uuid4().hex,))
            with self._write():
                meta = self._recovery_meta()
                if meta["is_snapshot"]:
                    raise ValueError("此文件是备份快照，请先通过记忆恢复命令生成可运行副本")
                self._deletion_journal = DeletionJournal(journal_path, meta["store_id"], create=not meta["journal_ready"])
                if not meta["journal_ready"] and not self._deletion_journal.head():
                    legacy_marks = [tuple(row) for row in self._db.execute("SELECT scope,kind,digest FROM personal_tombstones")]
                    self._persist_deletions(legacy_marks)
                self._reconcile_deletions()
                if not meta["journal_ready"]:
                    self._db.execute("UPDATE memory_recovery_meta SET journal_ready=1 WHERE singleton=1")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            if self._deletion_journal is not None:
                self._deletion_journal.close()
        finally:
            super().close()

    def _recovery_meta(self) -> sqlite3.Row:
        return self._db.execute("SELECT * FROM memory_recovery_meta WHERE singleton=1").fetchone()

    def _persist_deletions(self, markers: list[tuple[str, str, str]]) -> None:
        if markers:
            # Publish the deletion before committing the mutation to the main database.
            watermark, anchor = self._deletion_journal.append(markers)
            self._db.execute("UPDATE memory_recovery_meta SET deletion_watermark=?,deletion_anchor=? WHERE singleton=1",
                             (watermark, anchor))

    def _reconcile_deletions(self) -> int:
        meta = self._recovery_meta()
        watermark = meta["deletion_watermark"]
        if self._deletion_journal.head() < watermark:
            raise ValueError("删除日志早于记忆库保存的删除位置，请使用最新日志")
        if self._deletion_journal.anchor(watermark) != meta["deletion_anchor"]:
            raise ValueError("删除日志与记忆库记录的删除历史不一致")
        pending = self._deletion_journal.after(watermark)
        if pending:
            self.personal.apply_deletions([(scope, kind, value) for _, scope, kind, value in pending])
            self.personal.clean_recovered_entities()
            for scope in {row[1] for row in pending}:
                self._db.execute("DELETE FROM memory_audit WHERE component IN ('episode','entity','preference') "
                                 "AND session_id IN (SELECT session_id FROM memory_sessions WHERE scope=?)", (scope,))
            latest = pending[-1][0]
            self._db.execute("UPDATE memory_recovery_meta SET deletion_watermark=?,deletion_anchor=? WHERE singleton=1",
                             (latest, self._deletion_journal.anchor(latest)))
        return len(pending)

    def prepare_restored_copy(self) -> int:
        """Retire old actions and sessions in a new restored database."""
        with self._write():
            old_tasks = self._db.execute("SELECT * FROM memory_tasks WHERE status NOT IN "
                                         "('COMPLETED','FAILED','CANCELLED','EXPIRED')").fetchall()
            for task in old_tasks:
                self._transition(task, "EXPIRED", "restored_snapshot", reason="restored_snapshot")
            self._db.execute("UPDATE memory_tasks SET lease_token=NULL,lease_until=NULL WHERE lease_token IS NOT NULL")
            for run in self.pending_runs():
                self._finish_run(run, "superseded", "已随旧备份归档，请在恢复后的座舱重新发起行程",
                                 reason_code="restored_snapshot")
            trip = self.get_trip()
            if trip and trip.status in {"active", "cancelling"}:
                archived = replace(trip, status="cancelled", applied_revision=None, applied_stops=())
                self._save_trip(trip, archived, None, 30, 40, None)
            self._db.execute("UPDATE memory_sessions SET expires_at=0")
            self._db.execute("DELETE FROM memory_frames")
            self._db.execute("DELETE FROM memory_vehicle_focus")
            self._db.execute("DELETE FROM memory_requests")
            self._db.execute("DELETE FROM media_choices")
            self.personal.prune()
            return len(old_tasks)

    @contextmanager
    def navigation_claim(self, task_id: str, run_id: str, token: str):
        marker = _NAVIGATION_CLAIM.set((self, task_id, run_id, token))
        try:
            yield
        finally:
            _NAVIGATION_CLAIM.reset(marker)

    @contextmanager
    def _write(self):
        with super()._write():
            claim = _NAVIGATION_CLAIM.get()
            if claim and claim[0] is self and not self._db.execute(
                "SELECT 1 FROM memory_tasks WHERE task_id=? AND run_id=? AND lease_token=? AND lease_until>?",
                (*claim[1:], self.clock()),
            ).fetchone():
                raise RunLeaseLost("导航执行租约已失效")
            if self._deletion_journal and self._deletion_journal.head() != self._recovery_meta()["deletion_watermark"]:
                self._reconcile_deletions()
            yield

    @contextmanager
    def trace_turn(self, session: Session, turn_id: str | None):
        token = _TRACE_TURN.set((session, turn_id) if turn_id is not None else None)
        try:
            yield
        finally:
            _TRACE_TURN.reset(token)

    def _trace(self, direction: str, component: str, title: str, fields: dict, *, session: Session | None = None,
               task=None) -> None:
        context = _TRACE_TURN.get()
        owner = Session(task["session_id"], task["scope"]) if task is not None else session
        if context and owner and context[0].scope == owner.scope:
            trace_session, turn_id = context
        elif task is not None:
            trace_session, turn_id = owner, None
        else:
            return
        self._db.execute(
            "INSERT INTO memory_audit (session_id, turn_id, task_id, direction, component, title, fields, at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            (trace_session.session_id, turn_id, task["task_id"] if task is not None else None,
             direction, component, title, _encode(fields), self.clock()),
        )

    def record_trace(self, session: Session, direction: str, component: str, title: str, fields: dict,
                     *, task_id: str | None = None) -> None:
        with self._write():
            self._trace(direction, component, title, fields, session=session,
                        task=self._task(session, task_id) if task_id else None)

    def record_navigation_match(self, session: Session, task: dict, reason: str) -> None:
        position = task["current_step"]
        fields = {"任务状态": _STATUS_LABELS[task["status"]], "任务版本": task["version"], "匹配依据": reason}
        if position < len(task["steps"]):
            goal = task["steps"][position]["goal"]
            fields.update({"步骤序号": position + 1, "站点": goal if goal in _DEMO_PLACES else "地点已隐藏"})
        self.record_trace(session, "read", "task", "采用活跃导航任务", fields, task_id=task["task_id"])

    def memory_audit(self, session: Session) -> dict:
        self.require_session(session)
        rows = self._db.execute(
            "WITH visible AS ("
            " SELECT a.*, NULL AS domain, NULL AS goal FROM memory_audit a WHERE a.session_id=? AND a.task_id IS NULL"
            " UNION ALL"
            " SELECT a.*, t.domain, t.goal FROM memory_tasks t JOIN memory_audit a ON a.task_id=t.task_id WHERE t.scope=?"
            ") SELECT * FROM visible ORDER BY id DESC LIMIT 80",
            (session.session_id, session.scope),
        ).fetchall()
        entries = []
        for row in rows:
            entry = dict(row)
            entry.pop("session_id")
            entry["fields"] = json.loads(entry["fields"])
            entry["memory_type"] = None if row["direction"] == "live" else _MEMORY_TYPES.get(row["component"], "working")
            goal = entry.pop("goal")
            if row["domain"] == "navigation":
                entry["task_label"] = _visible_route(goal.split(" → "))
            elif row["domain"] == "music":
                entry["task_label"] = goal[:80]
            entries.append(entry)
        return {"database": {"engine": "SQLite", "name": self.database_name}, "entries": entries}

    @staticmethod
    def _frame_fields(kind: str, slots: dict) -> dict:
        fields = {"等待输入": _FRAME_NAMES[kind]}
        if kind == "song_title" and slots.get("artist"):
            fields["歌手"] = slots["artist"][:80]
        if kind == "climate_temperature" and slots.get("source_turn_id"):
            fields["来源话轮"] = slots["source_turn_id"]
        return fields

    def open_session(self, driver: str | None = None) -> tuple[Session, str]:
        session_id, token = uuid4().hex, uuid4().hex + uuid4().hex
        scope = f"driver:{driver}" if driver else f"guest:{session_id}"
        with self._write():
            self._db.execute("INSERT INTO memory_sessions VALUES (?, ?, ?, ?)",
                             (session_id, scope, sha256(token.encode()).hexdigest(), self.clock() + 86400))
        return Session(session_id, scope), token

    def session(self, token: str) -> Session | None:
        row = self._db.execute(
            "SELECT session_id, scope FROM memory_sessions WHERE token_hash = ? AND expires_at > ?",
            (sha256(token.encode()).hexdigest(), self.clock()),
        ).fetchone()
        return Session(**dict(row)) if row else None

    def revoke_session(self, session: Session) -> None:
        with self._write():
            now = self.clock()
            self._db.execute("UPDATE memory_sessions SET expires_at=? WHERE session_id=?", (now, session.session_id))
            self._db.execute("DELETE FROM memory_frames WHERE session_id=?", (session.session_id,))
            self._db.execute("DELETE FROM memory_vehicle_focus WHERE session_id=?", (session.session_id,))
            self._db.execute("DELETE FROM conversation_turns WHERE conversation_id=?", (session.session_id,))
            if session.scope.startswith("guest:"):
                self._db.execute("UPDATE memory_tasks SET expires_at=? WHERE scope=?", (now, session.scope))

    def require_session(self, session: Session) -> None:
        if not self._db.execute("SELECT 1 FROM memory_sessions WHERE session_id=? AND scope=? AND expires_at> ?",
                                (session.session_id, session.scope, self.clock())).fetchone():
            raise PermissionError("该会话已失效")

    def begin_request(self, session: Session, request_id: str, text: str) -> tuple[bool, dict | None]:
        digest = sha256(text.encode()).hexdigest()
        with self._write():
            self.require_session(session)
            row = self._db.execute(
                "SELECT digest, reply FROM memory_requests WHERE session_id = ? AND request_id = ?",
                (session.session_id, request_id),
            ).fetchone()
            if row:
                if row["digest"] != digest:
                    raise StoreConflict("该请求 ID 已用于另一条指令")
                return False, json.loads(row["reply"]) if row["reply"] else None
            self._db.execute("INSERT INTO memory_requests VALUES (?, ?, ?, NULL)",
                             (session.session_id, request_id, digest))
            return True, None

    def finish_request(self, session: Session, request_id: str, reply: dict) -> None:
        with self._write():
            self._db.execute("UPDATE memory_requests SET reply = ? WHERE session_id = ? AND request_id = ?",
                             (_encode(reply), session.session_id, request_id))

    def frames(self, session: Session) -> dict[str, dict]:
        return {row["kind"]: json.loads(row["slots"]) for row in self._db.execute(
            "SELECT kind, slots FROM memory_frames WHERE session_id = ? AND expires_at > ?",
            (session.session_id, self.clock()),
        )}

    def save_vehicle_focus(self, session: Session, turn_id: str, receipts: list[dict]) -> None:
        receipts_by_field = {}
        for receipt in receipts:
            fields = validate_vehicle_action(receipt["tool"], receipt["arguments"])
            receipts_by_field.update(dict.fromkeys(fields, receipt["operation_id"]))
        if not receipts_by_field:
            return

        with self._write():
            now = self.clock()
            updated = self._db.execute(
                "INSERT INTO memory_vehicle_focus (session_id, source_turn_id, source_turn_seq, receipts_by_field, expires_at) "
                "SELECT s.session_id, t.turn_id, t.rowid, ?, ? FROM memory_sessions s "
                "JOIN conversation_turns t ON t.conversation_id=s.session_id "
                "WHERE s.session_id=? AND s.scope=? AND s.expires_at>? AND t.turn_id=? "
                "ON CONFLICT(session_id) DO UPDATE SET source_turn_id=excluded.source_turn_id, "
                "source_turn_seq=excluded.source_turn_seq, receipts_by_field=excluded.receipts_by_field, "
                "expires_at=excluded.expires_at WHERE excluded.source_turn_seq >= memory_vehicle_focus.source_turn_seq",
                (_encode(receipts_by_field), now + VEHICLE_FOCUS_TTL_SECONDS, session.session_id, session.scope, now, turn_id),
            )
            if updated.rowcount:
                self._trace("write", "focus", "保存已确认的车控焦点", {
                    "字段": "、".join(_VEHICLE_FIELD_LABELS[field] for field in receipts_by_field),
                    "来源话轮": turn_id, "有效期": f"{VEHICLE_FOCUS_TTL_SECONDS // 60} 分钟",
                }, session=session)
            for receipt in receipts:
                if receipt["tool"] == "vehicle_set_climate" and "temperature_c" in receipt["arguments"]:
                    self.personal.record_temperature(session, receipt["state"]["climate"]["temperature_c"], receipt["operation_id"])

    def vehicle_focus(self, session: Session, field: str) -> tuple[str, str] | None:
        focus = self._db.execute(
            "SELECT source_turn_id, receipts_by_field FROM memory_vehicle_focus WHERE session_id=? AND expires_at>?",
            (session.session_id, self.clock()),
        ).fetchone()
        if focus is None:
            return None
        receipt_id = json.loads(focus["receipts_by_field"]).get(field)
        return (focus["source_turn_id"], receipt_id) if receipt_id else None

    def use_vehicle_focus(self, session: Session, field: str, *, expected_turn_id: str | None = None) -> bool:
        with self._write():
            self.require_session(session)
            focus = self.vehicle_focus(session, field)
            if focus is None or (expected_turn_id is not None and focus[0] != expected_turn_id):
                return False
            self._trace("read", "focus", "采用已确认的车控焦点", {
                "采用字段": _VEHICLE_FIELD_LABELS[field], "来源话轮": focus[0], "回执编号": focus[1],
                "匹配依据": "本轮明确要求调整温度，近期已确认的车控动作包含该字段。",
            }, session=session)
            return True

    def set_frame(self, session: Session, kind: str, slots: dict, *, expected: dict | None = None) -> None:
        with self._write():
            if expected is not None and self.frames(session).get(kind) != expected:
                raise StoreConflict("待回复事项已变化，请重新确认")
            expires_at = self.clock() + 600
            self._db.execute("DELETE FROM memory_frames WHERE expires_at <= ?", (self.clock(),))
            self._db.execute(
                "INSERT INTO memory_frames VALUES (?, ?, ?, ?) ON CONFLICT(session_id, kind) "
                "DO UPDATE SET slots=excluded.slots, expires_at=excluded.expires_at",
                (session.session_id, kind, _encode(slots), expires_at),
            )
            self._trace("write", "dialogue", "保存待回复事项",
                        self._frame_fields(kind, slots) | {"有效期": "10 分钟"}, session=session)

    def _drop_frame(self, session: Session, kind: str, *, task=None) -> None:
        removed = self._db.execute("DELETE FROM memory_frames WHERE session_id = ? AND kind = ?", (session.session_id, kind))
        if removed.rowcount:
            self._trace("write", "dialogue", "清除待回复事项", {"事项": _FRAME_NAMES[kind]}, session=session, task=task)

    def drop_frame(self, session: Session, kind: str, *, expected: dict | None = None) -> None:
        with self._write():
            if expected is not None and self.frames(session).get(kind) != expected:
                return
            self._drop_frame(session, kind)

    def _consume_frame(self, session: Session, kind: str, expected: dict, *, task=None) -> None:
        if self.frames(session).get(kind) != expected:
            raise StoreConflict("待回复事项已变化，请重新确认")
        if kind != "song_version":
            self._trace("read", "dialogue", "采用待回复事项", self._frame_fields(kind, expected) | {
                "匹配依据": "本轮输入补齐了该事项等待的字段",
            }, session=session, task=task)
        self._drop_frame(session, kind, task=task)

    def consume_frame(self, session: Session, kind: str, expected: dict) -> None:
        with self._write():
            self._consume_frame(session, kind, expected)

    def conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        history = super().conversation_history(conversation_id)
        context = _TRACE_TURN.get()
        if history and context and context[0].session_id == conversation_id:
            self.record_trace(context[0], "read", "conversation", "将近期对话提供给闲聊模型",
                              {"已完成话轮": len(history), "范围": "当前会话"})
        return history

    def intent_history(self, session: Session) -> list[dict[str, str]]:
        self.require_session(session)
        return super().conversation_history(session.session_id)

    def tasks(self, session: Session, *, active_only: bool = False, domain: str | None = None,
              created_session_id: str | None = None, status: str | None = None) -> list[dict]:
        rows = self._db.execute(
            "SELECT task_id, domain, goal, session_id, status, reason, version, current_step, run_id, "
            "parent_task_id, priority, created_at, updated_at, expires_at, completed_at FROM memory_tasks WHERE scope = ? "
            "AND (? IS NULL OR domain = ?) AND (? IS NULL OR session_id = ?) AND (? IS NULL OR status = ?) "
            "AND (NOT ? OR status NOT IN ('COMPLETED','FAILED','CANCELLED','EXPIRED')) "
            "ORDER BY priority DESC, updated_at DESC, task_id LIMIT 30",
            (session.scope, domain, domain, created_session_id, created_session_id, status, status, active_only),
        )
        tasks = []
        for row in rows:
            task = dict(row)
            task["steps"] = [dict(step) for step in self._db.execute(
                "SELECT position, goal, status, run_id FROM memory_steps WHERE task_id = ? ORDER BY position",
                (row["task_id"],),
            )]
            tasks.append(task)
        return tasks

    def events(self, session: Session, task_id: str) -> list[dict]:
        self._task(session, task_id)
        return [dict(row) | {"detail": json.loads(row["detail"])} for row in self._db.execute(
            "SELECT version, kind, detail, at FROM memory_events WHERE task_id = ? ORDER BY version", (task_id,),
        )]

    def _task(self, session: Session, task_id: str):
        row = self._db.execute("SELECT * FROM memory_tasks WHERE task_id = ? AND scope = ?",
                               (task_id, session.scope)).fetchone()
        if row is None:
            raise ValueError("当前会话找不到该任务")
        return row

    def trip_for(self, session: Session) -> Trip | None:
        trip = self.get_trip()
        if trip is None:
            return None
        owned = self._db.execute(
            "SELECT 1 FROM runs r JOIN memory_steps s ON s.run_id = r.task_id "
            "JOIN memory_tasks t ON t.task_id = s.task_id WHERE r.trip_id = ? AND t.scope = ?",
            (trip.trip_id, session.scope),
        ).fetchone()
        return trip if owned else None

    def _create(self, session: Session, domain: str, goals: tuple[str, ...], *,
                parent_task_id: str | None = None, priority: int = 0) -> str:
        task_id, now = uuid4().hex, self.clock()
        if parent_task_id is not None and self._task(session, parent_task_id)["status"] in TERMINAL:
            raise StoreConflict("父任务已经结束")
        self._db.execute(
            "INSERT INTO memory_tasks (task_id,scope,session_id,parent_task_id,priority,domain,goal,status,created_at,updated_at,expires_at) "
            "VALUES (?,?,?,?,?,?,?,'CREATED',?,?,?)",
            (task_id, session.scope, session.session_id, parent_task_id, priority, domain, " → ".join(goals), now, now, now + 86400),
        )
        self._db.executemany("INSERT INTO memory_steps VALUES (?, ?, ?, 'PENDING', NULL)",
                             ((task_id, pos, goal) for pos, goal in enumerate(goals)))
        self._db.execute("INSERT INTO memory_events VALUES (?,0,'created','{}',?)", (task_id, now))
        task = self._task(session, task_id)
        self._trace("write", "task", "保存任务与步骤", {
            "目标": _visible_route(list(goals)) if domain == "navigation" else " → ".join(goals)[:80],
            "步骤数": len(goals), "初始步骤状态": _STATUS_LABELS["PENDING"],
        }, task=task)
        self._transition(task, "READY", "plan_ready")
        return task_id

    def _transition(self, task, status: str, event: str, *, reason=None, step=None, run_id=None, advance=False):
        if status not in TRANSITIONS.get(task["status"], set()):
            raise StoreConflict("任务状态已变化，请刷新后重试")
        version, position = task["version"] + 1, task["current_step"]
        now = self.clock()
        updated = self._db.execute(
            "UPDATE memory_tasks SET status=?,reason=?,current_step=?,version=?,run_id=?,updated_at=?,completed_at=? "
            "WHERE task_id=? AND version=?",
            (status, reason, position + int(advance), version, run_id or task["run_id"], now, now if status in TERMINAL else None,
             task["task_id"], task["version"]),
        )
        if updated.rowcount != 1:
            raise StoreConflict("任务版本已更新")
        if step:
            self._db.execute("UPDATE memory_steps SET status=? WHERE task_id=? AND position=?",
                             (step, task["task_id"], position))
        if status in TERMINAL:
            self._db.execute(
                "UPDATE memory_steps SET status='CANCELLED' WHERE task_id=? AND status IN ('PENDING','WAITING','RUNNING')",
                (task["task_id"],),
            )
        self._db.execute("INSERT INTO memory_events VALUES (?,?,?,?,?)", (
            task["task_id"], version, event, _encode({"status": status, "step": position, "reason": reason,
                                                     "run_id": run_id or task["run_id"]}), self.clock(),
        ))
        if status in TERMINAL and event != "restored_snapshot" and task["scope"].startswith("driver:"):
            self._enqueue_evolution_outcome(task, version, status, run_id or task["run_id"], reason)
        fields = {"任务状态": f"{_STATUS_LABELS[task['status']]} → {_STATUS_LABELS[status]}", "任务版本": version}
        if step:
            fields.update({"步骤序号": position + 1, "步骤状态": _STATUS_LABELS[step]})
        if advance:
            fields["下一步"] = position + 2
        if reason == "continue":
            fields["等待条件"] = "用户确认续程"
        elif reason == "arrival":
            fields["等待条件"] = "当前路段到站事件"
        self._trace("write", "task", _EVENT_LABELS.get(event, "更新任务状态"), fields, task=task)

    def _enqueue_evolution_outcome(self, task, version: int, status: str, run_id: str | None, reason: str | None) -> None:
        event_id = uuid5(NAMESPACE_URL, f"carbin:task-outcome:{task['task_id']}:{version}").hex
        event = {"event_id": event_id, "schema_version": 1, "type": "task_outcome", "domain": task["domain"], "outcome": status}
        if status == "FAILED":
            run_result = self.latest_event_detail(run_id, "run_status") if run_id else None
            failure = (run_result or {}).get("reason_code") or reason
            event["failure_code"] = failure if failure in _PUBLIC_FAILURE_CODES else "failed"
        if task["domain"] == "navigation" and run_id:
            pin = self.get_run_skill(run_id, "critic:review:navigation") or {}
            skill_version = pin.get("version_id")
            if isinstance(skill_version, str) and re.fullmatch(r"[a-f0-9-]{32,36}", skill_version):
                event["skill_version"] = skill_version
            reviews = []
            for round_index in (0, 1):
                step = self.get_step(run_id, f"critic:{round_index}")
                if step and step.result and isinstance(step.result.get("allowed"), bool):
                    reviews.append({"round": round_index, "allowed": step.result["allowed"]})
            if reviews:
                event["reviews"] = reviews
        self._db.execute("INSERT OR IGNORE INTO memory_evolution_outbox VALUES (?,?,?,NULL)", (event_id, _encode(event), self.clock()))

    def pending_evolution_events(self, limit: int = 100) -> list[dict]:
        rows = self._db.execute("SELECT payload FROM memory_evolution_outbox WHERE delivered_at IS NULL "
                                "ORDER BY created_at,rowid LIMIT ?", (limit,))
        return [json.loads(row["payload"]) for row in rows]

    def acknowledge_evolution_events(self, event_ids: list[str]) -> None:
        with self._write():
            self._db.executemany("UPDATE memory_evolution_outbox SET delivered_at=? WHERE event_id=? AND delivered_at IS NULL",
                                 ((self.clock(), event_id) for event_id in event_ids))

    def _launch_leg(
        self, task, origin: str, previous: Trip | None, timeout_seconds: float, experiment: dict | None,
    ) -> Run:
        step = self._db.execute("SELECT goal FROM memory_steps WHERE task_id=? AND position=?",
                                (task["task_id"], task["current_step"])).fetchone()
        trip = Trip.start(uuid4().hex, origin, (step["goal"],))
        run = self._save_trip(previous, trip, "route", timeout_seconds, 40,
                              {"memory_task_id": task["task_id"]}, experiment)
        self._db.execute("UPDATE memory_steps SET run_id=? WHERE task_id=? AND position=?",
                         (run.task_id, task["task_id"], task["current_step"]))
        self._db.execute("INSERT INTO memory_progress VALUES (?, ?)", (run.task_id, 1200))
        self._transition(task, "RUNNING", "leg_started", step="RUNNING", run_id=run.task_id)
        return run

    def start_navigation(
        self, session: Session, origin: str | None, stops: tuple[str, ...], *, timeout_seconds: float = 30,
        experiment: dict | None = None,
    ) -> tuple[str, Run]:
        with self._write():
            if self._db.execute("SELECT 1 FROM memory_tasks WHERE domain='navigation' "
                                "AND status NOT IN ('COMPLETED','FAILED','CANCELLED','EXPIRED')").fetchone():
                raise StoreConflict("这辆车已有未结束的导航任务")
            previous = self.get_trip()
            self.require_session(session)
            task_id = self._create(session, "navigation", stops, priority=10)
            run = self._launch_leg(self._task(session, task_id), origin or "公司", previous, timeout_seconds, experiment)
            return task_id, run

    def claim_run(self, session: Session, task_id: str, run_id: str) -> str | None:
        token = uuid4().hex
        with self._write():
            task = self._task(session, task_id)
            ready = task["status"] == "RUNNING" or (task["status"] == "WAITING_EVENT" and task["reason"] != "arrival")
            if task["run_id"] != run_id or not ready:
                return None
            run = self.get_run(run_id)
            if run is None:
                return None
            now = self.clock()
            lease_duration = max(35, run.deadline_at - time() + 5)
            result = self._db.execute(
                "UPDATE memory_tasks SET lease_token=?,lease_until=? WHERE task_id=? "
                "AND (lease_until IS NULL OR lease_until <= ?)",
                (token, now + lease_duration, task_id, now),
            )
            return token if result.rowcount else None

    def finish_run_claim(self, session: Session, task_id: str, token: str, run: Run | None, *, reused_receipt=False) -> None:
        with self._write():
            task = self._task(session, task_id)
            if task["lease_token"] != token or task["lease_until"] <= self.clock():
                return
            self._db.execute("UPDATE memory_tasks SET lease_token=NULL,lease_until=NULL WHERE task_id=?", (task_id,))
            if run is None or task["run_id"] != run.task_id or task["status"] in TERMINAL:
                return
            if run.status == "completed" and reused_receipt:
                self._trace("reuse", "receipt", "沿用已确认的导航回执", {"行程版本": run.revision}, task=task)
            if run.status == "completed" and run.kind == "cancel":
                final = "EXPIRED" if task["reason"] == "expiring" else "CANCELLED"
                self._transition(task, final, "navigation_stopped")
            elif run.status == "completed" and task["status"] == "RUNNING":
                self._transition(task, "WAITING_EVENT", "route_confirmed", reason="arrival", step="WAITING")
            elif run.status == "needs_reconciliation" and task["status"] == "RUNNING":
                reason = task["reason"] or "receipt"
                self._transition(task, "WAITING_EVENT", "receipt_pending", reason=reason, step="WAITING")
            elif run.status in {"failed", "superseded"} and task["status"] != "PAUSED":
                trip = self.get_trip(run.trip_id)
                if trip and trip.status in {"active", "cancelling"}:
                    if run.kind == "route" and trip.applied_revision is None and not self.get_step(run.task_id, "navigation"):
                        self._save_trip(trip, replace(trip, status="cancelled"), None, 30, 40, None)
                    else:
                        self._transition(task, "PAUSED", "navigation_conflict", reason="receipt")
                        return
                self._transition(task, "FAILED", "run_failed", reason=run.error, step="FAILED")

    def arrive(self, session: Session, task_id: str, stop: str, expected_run_id: str) -> bool:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] != "WAITING_EVENT" or task["reason"] != "arrival" or task["run_id"] != expected_run_id:
                raise StoreConflict("到站事件与当前任务或路段不符")
            run = self.get_run(expected_run_id)
            trip = self.get_trip()
            if run is None or trip is None or (trip.trip_id, trip.revision) != (run.trip_id, run.revision):
                raise StoreConflict("当前路线已变化")
            self._save_trip(trip, trip.arrive(stop), None, 30, 40, None)
            self._db.execute("UPDATE memory_progress SET remaining_m=0 WHERE run_id=?", (expected_run_id,))
            next_step = self._db.execute("SELECT 1 FROM memory_steps WHERE task_id=? AND position=?",
                                         (task_id, task["current_step"] + 1)).fetchone() is not None
            self._transition(task, "WAITING_USER" if next_step else "COMPLETED", "arrived",
                             reason="continue" if next_step else None, step="COMPLETED", advance=next_step)
            self._record_arrival_memory(session, task, trip, stop, expected_run_id, next_step)
            return next_step

    def _record_arrival_memory(self, session: Session, task, trip: Trip, stop: str, run_id: str, has_next: bool) -> None:
        if not session.scope.startswith("driver:"):
            return
        route = self.applied_navigation_route(trip) or {}
        locations = route.get("locations") or []
        place = locations[-1] if locations and isinstance(locations[-1], dict) else {}
        provider_id = f"amap:{place['id']}" if route.get("source") == "amap" and place.get("id") else None
        name = place.get("name") if isinstance(place.get("name"), str) else None
        if self.personal.record_visit(session, stop, run_id, provider_id=provider_id, resolved_name=name):
            self._trace("write", "episode", "记录已确认的到访", {"地点": self.personal.visible_place(session, name or stop, stop)}, task=task)
        if not has_next:
            self.personal.record_completion(session, task["task_id"])

    def continue_navigation(
        self, session: Session, task_id: str, expected_run_id: str | None = None, *, timeout_seconds: float = 30,
    ) -> Run:
        with self._write():
            task = self._task(session, task_id)
            if expected_run_id and expected_run_id != task["run_id"]:
                raise StoreConflict("确认对应的路段已变化")
            if task["status"] != "WAITING_USER" or task["expires_at"] <= self.clock():
                raise StoreConflict("任务当前无法继续")
            run, trip = self.get_run(task["run_id"]), self.get_trip()
            if run is None or trip is None or trip.trip_id != run.trip_id or trip.status != "completed":
                raise StoreConflict("之前的路段尚未确认完成")
            self._transition(task, "READY", "continuation_confirmed")
            return self._launch_leg(self._task(session, task_id), trip.completed[-1], trip, timeout_seconds,
                                    self.get_run_experiment(run.task_id))

    def replace_stop(
        self, session: Session, task_id: str, old: str, new: str, *, timeout_seconds: float = 30,
    ) -> Run | None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] not in {"WAITING_EVENT", "WAITING_USER"} or task["reason"] not in {"arrival", "continue"}:
                raise StoreConflict("当前阶段不能修改站点")
            if not new or old == new:
                raise ValueError("请输入不同的新站点")
            matches = list(self._db.execute(
                "SELECT position FROM memory_steps WHERE task_id=? AND position>=? AND goal=?",
                (task_id, task["current_step"], old),
            ))
            if len(matches) != 1:
                raise ValueError("旧地点必须唯一匹配一个未完成站点")
            position = matches[0]["position"]
            self._db.execute("UPDATE memory_steps SET goal=? WHERE task_id=? AND position=?", (new, task_id, position))
            goals = [r["goal"] for r in self._db.execute(
                "SELECT goal FROM memory_steps WHERE task_id=? ORDER BY position", (task_id,),
            )]
            self._db.execute("UPDATE memory_tasks SET goal=? WHERE task_id=?", (" → ".join(goals), task_id))
            self._trace("write", "task", "保存更新后的站点", {"目标": _visible_route(goals), "步骤序号": position + 1}, task=task)
            if position > task["current_step"] or task["status"] == "WAITING_USER":
                self._db.execute("UPDATE memory_tasks SET version=version+1,updated_at=? WHERE task_id=?",
                                 (self.clock(), task_id))
                self._db.execute("INSERT INTO memory_events VALUES (?,?,?,?,?)",
                                 (task_id, task["version"] + 1, "future_stop_replaced", _encode({"step": position}), self.clock()))
                return None
            prior, trip = self.get_run(task["run_id"]), self.get_trip()
            if not trip or not prior or (trip.trip_id, trip.revision) != (prior.trip_id, prior.revision):
                raise StoreConflict("当前路线已变化")
            run = self._save_trip(
                trip, trip.replace_stop(old, new), "route", timeout_seconds, 40, {"memory_task_id": task_id},
                self.get_run_experiment(prior.task_id),
            )
            self._db.execute("UPDATE memory_steps SET run_id=? WHERE task_id=? AND position=?", (run.task_id, task_id, position))
            self._db.execute("INSERT INTO memory_progress VALUES (?,1200)", (run.task_id,))
            self._transition(task, "RUNNING", "current_stop_replaced", step="RUNNING", run_id=run.task_id)
            return run

    def stop_navigation(
        self, session: Session, task_id: str, *, expired=False, timeout_seconds: float = 30,
    ) -> Run | None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] in TERMINAL:
                raise StoreConflict("该导航任务已结束")
            trip, prior = self.get_trip(), self.get_run(task["run_id"])
            if prior is None or trip is None or trip.trip_id != prior.trip_id:
                raise StoreConflict("无法核对当前导航")
            if trip.status in {"completed", "cancelled"}:
                self._transition(task, "EXPIRED" if expired else "CANCELLED", "navigation_closed")
                return None
            if trip.status == "cancelling":
                return prior
            run = self._save_trip(trip, trip.request_cancel(), "cancel", timeout_seconds, 40,
                                 {"memory_task_id": task_id}, self.get_run_experiment(prior.task_id))
            self._db.execute("UPDATE memory_tasks SET lease_token=NULL,lease_until=NULL WHERE task_id=?", (task_id,))
            if task["status"] == "RUNNING":
                self._transition(task, "WAITING_EVENT", "cancel_requested", reason="expiring" if expired else "cancel", run_id=run.task_id)
            else:
                self._transition(task, "RUNNING", "cancel_requested", reason="expiring" if expired else "cancel", run_id=run.task_id)
            return run

    def pause_navigation(self, session: Session, task_id: str) -> None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] not in {"WAITING_USER", "WAITING_EVENT"} or task["reason"] not in {"arrival", "continue"}:
                raise StoreConflict("当前路段仍在提交或核对，请稍后暂停")
            self._transition(task, "PAUSED", "paused", reason=task["reason"])

    def resume_navigation(self, session: Session, task_id: str) -> str | None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] in TERMINAL or task["expires_at"] <= self.clock():
                raise StoreConflict("该任务已经结束或过期")
            if task["status"] == "PAUSED":
                trip, run = self.get_trip(), self.get_run(task["run_id"])
                if not trip or not run or (trip.trip_id, trip.revision) != (run.trip_id, run.revision):
                    raise StoreConflict("当前导航与任务记录不一致")
                if task["reason"] == "continue" and trip.status == "completed":
                    self._transition(task, "WAITING_USER", "resumed", reason="continue")
                elif task["reason"] == "arrival" and trip.status == "active" and trip.applied_revision == trip.revision:
                    self._transition(task, "WAITING_EVENT", "resumed", reason="arrival")
                else:
                    raise StoreConflict("导航需要核对，请先取消或检查当前状态")
                return None
            if task["status"] == "RUNNING" or (task["status"] == "WAITING_EVENT" and task["reason"] != "arrival"):
                return task["run_id"]
            return None

    def distance(self, session: Session, task_id: str) -> int | None:
        task = self._task(session, task_id)
        if task["reason"] != "arrival" or task["status"] not in {"WAITING_EVENT", "PAUSED"}:
            return None
        run, trip = self.get_run(task["run_id"]), self.get_trip()
        if not run or not trip or (trip.trip_id, trip.applied_revision, trip.status) != (run.trip_id, run.revision, "active"):
            return None
        row = self._db.execute("SELECT remaining_m FROM memory_progress WHERE run_id=?", (run.task_id,)).fetchone()
        return row["remaining_m"] if row else None

    def set_simulated_distance(self, session: Session, task_id: str, remaining_m: int,
                               expected_run_id: str | None) -> None:
        if not 0 <= remaining_m <= 5_000_000:
            raise ValueError("请输入 0 到 5000000 米的模拟剩余距离")
        with self._write():
            task = self._task(session, task_id)
            if (expected_run_id and expected_run_id != task["run_id"]) or self.distance(session, task_id) is None:
                raise StoreConflict("进度事件与当前已确认的路段不符")
            self._db.execute("UPDATE memory_progress SET remaining_m=? WHERE run_id=?", (remaining_m, task["run_id"]))

    def begin_music(self, session: Session, goal: str, *, frame: str | None,
                    expected: dict | None) -> str:
        with self._write():
            busy = self._db.execute("SELECT * FROM memory_tasks WHERE domain='music' AND status='RUNNING'").fetchone()
            if busy:
                if self.clock() < busy["updated_at"] + 35:
                    raise StoreConflict("正在核对上一首歌的播放结果")
                self._transition(busy, "WAITING_EVENT", "music_interrupted", reason="receipt", step="WAITING")
            task_id = expected.get("task_id") if frame == "song_version" else self._create(session, "music", (goal,))
            if not task_id:
                raise StoreConflict("歌曲候选已过期，请重新点歌")
            task = self._task(session, task_id)
            if frame:
                self._consume_frame(session, frame, expected, task=task)
            self._transition(task, "RUNNING", "music_started", step="RUNNING")
            return task_id

    def finish_music(self, session: Session, task_id: str, status: str, reason: str | None = None,
                     *, choice: str | None = None, played_song: SongRequest | None = None) -> None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] != "RUNNING":
                return
            self._transition(task, status, "music_result", reason=reason,
                             step={"COMPLETED": "COMPLETED", "FAILED": "FAILED"}.get(status, "WAITING"))
            if status == "COMPLETED" and played_song and self.personal.record_playback(session, played_song, task_id):
                self._trace("write", "episode", "记录已确认的播放", {"歌曲": played_song.title[:80]}, task=task)
            if choice:
                self._db.execute(
                    "INSERT INTO memory_frames VALUES (?, 'song_version', ?, ?) "
                    "ON CONFLICT(session_id,kind) DO UPDATE SET slots=excluded.slots, expires_at=excluded.expires_at",
                    (session.session_id, _encode({"token": choice, "task_id": task_id}), self.clock() + 600),
                )
                saved = self.get_media_choice(choice)
                if saved:
                    versions = [version["album"][:80] for version in saved["versions"]]
                    self._trace("write", "dialogue", "保存候选歌曲版本", {
                        "歌名": saved["song"]["title"][:80], "候选版本": "、".join(versions), "等待输入": "选择一个版本",
                    }, task=task)

    def cancel_music_choice(self, session: Session, task_id: str) -> None:
        with self._write():
            task = self._task(session, task_id)
            if task["status"] == "WAITING_USER" and task["domain"] == "music":
                self._transition(task, "CANCELLED", "choice_cancelled")
            self._drop_frame(session, "song_version")

    def expire_tasks(self) -> list[tuple[Session, str]]:
        """Expire passive records and return navigation tasks that require a stop receipt."""
        stop = []
        now = self.clock()
        with self._write():
            self.personal.prune()
            self._db.execute("DELETE FROM memory_frames WHERE expires_at <= ?", (now,))
            self._db.execute("DELETE FROM memory_vehicle_focus WHERE expires_at <= ? OR session_id IN "
                             "(SELECT session_id FROM memory_sessions WHERE expires_at <= ?)", (now, now))
            self._db.execute(
                "DELETE FROM conversation_turns WHERE conversation_id IN "
                "(SELECT session_id FROM memory_sessions WHERE expires_at <= ?)", (now,),
            )
            self._db.execute(
                "DELETE FROM memory_requests WHERE session_id IN "
                "(SELECT session_id FROM memory_sessions WHERE expires_at <= ?)", (now,),
            )
            self._db.execute(
                "DELETE FROM memory_audit WHERE at <= ? OR session_id IN "
                "(SELECT session_id FROM memory_sessions WHERE expires_at <= ? AND scope LIKE 'guest:%') "
                "OR (task_id IS NULL AND session_id IN (SELECT session_id FROM memory_sessions WHERE expires_at <= ?))",
                (now - 7 * 86400, now, now),
            )
            for task in self._db.execute(
                "SELECT * FROM memory_tasks WHERE status NOT IN ('COMPLETED','FAILED','CANCELLED','EXPIRED') "
                "AND (expires_at <= ? OR (domain='music' AND status='RUNNING' AND updated_at <= ?) "
                "OR (domain='music' AND status='WAITING_USER' AND updated_at <= ?))",
                (now, now - 35, now - 600),
            ).fetchall():
                if task["domain"] == "navigation":
                    stop.append((Session(task["session_id"], task["scope"]), task["task_id"]))
                elif task["status"] == "RUNNING":
                    self._transition(task, "WAITING_EVENT", "music_interrupted", reason="receipt", step="WAITING")
                elif task["reason"] != "receipt" and task["reason"] != "submitted":
                    self._transition(task, "EXPIRED", "task_expired")
        return stop
