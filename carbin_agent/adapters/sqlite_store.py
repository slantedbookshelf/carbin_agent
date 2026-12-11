"""SQLite persistence for workflow state and simulated cabin tools."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from time import time
from uuid import uuid4

from ..cabin.domain import Trip
from ..cabin.vehicle import default_vehicle_state


class StoreConflict(RuntimeError):
    """The requested write no longer matches durable state."""


class BudgetExceeded(RuntimeError):
    """A run has exhausted its persisted deadline or attempt allowance."""


@dataclass(frozen=True)
class Run:
    task_id: str
    trip_id: str
    revision: int
    kind: str
    status: str
    deadline_at: float
    max_attempts: int
    total_attempts: int
    phase: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class StepRecord:
    attempt: int
    status: str
    result: dict | None
    kind: str
    error: str | None = None


TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "superseded", "cancelled"})


def _encode(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _step_record(row: sqlite3.Row) -> StepRecord:
    result = json.loads(row["result"]) if row["result"] is not None else None
    return StepRecord(row["attempt"], row["status"], result, row["kind"], row["error"])


class SqliteStore:
    def __init__(
        self, path: str | Path, *, memory_mode: bool = False, accept_legacy_data: bool = True,
    ) -> None:
        self._db = sqlite3.connect(path, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._memory_mode = memory_mode
        is_memory = self._is_memory_database()
        if not memory_mode and is_memory:
            self._db.close()
            raise ValueError("此数据库需要通过 --web 或 --memory 打开")
        if memory_mode and not is_memory and not accept_legacy_data:
            tables = {row[0] for row in self._db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            legacy_tables = tables & {"trips", "conversations", "vehicle_state", "tool_calls", "media_choices"}
            if any(self._db.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone() for table in legacy_tables):
                self._db.close()
                raise ValueError("这是旧版座舱数据库，请用 memory_maintenance migrate-legacy 迁移到新文件")
        self._db.execute("PRAGMA foreign_keys = ON")
        self._db.executescript(
            """
            CREATE TABLE IF NOT EXISTS trips (
                trip_id TEXT PRIMARY KEY,
                state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS runs (
                task_id TEXT PRIMARY KEY,
                trip_id TEXT NOT NULL REFERENCES trips(trip_id),
                revision INTEGER NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                deadline_at REAL NOT NULL,
                max_attempts INTEGER NOT NULL,
                total_attempts INTEGER NOT NULL DEFAULT 0,
                phase TEXT,
                error TEXT
            );
            CREATE TABLE IF NOT EXISTS events (
                task_id TEXT NOT NULL REFERENCES runs(task_id),
                seq INTEGER NOT NULL,
                kind TEXT NOT NULL,
                node TEXT,
                detail TEXT NOT NULL,
                created_at REAL NOT NULL,
                PRIMARY KEY (task_id, seq)
            );
            CREATE TABLE IF NOT EXISTS checkpoints (
                task_id TEXT NOT NULL,
                node TEXT NOT NULL,
                seq INTEGER NOT NULL,
                state TEXT NOT NULL,
                PRIMARY KEY (task_id, node),
                FOREIGN KEY (task_id, seq) REFERENCES events(task_id, seq)
            );
            CREATE TABLE IF NOT EXISTS step_attempts (
                task_id TEXT NOT NULL REFERENCES runs(task_id),
                step_id TEXT NOT NULL,
                attempt INTEGER NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                result TEXT,
                error TEXT,
                PRIMARY KEY (task_id, step_id, attempt)
            );
            CREATE TABLE IF NOT EXISTS run_skill_pins (
                task_id TEXT NOT NULL REFERENCES runs(task_id),
                binding TEXT NOT NULL,
                pin TEXT NOT NULL,
                PRIMARY KEY (task_id, binding)
            );
            CREATE TABLE IF NOT EXISTS run_experiments (
                task_id TEXT PRIMARY KEY REFERENCES runs(task_id) ON DELETE CASCADE,
                snapshot TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS navigation_receipts (
                operation_id TEXT PRIMARY KEY,
                receipt TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vehicle_state (
                vehicle_id INTEGER PRIMARY KEY CHECK (vehicle_id = 1),
                state TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS vehicle_receipts (
                operation_id TEXT PRIMARY KEY,
                receipt TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS tool_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                detail TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS conversations (
                conversation_id TEXT PRIMARY KEY,
                media_choice TEXT,
                clarification TEXT
            );
            CREATE TABLE IF NOT EXISTS conversation_turns (
                turn_id TEXT PRIMARY KEY,
                conversation_id TEXT NOT NULL REFERENCES conversations(conversation_id) ON DELETE CASCADE,
                text TEXT NOT NULL,
                reply TEXT,
                nodes TEXT NOT NULL DEFAULT '[]'
            );
            CREATE INDEX IF NOT EXISTS conversation_turns_by_conversation ON conversation_turns(conversation_id);
            CREATE TABLE IF NOT EXISTS media_choices (
                token TEXT PRIMARY KEY,
                choice TEXT NOT NULL
            );
            """
        )

    def close(self) -> None:
        self._db.close()

    def _is_memory_database(self) -> bool:
        return self._db.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'memory_schema'"
        ).fetchone() is not None

    @contextmanager
    def read_snapshot(self) -> Iterator[None]:
        with self._db:
            self._db.execute("BEGIN")
            yield

    @contextmanager
    def _write(self) -> Iterator[None]:
        with self._db:
            self._db.execute("BEGIN IMMEDIATE")
            if not self._memory_mode and self._is_memory_database():
                raise StoreConflict("此数据库需要通过 --memory 写入")
            yield

    def reset_simulation(self) -> None:
        """Restore a dedicated simulation database to its initial cabin state."""
        with self._write():
            self._db.execute("DELETE FROM checkpoints")
            self._db.execute("DELETE FROM events")
            self._db.execute("DELETE FROM step_attempts")
            self._db.execute("DELETE FROM run_skill_pins")
            self._db.execute("DELETE FROM runs")
            self._db.execute("DELETE FROM trips")
            self._db.execute("DELETE FROM navigation_receipts")
            self._db.execute("DELETE FROM vehicle_receipts")
            self._db.execute("DELETE FROM vehicle_state")
            self._db.execute("DELETE FROM tool_calls")
            self._db.execute("DELETE FROM conversations")
            self._db.execute("DELETE FROM media_choices")

    def begin_conversation_turn(self, conversation_id: str, turn_id: str, text: str) -> tuple[str | None, str | None]:
        with self._write():
            self._db.execute("INSERT OR IGNORE INTO conversations (conversation_id) VALUES (?)", (conversation_id,))
            row = self._db.execute(
                "SELECT media_choice, clarification FROM conversations WHERE conversation_id = ?", (conversation_id,),
            ).fetchone()
            self._db.execute(
                "INSERT INTO conversation_turns (turn_id, conversation_id, text) VALUES (?, ?, ?)",
                (turn_id, conversation_id, text),
            )
            self._db.execute(
                "DELETE FROM conversation_turns WHERE rowid IN (SELECT rowid FROM conversation_turns "
                "WHERE conversation_id = ? ORDER BY rowid DESC LIMIT -1 OFFSET 20)", (conversation_id,),
            )
        return row["media_choice"], row["clarification"]

    def save_conversation_nodes(self, turn_id: str, nodes: list[dict]) -> None:
        with self._write():
            self._db.execute("UPDATE conversation_turns SET nodes = ? WHERE turn_id = ?", (json.dumps(nodes), turn_id))

    def finish_conversation_turn(
        self, conversation_id: str, turn_id: str, reply: str, media_choice: str | None, clarification: str | None,
    ) -> None:
        with self._write():
            self._db.execute("UPDATE conversation_turns SET reply = ? WHERE turn_id = ?", (reply, turn_id))
            self._db.execute(
                "UPDATE conversations SET media_choice = ?, clarification = ? WHERE conversation_id = ?",
                (media_choice, clarification, conversation_id),
            )

    def conversation_history(self, conversation_id: str) -> list[dict[str, str]]:
        rows = self._db.execute(
            "SELECT text, reply FROM conversation_turns WHERE conversation_id = ? AND reply IS NOT NULL "
            "ORDER BY rowid DESC LIMIT 6", (conversation_id,),
        ).fetchall()
        return [{"user": row["text"][:1000], "assistant": row["reply"][:1000]} for row in reversed(rows)]

    def conversation_nodes(self, conversation_id: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT nodes FROM conversation_turns WHERE conversation_id = ? ORDER BY rowid DESC LIMIT 6",
            (conversation_id,),
        )
        return [node for row in rows for node in json.loads(row["nodes"])]

    def save_media_choice(self, token: str, choice: dict) -> None:
        with self._write():
            self._db.execute("INSERT INTO media_choices VALUES (?, ?)", (token, _encode(choice)))
            self._db.execute("DELETE FROM media_choices WHERE rowid IN (SELECT rowid FROM media_choices "
                             "ORDER BY rowid DESC LIMIT -1 OFFSET 32)")

    def get_media_choice(self, token: str) -> dict | None:
        row = self._db.execute("SELECT choice FROM media_choices WHERE token = ?", (token,)).fetchone()
        return json.loads(row["choice"]) if row else None

    def remove_media_choice(self, token: str) -> bool:
        with self._write():
            return self._db.execute("DELETE FROM media_choices WHERE token = ?", (token,)).rowcount == 1

    def record_tool_call(self, detail: dict) -> None:
        with self._write():
            call = self._db.execute("INSERT INTO tool_calls (detail) VALUES (?)", (_encode(detail),))
            self._db.execute("DELETE FROM tool_calls WHERE id <= ?", (call.lastrowid - 30,))

    def recent_tool_calls(self, limit: int = 15) -> list[dict]:
        rows = self._db.execute("SELECT id, detail FROM tool_calls ORDER BY id DESC LIMIT ?", (limit,))
        return [json.loads(row["detail"]) | {"id": row["id"]} for row in rows]

    def bind_run_skill(self, task_id: str, binding: str, snapshot: dict) -> dict:
        with self._write():
            self._db.execute(
                "INSERT INTO run_skill_pins VALUES (?, ?, ?) ON CONFLICT(task_id, binding) DO NOTHING",
                (task_id, binding, _encode(snapshot)),
            )
            pin = self.get_run_skill(task_id, binding)
            assert pin is not None
            return pin

    def get_run_skill(self, task_id: str, binding: str) -> dict | None:
        row = self._db.execute(
            "SELECT pin FROM run_skill_pins WHERE task_id = ? AND binding = ?", (task_id, binding),
        ).fetchone()
        return json.loads(row["pin"]) if row else None

    def get_trip(self, trip_id: str | None = None) -> Trip | None:
        if trip_id is None:
            row = self._db.execute(
                "SELECT state FROM trips ORDER BY rowid DESC LIMIT 1"
            ).fetchone()
        else:
            row = self._db.execute(
                "SELECT state FROM trips WHERE trip_id = ?", (trip_id,)
            ).fetchone()
        return Trip.from_dict(json.loads(row["state"])) if row else None

    def get_vehicle_state(self) -> dict:
        row = self._db.execute("SELECT state FROM vehicle_state WHERE vehicle_id = 1").fetchone()
        return json.loads(row["state"]) if row else default_vehicle_state()

    def recent_vehicle_actions(self, limit: int = 10) -> list[dict]:
        rows = self._db.execute(
            "SELECT receipt FROM vehicle_receipts ORDER BY rowid DESC LIMIT ?", (limit,),
        )
        return [json.loads(row["receipt"]) for row in rows]

    def vehicle_receipt(self, operation_id: str) -> dict | None:
        row = self._db.execute("SELECT receipt FROM vehicle_receipts WHERE operation_id = ?", (operation_id,)).fetchone()
        return json.loads(row["receipt"]) if row else None

    def apply_vehicle_action(
        self, operation_id: str, tool: str, arguments: dict, updates: dict[str, bool | int],
        *, expected_revision: int | None = None,
    ) -> dict:
        with self._write():
            receipt = self.vehicle_receipt(operation_id)
            if receipt is not None:
                if receipt["tool"] != tool or receipt["arguments"] != arguments:
                    raise StoreConflict("该车控动作 ID 已关联另一条指令")
                return receipt

            state = self.get_vehicle_state()
            if expected_revision is not None and state["revision"] != expected_revision:
                raise StoreConflict("车辆状态刚刚发生变化，请重新发出相对调整指令")
            applied_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
            changes = []
            for path, value in updates.items():
                section, field = path.split(".", 1)
                previous = state[section][field]
                if value != previous:
                    state[section][field] = value
                    changes.append({"field": path, "before": previous, "after": value})

            if changes:
                state["revision"] += 1
                state["updated_at"] = applied_at
                self._db.execute(
                    "INSERT INTO vehicle_state (vehicle_id, state) VALUES (1, ?) "
                    "ON CONFLICT(vehicle_id) DO UPDATE SET state = excluded.state", (_encode(state),),
                )
            receipt = {
                "operation_id": operation_id, "tool": tool, "arguments": arguments,
                "state": state, "changes": changes, "applied_at": applied_at,
            }
            self._db.execute(
                "INSERT INTO vehicle_receipts (operation_id, receipt) VALUES (?, ?)",
                (operation_id, _encode(receipt)),
            )
            return receipt

    def save_trip(
        self,
        previous: Trip | None,
        trip: Trip,
        *,
        run_kind: str | None = None,
        timeout_seconds: float = 30,
        max_attempts: int = 40,
        intent: dict | None = None,
        experiment: dict | None = None,
    ) -> Run | None:
        if run_kind is not None and (not run_kind or timeout_seconds <= 0 or max_attempts < 1):
            raise ValueError("运行类型、期限与尝试预算必须有效")
        with self._write():
            return self._save_trip(previous, trip, run_kind, timeout_seconds, max_attempts, intent, experiment)

    def _save_trip(
        self, previous: Trip | None, trip: Trip, run_kind: str | None,
        timeout_seconds: float, max_attempts: int, intent: dict | None, experiment: dict | None = None,
    ) -> Run | None:
        """Save the trip and its run inside the caller's write transaction."""
        if previous is None or previous.trip_id != trip.trip_id:
            if (
                self.get_trip() != previous or self.get_trip(trip.trip_id) is not None
                or (previous is not None and previous.status not in {"completed", "cancelled"})
            ):
                raise StoreConflict("当前行程尚未结束或已变化")
        elif (
            self.get_trip(trip.trip_id) != previous
            or trip.revision not in {previous.revision, previous.revision + 1}
        ):
            raise StoreConflict("行程状态或版本已变化")
        self._db.execute(
            "INSERT INTO trips (trip_id, state) VALUES (?, ?) "
            "ON CONFLICT(trip_id) DO UPDATE SET state = excluded.state",
            (trip.trip_id, _encode(trip.to_dict())),
        )
        if run_kind is None:
            return None
        task_id = uuid4().hex
        self._db.execute(
            "INSERT INTO runs "
            "(task_id, trip_id, revision, kind, status, deadline_at, max_attempts) "
            "VALUES (?, ?, ?, ?, 'pending', ?, ?)",
            (task_id, trip.trip_id, trip.revision, run_kind, time() + timeout_seconds, max_attempts),
        )
        detail = {"kind": run_kind, "revision": trip.revision}
        if intent is not None:
            detail["intent"] = intent
        if experiment is not None:
            self._db.execute("INSERT INTO run_experiments VALUES (?, ?)", (task_id, _encode(experiment)))
            detail["experiment"] = experiment["settings"] | {"evaluator": experiment["evaluator"]}
            if pin := experiment["critic_skill"]:
                detail["experiment"]["skill"] = {
                    "version_id": pin["version_id"], "content_sha256": pin["artifact"]["content_sha256"],
                }
        self._event(task_id, "run_created", detail)
        return self._require_run(task_id)

    def get_run_experiment(self, task_id: str) -> dict | None:
        row = self._db.execute("SELECT snapshot FROM run_experiments WHERE task_id = ?", (task_id,)).fetchone()
        return json.loads(row["snapshot"]) if row else None

    def get_run(self, task_id: str) -> Run | None:
        row = self._db.execute(
            "SELECT * FROM runs WHERE task_id = ?", (task_id,)
        ).fetchone()
        return Run(**dict(row)) if row else None

    def latest_run(self, trip_id: str) -> Run | None:
        row = self._db.execute(
            "SELECT * FROM runs WHERE trip_id = ? ORDER BY rowid DESC LIMIT 1",
            (trip_id,),
        ).fetchone()
        return Run(**dict(row)) if row else None

    def _require_run(self, task_id: str) -> Run:
        run = self.get_run(task_id)
        if run is None:
            raise StoreConflict(f"运行不存在：{task_id}")
        return run

    def pending_runs(self) -> list[Run]:
        rows = self._db.execute(
            "SELECT * FROM runs "
            "WHERE status IN ('pending', 'running', 'needs_reconciliation') ORDER BY rowid"
        )
        return [Run(**dict(row)) for row in rows]

    def _event(self, task_id: str, kind: str, detail: dict, node: str | None = None) -> int:
        seq = self._db.execute(
            "SELECT COALESCE(MAX(seq), 0) + 1 FROM events WHERE task_id = ?", (task_id,)
        ).fetchone()[0]
        self._db.execute(
            "INSERT INTO events (task_id, seq, kind, node, detail, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (task_id, seq, kind, node, _encode(detail), time()),
        )
        return seq

    def get_events(self, task_id: str, *, limit: int | None = None) -> list[dict]:
        rows = self._db.execute(
            "SELECT seq, kind, node, detail, created_at FROM events "
            "WHERE task_id = ? ORDER BY seq DESC LIMIT ?",
            (task_id, -1 if limit is None else limit),
        )
        return [dict(row) | {"detail": json.loads(row["detail"])} for row in reversed(rows.fetchall())]

    def latest_event_detail(self, task_id: str, kind: str) -> dict | None:
        row = self._db.execute(
            "SELECT detail FROM events WHERE task_id = ? AND kind = ? ORDER BY seq DESC LIMIT 1",
            (task_id, kind),
        ).fetchone()
        return json.loads(row["detail"]) if row is not None else None

    def set_stage(self, task_id: str, node: str, state: dict) -> None:
        with self._write():
            run = self._require_run(task_id)
            if run.status in TERMINAL_RUN_STATUSES:
                raise StoreConflict("运行已结束")
            seq = self._event(task_id, "stage_checkpoint", state, node)
            self._db.execute(
                "INSERT INTO checkpoints (task_id, node, seq, state) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(task_id, node) DO UPDATE SET seq = excluded.seq, state = excluded.state",
                (task_id, node, seq, _encode(state)),
            )
            self._db.execute(
                "UPDATE runs SET status = 'running', phase = ?, error = NULL WHERE task_id = ?",
                (node, task_id),
            )

    def get_checkpoints(self, task_id: str) -> dict[str, dict]:
        rows = self._db.execute(
            "SELECT checkpoints.node, checkpoints.seq, checkpoints.state, events.created_at "
            "FROM checkpoints JOIN events USING (task_id, seq) "
            "WHERE task_id = ? ORDER BY checkpoints.seq",
            (task_id,),
        )
        return {
            row["node"]: {
                "seq": row["seq"],
                "state": json.loads(row["state"]),
                "created_at": row["created_at"],
            }
            for row in rows
        }

    def finish_run(
        self, task_id: str, status: str, error: str | None = None, *, reason_code: str | None = None,
    ) -> None:
        if status not in TERMINAL_RUN_STATUSES and status != "needs_reconciliation":
            raise ValueError(f"无效的运行结束状态：{status}")
        with self._write():
            run = self._require_run(task_id)
            if run.status in TERMINAL_RUN_STATUSES or (run.status, run.error) == (status, error):
                return
            self._finish_run(run, status, error, reason_code=reason_code)

    def _finish_run(
        self, run: Run, status: str, error: str | None, *, reason_code: str | None = None,
    ) -> None:
        self._db.execute(
            "UPDATE runs SET status = ?, error = ? WHERE task_id = ?",
            (status, error, run.task_id),
        )
        detail = {"status": status, "error": error}
        if reason_code is not None:
            detail["reason_code"] = reason_code
        self._event(run.task_id, "run_status", detail, run.phase)

    def get_step(self, task_id: str, step_id: str) -> StepRecord | None:
        row = self._db.execute(
            "SELECT attempt, status, result, kind, error FROM step_attempts "
            "WHERE task_id = ? AND step_id = ? ORDER BY attempt DESC LIMIT 1",
            (task_id, step_id),
        ).fetchone()
        return _step_record(row) if row is not None else None

    def get_step_attempts(self, task_id: str) -> dict[tuple[str, int], StepRecord]:
        rows = self._db.execute(
            "SELECT step_id, attempt, status, result, kind, error FROM step_attempts WHERE task_id = ?",
            (task_id,),
        )
        return {(row["step_id"], row["attempt"]): _step_record(row) for row in rows}

    def begin_step(self, task_id: str, step_id: str, kind: str, *, skill: dict | None = None) -> int:
        with self._write():
            run = self._require_run(task_id)
            previous = self.get_step(task_id, step_id)
            if run.status in TERMINAL_RUN_STATUSES:
                raise StoreConflict("运行已结束")
            if previous is not None and (previous.status == "completed" or previous.kind != kind):
                raise StoreConflict(f"步骤已完成或类型不匹配：{step_id}")
            if time() >= run.deadline_at or run.total_attempts >= run.max_attempts:
                raise BudgetExceeded("运行期限或尝试预算已用尽")
            attempt = previous.attempt + 1 if previous else 1
            self._db.execute(
                "INSERT INTO step_attempts (task_id, step_id, attempt, kind, status) "
                "VALUES (?, ?, ?, ?, 'running')",
                (task_id, step_id, attempt, kind),
            )
            self._db.execute(
                "UPDATE runs SET total_attempts = total_attempts + 1 WHERE task_id = ?",
                (task_id,),
            )
            detail = {"step_id": step_id, "kind": kind, "attempt": attempt}
            if skill is not None:
                detail["skill"] = skill
            self._event(task_id, "step_started", detail, run.phase)
            return attempt

    def complete_step(
        self, task_id: str, step_id: str, attempt: int, result: dict, *, recovered: bool = False,
    ) -> None:
        self._finish_step(task_id, step_id, attempt, "completed", result, None, recovered=recovered)

    def fail_step(self, task_id: str, step_id: str, attempt: int, error: str) -> None:
        self._finish_step(task_id, step_id, attempt, "failed", None, error)

    def _finish_step(
        self, task_id: str, step_id: str, attempt: int, status: str,
        result: dict | None, error: str | None, *, recovered: bool = False,
    ) -> None:
        with self._write():
            run = self._require_run(task_id)
            step = self.get_step(task_id, step_id)
            if step is None or step.attempt != attempt:
                raise StoreConflict(f"步骤尝试已变化：{step_id}")
            if (step.status, step.result, step.error) == (status, result, error):
                return
            if step.status == "completed":
                raise StoreConflict(f"步骤已完成：{step_id}")
            self._db.execute(
                "UPDATE step_attempts SET status = ?, result = ?, error = ? "
                "WHERE task_id = ? AND step_id = ? AND attempt = ?",
                (status, _encode(result) if result is not None else None, error,
                 task_id, step_id, attempt),
            )
            detail = {"step_id": step_id, "attempt": attempt, "error": error}
            if recovered:
                detail["recovered"] = True
            if step.kind == "authorization" and status == "completed" and result is not None:
                detail.update(allowed=result["allowed"], reason=result["reason"])
            self._event(task_id, f"step_{status}", detail, run.phase)

    def navigation_receipt(self, operation_id: str) -> dict | None:
        row = self._db.execute(
            "SELECT receipt FROM navigation_receipts WHERE operation_id = ?", (operation_id,)
        ).fetchone()
        return json.loads(row["receipt"]) if row else None

    def applied_navigation_route(self, trip: Trip) -> dict | None:
        if trip.applied_revision is None or not trip.applied_stops:
            return None
        row = self._db.execute(
            "SELECT task_id FROM runs WHERE trip_id = ? AND revision = ? AND kind = 'route' "
            "AND status = 'completed' ORDER BY rowid DESC LIMIT 1",
            (trip.trip_id, trip.applied_revision),
        ).fetchone()
        if row is None:
            return None
        for step_id in ("worker:1:map", "worker:0:map"):
            step = self.get_step(row["task_id"], step_id)
            if step is None or step.status != "completed" or step.result is None:
                continue
            route = step.result
            if route.get("revision") == trip.applied_revision and route.get("stops") == list(trip.applied_stops):
                fields = {"revision", "source", "eta_minutes", "duration_s", "distance_m", "polyline", "locations"}
                return {key: value for key, value in route.items() if key in fields}
        return None

    def apply_navigation(
        self, trip_id: str, revision: int, operation_id: str, kind: str, stops: tuple[str, ...]
    ) -> dict:
        """Commit a simulated external action before the caller records its acknowledgement."""
        request = {
            "operation_id": operation_id, "trip_id": trip_id, "revision": revision,
            "kind": kind, "stops": list(stops),
        }
        with self._write():
            existing = self.navigation_receipt(operation_id)
            if existing is not None:
                if any(existing[key] != value for key, value in request.items()):
                    raise StoreConflict("导航幂等键已关联另一条指令")
                return existing
            trip = self.get_trip(trip_id)
            if trip is None or trip.revision != revision:
                raise StoreConflict("导航指令的行程版本已失效")
            valid_route = kind == "route" and trip.status == "active" and tuple(stops) == trip.remaining
            valid_cancel = kind == "cancel" and trip.status == "cancelling" and not stops
            if not (valid_route or valid_cancel):
                raise StoreConflict("导航指令与当前行程不符")
            receipt = request | {"applied_at": time()}
            self._db.execute(
                "INSERT INTO navigation_receipts (operation_id, receipt) VALUES (?, ?)",
                (operation_id, _encode(receipt)),
            )
            return receipt

    def confirm_navigation(self, task_id: str, receipt: dict) -> None:
        with self._write():
            run = self._require_run(task_id)
            trip = self.get_trip(run.trip_id)
            if (
                trip is None or trip.revision != run.revision
                or receipt.get("trip_id") != run.trip_id or receipt.get("revision") != run.revision
            ):
                raise StoreConflict("导航回执不属于当前行程版本")
            step = self.get_step(task_id, "navigation")
            if (
                receipt.get("operation_id") != f"{task_id}:navigation"
                or receipt.get("kind") != run.kind
                or step is None or step.status != "completed" or step.result != receipt
            ):
                raise StoreConflict("未查证的导航回执")
            if run.status == "completed":
                return
            if run.status in TERMINAL_RUN_STATUSES:
                raise StoreConflict("运行已结束")
            try:
                updated = trip.confirm_navigation(run.revision, tuple(receipt["stops"]))
            except ValueError as exc:
                raise StoreConflict(str(exc)) from exc
            self._db.execute(
                "UPDATE trips SET state = ? WHERE trip_id = ?",
                (_encode(updated.to_dict()), run.trip_id),
            )
            self._event(task_id, "navigation_confirmed", receipt, run.phase)
            self._finish_run(run, "completed", None)
