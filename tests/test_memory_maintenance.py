import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
from time import time
import unittest
from unittest.mock import patch

from carbin_agent.adapters.deletion_journal import deletion_journal_path
from carbin_agent.adapters.evolution_delivery import deliver_pending
from carbin_agent.adapters.memory_store import MemoryStore, RunLeaseLost
from carbin_agent.bootstrap import build_memory
from carbin_agent.cabin.domain import SongRequest
from carbin_agent.memory_maintenance import check_database, create_backup, restore_backup


class MemoryMaintenanceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.path = self.root / "memory.sqlite3"
        self.now = time()
        self.store = self.enterContext(closing(MemoryStore(self.path, clock=lambda: self.now)))
        self.driver, self.token = self.store.open_session("driver")

    async def test_restore_uses_independent_deletion_journal_and_retires_old_actions(self):
        self.store.personal.remember_home(self.driver, "测试街99号")
        self.store.personal.remember_song(self.driver, SongRequest("遇见", "孙燕姿"), favorite=True)
        with self.store._write():
            visit = self.store.personal.record_visit(self.driver, "东区超市", "completed-visit")
        task_id, run = self.store.start_navigation(self.driver, "公司", ("超市",))
        snap = self.root / "backup.sqlite3"
        create_backup(self.path, snap)
        with self.assertRaisesRegex(ValueError, "备份快照"):
            MemoryStore(snap)
        home = next(row for row in self.store.personal.entries(self.driver, "entity") if row["kind"] == "place" and row["source"] == "explicit")
        preference = self.store.personal.entries(self.driver, "preference")[0]
        self.store.personal.forget(self.driver, home["id"])
        self.store.personal.forget(self.driver, preference["id"])
        self.store.personal.forget(self.driver, visit)

        output = self.root / "restored.sqlite3"
        result = restore_backup(snap, deletion_journal_path(self.path), output)
        self.assertGreater(result["deletion_markers_applied"], 0)
        self.assertEqual(result["tasks_archived"], 1)
        with closing(MemoryStore(output, clock=lambda: self.now)) as restored:
            self.assertIsNone(restored.session(self.token))
            driver, _ = restored.open_session("driver")
            self.assertIsNone(restored.personal.home(driver))
            self.assertEqual(restored.personal.preferred_songs(driver)[1], [])
            self.assertEqual(restored.personal.latest_places(driver, "超市"), [])
            with restored._write():
                self.assertIsNone(restored.personal.record_visit(driver, "东区超市", "completed-visit"))
            self.assertEqual(restored.tasks(driver)[0]["task_id"], task_id)
            self.assertEqual(restored.tasks(driver)[0]["status"], "EXPIRED")
            self.assertEqual(restored.get_run(run.task_id).status, "superseded")
            self.assertIsNone(restored.claim_run(driver, task_id, run.task_id))
            self.assertIsNone(restored.navigation_receipt(f"{run.task_id}:navigation"))
            self.assertEqual(restored.get_trip().status, "cancelled")
        self.assertEqual(self.store.get_run(run.task_id).status, "pending")
        self.assertEqual(check_database(output, samples=3)["integrity"], "ok")
        with self.assertRaises(FileExistsError):
            restore_backup(snap, deletion_journal_path(self.path), output)

    def test_restore_rejects_wrong_or_older_deletion_journal(self):
        stale = self.root / "older-journal.sqlite3"
        with closing(sqlite3.connect(deletion_journal_path(self.path))) as live, closing(sqlite3.connect(stale)) as copied:
            live.backup(copied)
        self.store.personal.remember_temperature(self.driver, 22)
        preference = self.store.personal.entries(self.driver, "preference")[0]
        self.store.personal.forget(self.driver, preference["id"])
        snap = self.root / "backup.sqlite3"
        create_backup(self.path, snap)
        target = self.root / "target.sqlite3"
        with self.assertRaisesRegex(ValueError, "早于备份"):
            restore_backup(snap, stale, target)
        other_path = self.root / "other.sqlite3"
        with closing(MemoryStore(other_path)):
            pass
        with self.assertRaisesRegex(ValueError, "不属于同一个存储"):
            restore_backup(snap, deletion_journal_path(other_path), target)
        self.assertFalse(target.exists())
        self.assertFalse(deletion_journal_path(target).exists())

    def test_journal_replays_after_interrupted_main_transaction(self):
        self.store.personal.remember_temperature(self.driver, 22)
        preference = self.store.personal.entries(self.driver, "preference")[0]
        with patch.object(self.store.personal, "apply_deletions", side_effect=RuntimeError("interrupt")):
            with self.assertRaisesRegex(RuntimeError, "interrupt"):
                self.store.personal.forget(self.driver, preference["id"])
        with closing(MemoryStore(self.path, clock=lambda: self.now)) as reopened:
            self.assertIsNone(reopened.personal.preferred_temperature(self.driver))
        self.assertIsNone(self.store.personal.preferred_temperature(self.driver))

    def test_batch_pruning_leaves_a_measurable_backlog(self):
        with self.store._write():
            for index in range(130):
                self.store.personal.record_visit(self.driver, "东区超市", f"visit-{index}")
                self.store.personal.record_temperature(self.driver, 23, f"temperature-{index}")
        self.now += 100 * 86400
        self.store.expire_tasks()
        self.assertEqual(self.store._db.execute("SELECT COUNT(*) FROM personal_episodes").fetchone()[0], 30)
        self.assertEqual(self.store._db.execute("SELECT COUNT(*) FROM personal_evidence").fetchone()[0], 30)
        self.store.expire_tasks()
        self.assertEqual(self.store._db.execute("SELECT COUNT(*) FROM personal_episodes").fetchone()[0], 0)

    async def test_two_connections_can_claim_the_same_action_only_once(self):
        task_id, run = self.store.start_navigation(self.driver, "公司", ("超市",))
        ready = Barrier(2)

        def compete():
            with closing(MemoryStore(self.path, clock=lambda: self.now)) as connection:
                ready.wait(timeout=5)
                return connection.claim_run(self.driver, task_id, run.task_id)

        results = await asyncio.gather(asyncio.to_thread(compete), asyncio.to_thread(compete))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertIsNone(self.store.claim_run(self.driver, task_id, run.task_id))

    async def test_expired_executor_cannot_apply_or_overwrite_a_new_receipt(self):
        old = build_memory(self.store)
        task_id, run = self.store.start_navigation(self.driver, "公司", ("超市",))
        waiting = asyncio.Event()
        release = asyncio.Event()
        old_commit = old.workflow.tools.commit
        rejected = []

        async def delayed_commit(*args, **kwargs):
            waiting.set()
            await release.wait()
            try:
                return await old_commit(*args, **kwargs)
            except RunLeaseLost:
                rejected.append(True)
                raise

        with closing(MemoryStore(self.path, clock=lambda: self.now)) as other, patch.object(old.workflow.tools, "commit", delayed_commit):
            previous = asyncio.create_task(old.drive(self.driver, task_id, run.task_id))
            try:
                await asyncio.wait_for(waiting.wait(), timeout=5)
                self.now += 36
                await build_memory(other).drive(self.driver, task_id, run.task_id)
                self.assertIsNotNone(other.navigation_receipt(f"{run.task_id}:navigation"))
            finally:
                release.set()
                await previous
            self.assertEqual(rejected, [True])
            self.assertEqual(len([event for event in other.get_events(run.task_id) if event["kind"] == "navigation_confirmed"]), 1)
            self.assertIsNone(other.claim_run(self.driver, task_id, run.task_id))

    async def test_evolution_delivery_retries_after_inbox_commit_without_duplicates(self):
        manager = build_memory(self.store)
        response = await manager.submit(self.driver, "导航到私人地点99号")
        await manager.drive(self.driver, response["memory_task_id"], response["task_id"], response["turn_id"])
        await manager.submit(self.driver, "/arrive 私人地点99号")
        events = self.store.pending_evolution_events()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["outcome"], "COMPLETED")
        sanitized = json.dumps(events, ensure_ascii=False)
        for private in ("私人地点99号", self.driver.scope, self.token, response["task_id"], response["memory_task_id"]):
            self.assertNotIn(private, sanitized)

        inbox = self.root / "evolution.sqlite3"
        with patch.object(self.store, "acknowledge_evolution_events", side_effect=OSError("interrupted before ack")):
            with self.assertRaisesRegex(OSError, "interrupted before ack"):
                deliver_pending(self.store, inbox)
        self.assertEqual(self.store.pending_evolution_events(), events)
        self.assertEqual(deliver_pending(self.store, inbox), {"selected": 1, "inserted": 0, "duplicates": 1})
        self.assertEqual(self.store.pending_evolution_events(), [])
        with closing(sqlite3.connect(inbox)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM evolution_inbox").fetchone()[0], 1)

    async def test_rolled_back_arrival_does_not_publish_an_outcome(self):
        manager = build_memory(self.store)
        result = await manager.submit(self.driver, "导航到超市")
        await manager.drive(self.driver, result["memory_task_id"], result["task_id"])
        with patch.object(self.store.personal, "record_visit", side_effect=RuntimeError("arrival rollback")):
            with self.assertRaisesRegex(RuntimeError, "arrival rollback"):
                await manager.submit(self.driver, "/arrive 超市")
        self.assertEqual(self.store.pending_evolution_events(), [])
        self.assertEqual(self.store.tasks(self.driver)[0]["status"], "WAITING_EVENT")
