from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from carbin_agent.adapters.memory_store import MemoryStore
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.experiment import ExperimentConfig
from carbin_agent.agents.roles import FakeModel
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway
from carbin_agent.bootstrap import build, build_memory
from carbin_agent.cabin.domain import Candidate, Trip
from carbin_agent.cabin.task_trace import build_task_nodes
from carbin_agent.memory_maintenance import migrate_legacy


class ExperimentTests(unittest.IsolatedAsyncioTestCase):
    async def test_disabled_roles_stay_disabled_after_restart_and_across_navigation_legs(self):
        config = ExperimentConfig(name="lead-only", worker=False, security=False, critic=False)
        directory = self.enterContext(TemporaryDirectory())
        path = Path(directory) / "memory.sqlite3"
        with closing(MemoryStore(path)) as store:
            driver, _ = store.open_session("driver")
            manager = build_memory(store, experiment=config)
            await manager.submit(driver, "有点热")
            await manager.submit(driver, "调到24度")
            self.assertEqual(store.get_vehicle_state()["climate"]["temperature_c"], 24)
            start = await manager.submit(driver, "先去超市，再回家")
            first_id = start["task_id"]
            snapshot = store.get_run_experiment(first_id)

        with closing(MemoryStore(path)) as store:
            driver, _ = store.open_session("driver")
            manager = build_memory(store, experiment=ExperimentConfig())
            with (
                patch.object(manager.workflow.worker, "execute", side_effect=AssertionError("Worker was called")),
                patch.object(manager.workflow.security, "review", side_effect=AssertionError("Security was called")),
                patch.object(manager.workflow.security, "authorize", side_effect=AssertionError("Security was called")),
                patch.object(manager.workflow.critic, "review", side_effect=AssertionError("Critic was called")),
            ):
                await manager.drive(driver, start["memory_task_id"], first_id)
                await manager.submit(driver, "/arrive 超市", expected_run_id=first_id)
                second = await manager.submit(driver, "/continue", expected_run_id=first_id)
                second_id = second["task_id"]
                await manager.drive(driver, second["memory_task_id"], second_id)
            for run_id in (first_id, second_id):
                self.assertEqual(store.get_run_experiment(run_id), snapshot)
                run = store.get_run(run_id)
                self.assertEqual(run.status, "completed", run.error)
                self.assertIsNotNone(store.navigation_receipt(f"{run_id}:navigation"))
                nodes = build_task_nodes(store, run, None, events=store.get_events(run_id), active=False)
                map_node = next(node for node in nodes if node["step_id"] == "runtime:0:map")
                self.assertEqual(map_node["role"], "工作流")
                self.assertIsNone(store.get_step(run_id, "security:0"))
                self.assertIsNone(store.get_step(run_id, "critic:0"))

    async def test_no_review_still_requires_versioned_map_evidence(self):
        with closing(SqliteStore(":memory:")) as store:
            trip = Trip.start("test-trip", "公司", ("家",))
            tools = ToolGateway({}, SimulatedNavigation(store))
            candidate = Candidate(trip.trip_id, trip.revision, trip.remaining, {
                "map": {"revision": trip.revision + 1, "stops": list(trip.remaining)},
            })
            with self.assertRaisesRegex(PermissionError, "地图证据"):
                await tools.commit("runtime", trip, candidate, (), "test-operation", "route", review_roles=frozenset())

    async def test_migration_preserves_legacy_history_without_assigning_it_to_new_sessions(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        source, destination = root / "legacy.sqlite3", root / "memory.sqlite3"
        with closing(SqliteStore(source)) as store:
            commands, workflow = build(store, FakeModel())
            submitted = await commands.submit("/start 公司 家")
            await workflow.execute(submitted.task_id)
        with self.assertRaisesRegex(ValueError, "完成或取消"):
            migrate_legacy(source, destination)
        self.assertFalse(destination.exists())

        with closing(SqliteStore(source)) as store:
            commands, _ = build(store)
            await commands.submit("/arrive 家")
        original = source.read_bytes()
        with self.assertRaisesRegex(ValueError, "migrate-legacy"):
            MemoryStore(source)
        migrate_legacy(source, destination)
        self.assertEqual(source.read_bytes(), original)
        with closing(MemoryStore(destination)) as store:
            self.assertEqual(store.get_run(submitted.task_id).status, "completed")
            driver, _ = store.open_session("driver")
            self.assertEqual(store.tasks(driver), [])
            self.assertIsNone(store.trip_for(driver))
            manager = build_memory(store, experiment=ExperimentConfig())
            reply = await manager.submit(driver, "/start 家 超市")
            await manager.drive(driver, reply["memory_task_id"], reply["task_id"])
            self.assertEqual(store.get_run(reply["task_id"]).status, "completed")
        with self.assertRaises(FileExistsError):
            migrate_legacy(source, destination)
