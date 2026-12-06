import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from carbin_agent.adapters.sqlite_store import SqliteStore, StoreConflict
from carbin_agent.agents.roles import FakeModel
from carbin_agent.agents.task_access import TaskAuthorization
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway, simulated_readers
from carbin_agent.cabin.demo_replay import DemoInterruption, DemoStore
from carbin_agent.cabin.domain import Candidate
from carbin_agent.cabin.navigation_summary import confirmed_navigation_receipt, summarize_navigation
from carbin_agent.cabin.task_trace import build_task_nodes
from carbin_agent.cabin.workflow import CabinCommands, TripWorkflow


class WorkflowTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.path = Path(self.directory.name) / "test.sqlite3"
        self.store = SqliteStore(self.path)

    def tearDown(self):
        self.store.close()
        self.directory.cleanup()

    def reopen(self, store_type=SqliteStore):
        self.store.close()
        self.store = store_type(self.path)

    def build(self, readers=None, model=None, navigation=None):
        model = model or FakeModel()
        gateway = ToolGateway(
            simulated_readers() if readers is None else readers,
            navigation or SimulatedNavigation(self.store),
        )
        return CabinCommands(self.store, model, gateway), TripWorkflow(self.store, model, gateway)

    def task_nodes(self, run):
        return build_task_nodes(
            self.store, run, summarize_navigation(self.store, run),
            events=self.store.get_events(run.task_id), active=False,
        )

    async def test_arrival_edit_cancel_and_start_another_trip(self):
        commands, workflow = self.build()
        start = await commands.submit("从公司出发，先去面包店再去超市再回家")
        initial = await workflow.execute(start.task_id)
        self.assertEqual(initial.status, "completed")
        await commands.submit("/arrive 面包店")
        before = self.store.get_trip()
        self.assertIn("天气", (await commands.submit("等会儿下雨吗？")).message)
        self.assertEqual(before, self.store.get_trip())

        change = await commands.submit("把超市换成商场，最后还是回家")
        self.assertEqual((await workflow.execute(change.task_id)).status, "completed")
        trip = self.store.get_trip()
        self.assertEqual(trip.completed, ("面包店",))
        self.assertEqual(trip.applied_stops, ("商场", "家"))
        historical = summarize_navigation(self.store, initial)
        self.assertEqual(historical.outcome, "success")
        self.assertIn("面包店 → 超市 → 家", historical.message)
        self.assertNotIn("商场", historical.message)
        await commands.submit("/arrive 商场")
        await commands.submit("/arrive 家")
        self.assertEqual(self.store.get_trip().status, "completed")

        second = await commands.submit("/start 家 医院")
        self.assertEqual((await workflow.execute(second.task_id)).status, "completed")
        cancel = await commands.submit("/cancel")
        self.assertEqual((await workflow.execute(cancel.task_id)).status, "completed")
        self.assertEqual(self.store.get_trip().status, "cancelled")

    async def test_restart_reuses_the_completed_worker(self):
        readers = simulated_readers()
        base_map, base_traffic = readers["map"], readers["traffic"]
        map_done = asyncio.Event()
        traffic_started = asyncio.Event()
        keep_waiting = asyncio.Event()
        map_calls = 0

        async def map_reader(arguments):
            nonlocal map_calls
            map_calls += 1
            result = await base_map(arguments)
            map_done.set()
            return result

        async def traffic_reader(arguments):
            traffic_started.set()
            await keep_waiting.wait()
            return await base_traffic(arguments)

        readers.update(map=map_reader, traffic=traffic_reader)
        commands, workflow = self.build(readers)
        start = await commands.submit("/start 公司 超市 家")
        pending = asyncio.create_task(workflow.execute(start.task_id))
        try:
            async with asyncio.timeout(2):
                await map_done.wait()
                await traffic_started.wait()
            self.assertEqual(self.store.get_step(start.task_id, "worker:0:map").status, "completed")
        finally:
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
        self.reopen()
        keep_waiting.set()
        _, resumed = self.build(readers)
        run = await resumed.execute(start.task_id)
        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(map_calls, 1)
        self.assertEqual(self.store.get_step(start.task_id, "worker:0:traffic").attempt, 2)

    async def test_lost_navigation_receipt_is_found_without_new_attempt(self):
        self.reopen(DemoStore)
        commands, workflow = self.build()
        start = await commands.submit("/start 公司 超市 家")
        self.store.lose_next_receipt = True
        with self.assertRaises(DemoInterruption):
            await workflow.execute(start.task_id)

        operation_id = f"{start.task_id}:navigation"
        receipt = self.store.navigation_receipt(operation_id)
        attempts = self.store.get_run(start.task_id).total_attempts
        self.assertIsNotNone(receipt)
        self.assertIsNone(self.store.get_trip().applied_revision)

        self.reopen()
        _, resumed = self.build()
        run = await resumed.execute(start.task_id)
        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(run.total_attempts, attempts)
        self.assertEqual(self.store.navigation_receipt(operation_id), receipt)
        self.assertEqual(self.store.get_trip().applied_stops, ("超市", "家"))
        completion, = [
            event for event in self.store.get_events(run.task_id)
            if event["kind"] == "step_completed" and event["detail"]["step_id"] == "navigation"
        ]
        self.assertTrue(completion["detail"]["recovered"])
        navigation, = [node for node in self.task_nodes(run) if node["step_id"] == "navigation"]
        self.assertEqual(navigation["label"], "查回导航回执")
        self.assertIsNone(navigation["duration_ms"])

    async def test_summary_waits_for_confirmation_even_if_adapter_already_wrote(self):
        class UncertainNavigation(SimulatedNavigation):
            async def apply_navigation(self, *request):
                await super().apply_navigation(*request)
                raise TimeoutError("lost acknowledgement")

            async def lookup_navigation(self, operation_id):
                return None

        commands, workflow = self.build(navigation=UncertainNavigation(self.store))
        start = await commands.submit("/start 公司 家")
        pending = await workflow.execute(start.task_id)
        self.assertEqual(pending.status, "needs_reconciliation")
        self.assertIsNotNone(self.store.navigation_receipt(f"{pending.task_id}:navigation"))
        self.assertIsNone(confirmed_navigation_receipt(self.store, pending))
        summary = summarize_navigation(self.store, pending)
        self.assertEqual((summary.outcome, summary.reason_code), ("pending", "receipt_unconfirmed"))
        self.assertEqual(summary.completed, ())

        self.reopen()
        _, resumed = self.build()
        recovered = await resumed.execute(start.task_id)
        self.assertEqual(recovered.total_attempts, pending.total_attempts)
        self.assertEqual(summarize_navigation(self.store, recovered).outcome, "success")
        nodes = self.task_nodes(recovered)
        submission, lookup = [node for node in nodes if node["step_id"] == "navigation"]
        self.assertEqual((submission["status"], submission["attempt"]), ("failed", 1))
        self.assertEqual((lookup["status"], lookup["attempt"]), ("completed", 1))
        waiting = next(node for node in nodes if node["status"] == "pending")
        self.assertLess(nodes.index(submission), nodes.index(waiting))
        self.assertLess(nodes.index(waiting), nodes.index(lookup))

    async def test_completed_status_alone_is_not_a_confirmed_navigation_receipt(self):
        commands, _ = self.build()
        start = await commands.submit("/start 公司 家")
        self.store.finish_run(start.task_id, "completed")
        run = self.store.get_run(start.task_id)
        summary = summarize_navigation(self.store, run)
        self.assertEqual((summary.outcome, summary.reason_code), ("pending", "receipt_missing"))
        self.assertEqual(summary.completed, ())

    async def test_old_route_cannot_commit_after_user_changes_destination(self):
        readers = simulated_readers()
        base_map = readers["map"]
        old_started = asyncio.Event()
        release_old = asyncio.Event()

        async def map_reader(arguments):
            if arguments["revision"] == 1:
                old_started.set()
                await release_old.wait()
            return await base_map(arguments)

        readers["map"] = map_reader
        commands, workflow = self.build(readers)
        start = await commands.submit("/start 公司 超市 家")
        old = asyncio.create_task(workflow.execute(start.task_id))
        try:
            await asyncio.wait_for(old_started.wait(), timeout=2)
            change = await commands.submit("/replace 超市 商场")
            new = await workflow.execute(change.task_id)
            self.assertEqual(new.status, "completed", new.error)
            with self.assertRaises(StoreConflict):
                self.store.apply_navigation(
                    new.trip_id, 1, "late-operation", "route", ("超市", "家")
                )
        finally:
            release_old.set()
            old_result = await old
        self.assertEqual(old_result.status, "superseded")
        self.assertEqual(summarize_navigation(self.store, old_result).outcome, "superseded")
        self.assertIsNone(self.store.navigation_receipt(f"{start.task_id}:navigation"))
        self.assertEqual(self.store.get_trip().applied_stops, ("商场", "家"))

    async def test_critic_reworks_only_the_map_branch(self):
        calls = {"map": 0, "traffic": 0}
        readers = simulated_readers()
        base_map, base_traffic = readers["map"], readers["traffic"]

        async def map_reader(arguments):
            calls["map"] += 1
            result = await base_map(arguments)
            if arguments["rework"] == 0:
                result["stops"] = result["stops"][:-1]
            return result

        async def traffic_reader(arguments):
            calls["traffic"] += 1
            return await base_traffic(arguments)

        readers.update(map=map_reader, traffic=traffic_reader)
        commands, workflow = self.build(readers)
        start = await commands.submit("/start 公司 超市 家")
        run = await workflow.execute(start.task_id)
        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(calls, {"map": 2, "traffic": 1})
        self.assertEqual(self.store.get_checkpoints(run.task_id)["reviewing"]["state"]["round"], 1)

    async def test_summary_records_rework_limit_without_applying_candidate(self):
        async def incomplete_map(arguments):
            result = await simulated_readers()["map"](arguments)
            return result | {"stops": result["stops"][:-1]}

        commands, workflow = self.build({"map": incomplete_map})
        start = await commands.submit("/start 公司 超市 家")
        run = await workflow.execute(start.task_id)
        self.assertEqual(run.status, "failed")
        self.assertIsNone(self.store.navigation_receipt(f"{run.task_id}:navigation"))
        self.assertIsNone(self.store.get_step(run.task_id, "worker:2:map"))
        self.reopen()
        summary = summarize_navigation(self.store, self.store.get_run(run.task_id))
        self.assertEqual((summary.outcome, summary.reason_code), ("failed", "rework_limit"))
        self.assertIn("已达到返工轮次上限", summary.message)
        self.assertEqual(summary.completed, ())
        nodes = self.task_nodes(run)
        reviews = [node for node in nodes if node["role"] == "Critic"]
        self.assertEqual([(node["round"], node["status"]) for node in reviews], [(1, "rework"), (2, "rework")])
        self.assertFalse(any(node["step_id"] == "navigation" for node in nodes))

    async def test_denied_required_worker_prevents_all_queries_and_navigation(self):
        class TrafficFirstModel(FakeModel):
            async def plan(self, trip):
                return ("traffic", "map")

        async def unexpected_query(arguments):
            self.fail("前置地图授权被拒绝后不应调用地图或路况")

        commands, workflow = self.build(
            {"map": unexpected_query, "traffic": unexpected_query}, model=TrafficFirstModel(),
        )
        submission = await commands.submit("/start 公司 家")

        def authorize(request):
            if request.tool == "map":
                return TaskAuthorization(request.task_digest, False, "地图任务被拒绝")
            return TaskAuthorization(request.task_digest, True)

        with patch.object(workflow.security, "authorize", side_effect=authorize):
            run = await workflow.execute(submission.task_id)

        self.assertEqual(run.status, "failed")
        self.assertEqual(run.error, "地图任务被拒绝")
        self.assertTrue(self.store.get_step(run.task_id, "security:authorize:0:traffic").result["allowed"])
        self.assertFalse(self.store.get_step(run.task_id, "security:authorize:0:map").result["allowed"])
        self.assertIsNone(self.store.get_step(run.task_id, "worker:0:traffic"))
        self.assertIsNone(self.store.get_step(run.task_id, "worker:0:map"))
        self.assertIsNone(self.store.navigation_receipt(f"{run.task_id}:navigation"))
        summary = summarize_navigation(self.store, run)
        self.assertEqual((summary.outcome, summary.reason_code), ("failed", "security_denied"))
        self.assertIn(run.error, summary.message)

    async def test_denied_optional_worker_is_skipped_and_map_can_continue(self):
        readers = simulated_readers()

        async def unexpected_traffic(arguments):
            self.fail("未经授权的路况任务不应调用工具")

        readers["traffic"] = unexpected_traffic
        commands, workflow = self.build(readers)
        submission = await commands.submit("/start 公司 家")

        def authorize(request):
            return TaskAuthorization(request.task_digest, request.tool == "map")

        with patch.object(workflow.security, "authorize", side_effect=authorize):
            run = await workflow.execute(submission.task_id)

        self.assertEqual(run.status, "completed", run.error)
        self.assertFalse(self.store.get_step(run.task_id, "security:authorize:0:traffic").result["allowed"])
        self.assertIsNone(self.store.get_step(run.task_id, "worker:0:traffic"))
        self.assertEqual(self.store.get_step(run.task_id, "worker:0:map").status, "completed")
        summary = summarize_navigation(self.store, run)
        self.assertEqual((summary.outcome, summary.reason_code), ("partial", "traffic_not_authorized"))
        self.assertIn("模拟导航已确认", summary.message)
        self.assertEqual(summary.pending, ("路况信息",))

    async def test_summary_reports_planned_traffic_unavailable(self):
        async def unavailable_traffic(arguments):
            raise TimeoutError("traffic unavailable")

        readers = simulated_readers() | {"traffic": unavailable_traffic}
        commands, workflow = self.build(readers)
        start = await commands.submit("/start 公司 家")
        run = await workflow.execute(start.task_id)
        self.assertEqual(run.status, "completed")
        self.assertEqual(self.store.get_step(run.task_id, "worker:0:traffic").attempt, 2)
        summary = summarize_navigation(self.store, run)
        self.assertEqual((summary.outcome, summary.reason_code), ("partial", "traffic_unavailable"))
        self.assertIsNotNone(confirmed_navigation_receipt(self.store, run))

    async def test_completed_worker_from_legacy_database_is_reused(self):
        map_reader = simulated_readers()["map"]

        async def unexpected_map(arguments):
            self.fail("恢复时应复用数据库里的地图结果")

        commands, workflow = self.build({"map": unexpected_map})
        submission = await commands.submit("/start 公司 家")
        evidence = await map_reader({"origin": "公司", "stops": ["家"], "revision": 1, "rework": 0})
        attempt = self.store.begin_step(submission.task_id, "worker:0:map", "tool")
        self.store.complete_step(submission.task_id, "worker:0:map", attempt, evidence)

        run = await workflow.execute(submission.task_id)

        self.assertEqual(run.status, "completed", run.error)
        self.assertTrue(self.store.get_step(run.task_id, "security:authorize:0:map").result["allowed"])
        self.assertEqual(self.store.get_step(run.task_id, "worker:0:map").result, evidence)

    async def test_gateway_requires_permissions_and_both_current_reviews(self):
        commands, _ = self.build()
        await commands.submit("/start 公司 超市 家")
        trip = self.store.get_trip()
        model = FakeModel()
        gateway = ToolGateway(simulated_readers(), SimulatedNavigation(self.store))
        candidate = Candidate(trip.trip_id, trip.revision, trip.remaining, {})
        security = await model.security(trip, candidate)
        with self.assertRaises(PermissionError):
            await gateway.read("critic", "weather", {"region": "公司"})
        with self.assertRaises(PermissionError):
            await gateway.commit("worker", trip, candidate, (), "forbidden", "route")
        with self.assertRaises(PermissionError):
            await gateway.commit("runtime", trip, candidate, (security,), "forbidden", "route")
        self.assertIsNone(self.store.navigation_receipt("forbidden"))

    async def test_navigation_adapter_is_replaceable_and_queries_after_a_timeout(self):
        class ExternalNavigation:
            def __init__(self):
                self.receipts = {}
                self.calls = 0
                self.lookups = 0

            async def apply_navigation(self, trip_id, revision, operation_id, kind, stops):
                self.calls += 1
                if operation_id in self.receipts:
                    return self.receipts[operation_id]
                self.receipts[operation_id] = {
                    "trip_id": trip_id, "revision": revision, "operation_id": operation_id,
                    "kind": kind, "stops": list(stops), "applied_at": 0,
                }
                raise TimeoutError("receipt lost")

            async def lookup_navigation(self, operation_id):
                self.lookups += 1
                return self.receipts.get(operation_id)

        adapter = ExternalNavigation()
        commands, workflow = self.build(navigation=adapter)
        start = await commands.submit("/start 公司 家")
        run = await workflow.execute(start.task_id)
        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual((adapter.calls, adapter.lookups), (1, 1))
        self.assertIsNone(self.store.navigation_receipt(f"{start.task_id}:navigation"))
        self.assertEqual(self.store.get_trip().applied_stops, ("家",))
        self.assertEqual(confirmed_navigation_receipt(self.store, run)["stops"], ["家"])
        self.assertEqual(summarize_navigation(self.store, run).outcome, "success")
