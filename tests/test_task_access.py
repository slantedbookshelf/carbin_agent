import asyncio
from dataclasses import replace
import time
import unittest
from unittest.mock import patch

from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.roles import FakeModel
from carbin_agent.agents.task_access import TaskAuthorization, ToolTask, WorkerAuthorizationRequest, WorkerTask
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway, authorize_cabin_tool
from carbin_agent.bootstrap import build
from carbin_agent.cabin.domain import Trip


class TaskAccessTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.trip = Trip.start("trip-1", "公司", ("超市", "家"))
        self.task = WorkerTask(
            "task-1", "worker:0:map", "map-agent", self.trip.trip_id, self.trip.revision,
            "map", self.trip.origin, self.trip.remaining, 0,
        )
        self.authorization = TaskAuthorization(self.task.digest, True)
        self.calls = []
        self.store = SqliteStore(":memory:")
        self.addCleanup(self.store.close)
        self.gateway = ToolGateway(
            dict.fromkeys(("map", "traffic", "weather"), self.recording_reader), SimulatedNavigation(self.store),
        )

    async def recording_reader(self, arguments):
        self.calls.append(arguments)
        return arguments

    def access(self, task=None, authorization=None, *, deadline_at=None):
        return self.gateway.worker_access(
            task if task is not None else self.task,
            authorization if authorization is not None else self.authorization,
            current_trip=lambda: self.trip,
            deadline_at=deadline_at if deadline_at is not None else time.time() + 10,
        )

    async def test_bound_reader_rejects_other_agents_tasks_tools_and_resources(self):
        with self.assertRaises(PermissionError):
            await self.gateway.read("worker", "map", self.task.arguments)

        with self.access() as read:
            for change in (
                {"agent_id": "another-agent"}, {"task_id": "another-task"}, {"step_id": "another-step"},
                {"trip_id": "another-trip"}, {"revision": 2}, {"tool": "traffic"},
                {"origin": "商场"}, {"stops": ("商场", "家")}, {"round_index": 1},
            ):
                with self.subTest(change=change), self.assertRaises(PermissionError):
                    await read(replace(self.task, **change))
            self.assertEqual(self.calls, [])

            edited_copy = self.task.arguments
            edited_copy["stops"][0] = "商场"
            self.assertEqual(
                await read(self.task),
                {"origin": "公司", "stops": ["超市", "家"], "revision": 1, "rework": 0},
            )

        with self.assertRaises(PermissionError):
            await read(self.task)
        self.assertEqual(len(self.calls), 1)

    async def test_denied_mismatched_expired_and_unpermitted_grants_never_read(self):
        for authorization in (TaskAuthorization(self.task.digest, False, "denied"), TaskAuthorization("0" * 64, True)):
            with self.assertRaises(PermissionError):
                with self.access(authorization=authorization):
                    self.fail("Invalid authorization was accepted")

        with self.assertRaises(PermissionError):
            with self.access(deadline_at=time.time() - 1):
                self.fail("Expired authorization was accepted")

        weather = replace(self.task, tool="weather")
        with self.assertRaises(PermissionError):
            with self.access(weather, TaskAuthorization(weather.digest, True)):
                self.fail("Worker gained another role's tool")

        self.assertEqual(self.calls, [])

    async def test_scope_checks_the_latest_trip_even_if_the_revision_stays_the_same(self):
        with self.access() as read:
            self.trip = replace(self.trip, completed=("超市",))
            with self.assertRaises(PermissionError):
                await read(self.task)
        self.assertEqual(self.calls, [])

    async def test_late_reader_result_is_rejected_after_the_trip_changes(self):
        started = asyncio.Event()
        released = asyncio.Event()

        async def delayed_map(arguments):
            started.set()
            await released.wait()
            return arguments

        self.gateway = ToolGateway({"map": delayed_map}, SimulatedNavigation(self.store))
        with self.access() as read:
            pending = asyncio.create_task(read(self.task))
            await asyncio.wait_for(started.wait(), timeout=2)
            self.trip = self.trip.replace_stop("超市", "商场")
            released.set()
            with self.assertRaises(PermissionError):
                await pending

    def test_security_request_does_not_expose_places_and_stored_decision_is_validated(self):
        request = WorkerAuthorizationRequest.from_task(self.task).to_dict()
        self.assertEqual(request["stop_count"], 2)
        self.assertEqual(request["task_digest"], self.task.digest)
        for place in (self.task.origin, *self.task.stops):
            self.assertNotIn(place, request.values())
        self.assertNotIn("origin", request)
        self.assertNotIn("stops", request)
        self.assertEqual(TaskAuthorization.from_dict(self.authorization.to_dict()), self.authorization)
        with self.assertRaises(ValueError):
            TaskAuthorization.from_dict({**self.authorization.to_dict(), "allowed": "yes"})

    async def test_cabin_tools_reject_direct_roles_and_scope_a_grant_to_one_call(self):
        with self.assertRaises(PermissionError):
            await self.gateway.read("lead", "weather", {"region": "公司"})
        with self.assertRaises(PermissionError):
            await self.gateway.read_cabin_state("weather", {"region": "公司"})
        with self.assertRaises(PermissionError):
            await self.gateway.write_vehicle("runtime", "vehicle_set_climate", {"temperature_c": 23}, "command")
        task = ToolTask.create("turn-1", "step-1", "weather", {"region": "公司"}, writes=False)
        with self.gateway.cabin_access(task, authorize_cabin_tool(task), time.monotonic() + 2,
                                       self.recording_reader) as invoke:
            with self.assertRaises(PermissionError):
                await invoke(replace(task, scope="other-turn"))
            self.assertEqual(await invoke(task), {"region": "公司"})
            with self.assertRaises(PermissionError):
                await invoke(task)
        self.assertEqual(self.calls, [{"region": "公司"}])

    async def test_security_denial_prevents_the_vehicle_write(self):
        commands, _ = build(self.store, FakeModel())
        authorize = commands.execution.security.authorize_tool
        def deny_write(task):
            return TaskAuthorization(task.digest, False, "拒绝写入") if task.writes else authorize(task)

        with patch.object(commands.execution.security, "authorize_tool", side_effect=deny_write):
            with self.assertRaisesRegex(PermissionError, "拒绝写入"):
                await commands.submit("空调调到24度")
        self.assertEqual(self.store.recent_vehicle_actions(), [])
