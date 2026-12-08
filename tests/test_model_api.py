import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from queue import Empty, Queue
from threading import Thread
import unittest
from unittest.mock import patch

from carbin_agent.adapters.model_api import ModelAPIError, OpenAICompatibleModel
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.roles import CriticAgent, LeadAgent, SecurityAgent
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway, simulated_readers
from carbin_agent.agents.views import CriticReviewView, LeadView, SecurityReviewView
from carbin_agent.cabin.domain import Candidate, Command, Trip
from carbin_agent.cabin.workflow import CabinCommands, TripWorkflow


class ModelAPITests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"no_proxy": "127.0.0.1", "NO_PROXY": "127.0.0.1"}))
        self.calls = Queue()
        self.responses = Queue()
        calls, responses = self.calls, self.responses

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                calls.put((self.path, self.headers["Authorization"], body))
                try:
                    status, payload, headers = responses.get_nowait()
                except Empty:
                    status, payload, headers = 500, {}, {}
                encoded = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05})
        self.thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.thread.join)
        self.addCleanup(self.server.shutdown)
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/compat/v1"

    def model(self, *, base_url=None, json_mode=True):
        return OpenAICompatibleModel(
            base_url=base_url or self.base_url,
            api_key="test-only-token",
            model="fixture-model",
            timeout=2,
            json_mode=json_mode,
        )

    def respond(self, content):
        if isinstance(content, dict):
            content = json.dumps(content, ensure_ascii=False)
        self.responses.put((
            200, {"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}, {},
        ))

    def workflow(self):
        store = SqliteStore(":memory:")
        self.addCleanup(store.close)
        model = self.model()
        tools = ToolGateway(simulated_readers(), SimulatedNavigation(store))
        return store, CabinCommands(store, model, tools), TripWorkflow(store, model, tools)

    async def test_workflow_sends_real_model_requests_and_confirms_simulated_route(self):
        store, commands, workflow = self.workflow()
        self.respond({"kind": "start", "origin": "公司", "stops": ["超市", "家"]})
        self.respond({"tools": ["map", "traffic"]})
        self.respond({"allowed": True})
        self.respond({"allowed": True})

        submitted = await commands.submit("从公司去超市，再回家")
        run = await workflow.execute(submitted.task_id)

        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(store.get_trip().applied_stops, ("超市", "家"))
        for index in range(4):
            path, authorization, body = self.calls.get_nowait()
            self.assertEqual(path, "/compat/v1/chat/completions")
            self.assertEqual(authorization, "Bearer test-only-token")
            self.assertEqual(body["model"], "fixture-model")
            self.assertEqual(body["response_format"], {"type": "json_object"})
            messages = body["messages"]
            self.assertEqual([message["role"] for message in messages], ["system", "user"])
            if index == 0:
                self.assertIn("从公司去超市，再回家", json.loads(messages[1]["content"]).values())
        self.assertTrue(self.calls.empty())

    async def test_approvals_bind_to_local_role_trip_and_candidate(self):
        model = self.model()
        trip = Trip.start("trip-test", "公司", ("超市", "家"))
        candidate = Candidate(trip.trip_id, trip.revision, trip.stops, {})
        self.respond({"allowed": True})
        self.respond({"allowed": False, "reason": "需要地图证据", "rework": ["map"]})

        security = await model.security(trip, candidate)
        critic = await model.critique(trip, candidate)

        self.assertEqual((security.role, critic.role), ("security", "critic"))
        self.assertTrue(security.allowed)
        self.assertFalse(critic.allowed)
        self.assertEqual(critic.rework, ("map",))
        for approval in (security, critic):
            self.assertEqual(approval.trip_id, trip.trip_id)
            self.assertEqual(approval.revision, trip.revision)
            self.assertEqual(approval.candidate_digest, candidate.digest)

    async def test_agent_model_requests_only_include_their_role_views(self):
        model = self.model()
        trip = replace(
            Trip.start("trip-test", "private-start", ("previous-waypoint", "current-position", "家")),
            completed=("previous-waypoint", "current-position"),
        )
        candidate = Candidate(trip.trip_id, trip.revision, trip.remaining, {
            "map": {
                "revision": trip.revision, "stops": list(trip.remaining), "source": "amap",
                "distance_m": 1400, "duration_s": {"secret": "private-duration"},
                "origin": "private-map-origin", "locations": ["private-locations"],
                "polyline": ["private-polyline"],
            },
            "traffic": {
                "revision": trip.revision, "stops": ["private-unassigned-stop"],
                "source": {"account": "private-account"}, "delay_minutes": 2,
            },
            "other-worker": {"data": "private-other-worker"},
        })
        self.respond({"kind": "status"})
        self.respond({"allowed": True})
        self.respond({"allowed": True})

        await LeadAgent(model).interpret("请查看当前行程", LeadView.from_trip(trip))
        security = await SecurityAgent(model).review(SecurityReviewView.from_candidate(trip, candidate))
        critic = await CriticAgent(model).review(CriticReviewView.from_candidate(trip, candidate))

        def payload():
            _, _, body = self.calls.get_nowait()
            return json.loads(body["messages"][1]["content"])

        self.assertEqual(payload(), {
            "text": "请查看当前行程",
            "trip": {"status": "active", "current_location": "current-position", "destination": "家", "remaining": ["家"]},
        })
        self.assertEqual(payload(), {
            "trip_id": trip.trip_id, "revision": trip.revision, "status": "active", "action": "route",
            "candidate_trip_id": trip.trip_id, "candidate_revision": trip.revision,
            "candidate_digest": candidate.digest, "stop_count": 1,
        })
        critique_payload = payload()
        self.assertEqual(set(critique_payload), {
            "revision", "status", "remaining", "candidate_trip_id", "candidate_revision",
            "candidate_digest", "candidate_stops", "map_evidence", "traffic_evidence",
        })
        self.assertEqual(critique_payload["map_evidence"]["distance_m"], 1400)
        self.assertIsNone(critique_payload["map_evidence"]["duration_s"])
        self.assertIsNone(critique_payload["traffic_evidence"]["stops"])
        self.assertIsNone(critique_payload["traffic_evidence"]["source"])
        self.assertNotIn("private-", json.dumps(critique_payload))
        self.assertEqual(security.candidate_digest, candidate.digest)
        self.assertEqual(critic.candidate_digest, candidate.digest)

    async def test_chat_generation_uses_a_separate_prompt_and_only_dialogue_context(self):
        model = self.model()
        history = [{"user": "加班到很晚", "assistant": "辛苦了"}]
        self.respond({"kind": "chat"})
        self.respond({"reply": "加班到这么晚，难怪你有点累。"})
        self.assertEqual((await model.interpret("有点累", None)).kind, "chat")
        self.assertIn("加班", await model.reply_chat("有点累", history))
        _, _, routing = self.calls.get_nowait()
        _, _, generation = self.calls.get_nowait()
        self.assertNotEqual(routing["messages"][0], generation["messages"][0])
        self.assertEqual(json.loads(generation["messages"][1]["content"]), {"text": "有点累", "history": history})
        self.assertTrue(self.calls.empty())

    async def test_colloquial_navigation_uses_model_and_accepts_implicit_origin(self):
        utterance = "导航到中国政法大学海淀的校区"
        destination = "中国政法大学海淀校区"
        self.respond({"kind": "start", "stops": [destination]})

        command = await self.model().interpret(utterance, None)

        self.assertEqual(command, Command("start", stops=(destination,)))
        path, _, body = self.calls.get_nowait()
        self.assertEqual(path, "/compat/v1/chat/completions")
        self.assertEqual(json.loads(body["messages"][1]["content"])["text"], utterance)
        self.assertTrue(self.calls.empty())

    async def test_invalid_and_ambiguous_intents_cannot_create_a_trip(self):
        store, commands, _ = self.workflow()
        self.respond({"kind": "start", "origin": "公司", "stops": "家"})
        with self.assertRaises(ModelAPIError):
            await commands.submit("从公司出发")
        self.respond({"kind": "unknown"})
        self.assertIsNone((await commands.submit("去之前那个地方")).task_id)
        self.assertIsNone(store.get_trip())

    async def test_invalid_review_types_and_tools_are_rejected(self):
        model = self.model()
        trip = Trip.start("trip-test", "公司", ("家",))
        candidate = Candidate(trip.trip_id, trip.revision, trip.stops, {})
        self.respond({"allowed": "false"})
        with self.assertRaises(ModelAPIError):
            await model.security(trip, candidate)
        self.respond({"tools": ["map", "navigation"]})
        with self.assertRaises(ModelAPIError):
            await model.plan(trip)

    async def test_http_error_classification_and_secret_redaction(self):
        model = self.model()
        for status, error_type in ((401, ModelAPIError), (429, ConnectionError), (503, ConnectionError)):
            with self.subTest(status=status):
                self.responses.put((status, {"error": "sensitive body: test-only-token"}, {}))
                with self.assertRaises(error_type) as raised:
                    await model.interpret("查询行程状态", None)
                self.assertNotIn("test-only-token", str(raised.exception))
                self.assertNotIn("sensitive body", str(raised.exception))

    async def test_prompt_only_allows_json_fence_and_a_full_endpoint(self):
        endpoint = self.base_url + "/chat/completions"
        model = self.model(base_url=endpoint, json_mode=False)
        self.respond('```json\n{"kind": "status"}\n```')

        self.assertEqual(await model.interpret("查看状态", None), Command("status"))
        path, _, body = self.calls.get_nowait()
        self.assertEqual(path, "/compat/v1/chat/completions")
        self.assertNotIn("response_format", body)

    async def test_slash_commands_do_not_call_the_endpoint(self):
        model = self.model()

        self.assertEqual(await model.interpret("/status", None), Command("status"))
        self.assertTrue(self.calls.empty())

    async def test_redirect_does_not_forward_the_bearer_token(self):
        model = self.model()
        self.responses.put((302, {}, {"Location": "/redirect-target"}))

        with self.assertRaises(ModelAPIError):
            await model.interpret("查看状态", None)
        self.assertEqual(self.calls.get_nowait()[0], "/compat/v1/chat/completions")
        self.assertTrue(self.calls.empty())
