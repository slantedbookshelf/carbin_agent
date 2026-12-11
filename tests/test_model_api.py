import json
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from queue import Empty, Queue
from threading import Thread
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from carbin_agent.adapters.bocha import BochaSearch
from carbin_agent.adapters.memory_store import MemoryStore
from carbin_agent.adapters.model_api import ModelAPIError, OpenAICompatibleModel
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.roles import CriticAgent, LeadAgent, SecurityAgent
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway, simulated_readers
from carbin_agent.agents.views import CriticReviewView, LeadView, SecurityReviewView
from carbin_agent.bootstrap import build_memory
from carbin_agent.cabin.conversation import ConversationTurn
from carbin_agent.cabin.domain import Candidate, Command, Trip
from carbin_agent.cabin.knowledge import KnowledgeSearchError, KnowledgeSource
from carbin_agent.cabin.vehicle import VehicleControls
from carbin_agent.cabin.workflow import CabinCommands, TripWorkflow
from carbin_agent.web.server import _CabinApplication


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

    @staticmethod
    def intent(text, action, slots=None, *, act="new_request", domain=None, mode="requested", operation=None,
               confidence=0.98, context_ref=None):
        slots = slots or {}
        return {
            "source": text, "dialogue_act": act, "domain": action.split(".")[0] if action else domain,
            "action": action, "execution_intent": mode, "slots": slots, "requested_operation": operation,
            "confidence": {
                "dialogue_act": confidence if act else None,
                "domain": confidence if action or domain else None,
                "action": confidence if action or operation else None,
                "slots": confidence if slots else None, "context_resolution": confidence if context_ref else None,
            },
            "depends_on": [], "context_ref": context_ref,
        }

    def workflow(self):
        store = SqliteStore(":memory:")
        self.addCleanup(store.close)
        model = self.model()
        tools = ToolGateway(simulated_readers(), SimulatedNavigation(store), vehicle=VehicleControls(store))
        return store, CabinCommands(store, model, tools), TripWorkflow(store, model, tools)

    async def test_workflow_sends_real_model_requests_and_confirms_simulated_route(self):
        store, commands, workflow = self.workflow()
        self.respond({"intents": [
            self.intent("从公司去超市，再回家", "navigation.start", {"origin": "公司", "stops": ["超市", "家"]}),
        ]})
        self.respond({"tools": ["map", "traffic"]})
        self.respond({"allowed": True})
        self.respond({"allowed": True})

        submitted = await commands.submit("从公司去超市，再回家")
        run = await workflow.execute(submitted.task_id)

        self.assertEqual(run.status, "completed", run.error)
        self.assertEqual(submitted.intent_batch.intents[0].action, "navigation.start")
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

    async def test_informational_chat_accepts_point_seven_confidence_in_memory_mode(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        manager = build_memory(store, self.model())
        session, _ = store.open_session()

        text = "我好困"
        candidate = self.intent(text, "social.reply", act="statement", mode="informational", confidence=0.70)
        candidate["confidence"].update(dialogue_act=0.80, slots=0.90)
        self.respond({"intents": [candidate]})
        self.respond({"reply": "听起来你有点累了。"})
        response = await manager.submit(session, text)
        item, = response["intent_result"]["intents"]
        self.assertEqual(item["resolution_status"], "resolved")
        self.assertEqual(item["actionability"], "informational")
        self.assertEqual(response["message"], "听起来你有点累了。")
        self.assertIsNone(response["task_id"])

        weather = "查一下天气"
        self.respond({"intents": [self.intent(weather, "weather.get_current", confidence=0.70)]})
        response = await manager.submit(session, weather)
        item, = response["intent_result"]["intents"]
        self.assertEqual(item["resolution_status"], "low_confidence")
        self.assertEqual(self.calls.qsize(), 3)

    async def test_online_encyclopedia_answers_with_citations_and_inherits_a_topic(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        sources = (
            KnowledgeSource("通用介绍", "https://example.com/general", "区分交流充电和直流充电。"),
            KnowledgeSource("电池研究", "https://example.com/battery", "温度会影响可接受的充电功率。"),
        )
        search = AsyncMock(return_value=sources)
        app = _CabinApplication(
            store, self.model(), backend="api", model_timeout=2, run_timeout=30,
            knowledge=SimpleNamespace(search=search, timeout=2),
        )
        session = await app.memory_session(None, None)
        token = session["memory_token"]
        question = "快充和慢充有什么区别？"
        follow_up = "那冬天呢？"
        for text, ref, expected_query in ((question, None, question), (follow_up, "recent_knowledge", f"{question} {follow_up}")):
            self.respond({"intents": [self.intent(
                text, "general_qa.search", act="follow_up" if ref else "new_request", mode="question", context_ref=ref,
            )]})
            self.respond({"answer": "温度会影响可接受的充电功率。", "citations": [2]})
            self.respond({"allowed": True})
            result = await app.submit(text, token=token)
            self.assertEqual(result["knowledge_sources"][0]["url"], sources[1].url)
            self.assertEqual(len(result["knowledge_sources"]), 1)
            self.assertEqual(result["message"], "温度会影响可接受的充电功率。")
            self.assertIsNone(result["task_id"])
            search.assert_awaited_with(expected_query)
            _, _, lead = self.calls.get_nowait()
            self.assertEqual("recent_knowledge" in json.loads(lead["messages"][1]["content"])
                             .get("context", {}).get("targets", {}), bool(ref))
            _, _, generation = self.calls.get_nowait()
            evidence = json.loads(generation["messages"][1]["content"])
            self.assertEqual(evidence["question"], expected_query)
            self.assertEqual(evidence["sources"][1]["id"], 2)
            self.assertNotIn("url", evidence["sources"][1])
            _, _, review = self.calls.get_nowait()
            review_data = json.loads(review["messages"][1]["content"])
            self.assertEqual(review_data["sources"], [{"title": sources[1].title, "excerpt": sources[1].excerpt}])
        self.assertEqual(search.await_count, 2)
        store.record_tool_call({
            "source": "mcp", "service": "unscoped", "tool": "external", "status": "completed", "at": 0,
        })
        state = await app.state(token=token)
        labels = {node["label"] for node in state["conversation_nodes"]}
        self.assertTrue({"识别意图", "联网搜索", "生成百科回答", "审查百科回答"}.issubset(labels))
        calls = state["tool_calls"]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertEqual((call["source"], call["service"], call["tool"]), ("http", "博查", "bocha_web_search"))
            self.assertEqual(call["status"], "completed")
            self.assertEqual(call["result"]["result_count"], 2)
            self.assertEqual(call["result"]["pages"][1], {"title": sources[1].title, "url": sources[1].url})
        other = await app.memory_session(None, None)
        self.assertEqual((await app.state(token=other["memory_token"]))["tool_calls"], [])
        self.assertEqual(store.recent_vehicle_actions(), [])
        self.assertIsNone(store.get_trip())

    async def test_online_encyclopedia_reports_search_failure_and_preserves_sources_on_bad_citation(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        source = KnowledgeSource("充电资料", "https://example.com/charging", "车载充电机将交流电转换为直流电。")
        search = AsyncMock(side_effect=[TimeoutError(), (), (source,)])
        app = _CabinApplication(
            store, self.model(), backend="api", model_timeout=2, run_timeout=30,
            knowledge=SimpleNamespace(search=search, timeout=2),
        )
        session = await app.memory_session(None, None)
        token = session["memory_token"]
        question = "什么是交流充电？"
        candidate = self.intent(question, "general_qa.search", mode="question")

        self.respond({"intents": [candidate]})
        result = await app.submit(question, token=token)
        self.assertIn("联网搜索超时", result["message"])
        self.assertEqual(self.calls.qsize(), 1)

        self.respond({"intents": [candidate]})
        result = await app.submit(question, token=token)
        self.assertIn("没有搜到相关资料", result["message"])
        self.assertEqual(self.calls.qsize(), 2)

        self.respond({"intents": [candidate]})
        self.respond({"answer": "无法核实的内容。", "citations": [2]})
        result = await app.submit(question, token=token)
        self.assertIn("暂时没能整理", result["message"])
        self.assertNotIn("无法核实", result["message"])
        self.assertEqual(result["knowledge_sources"][0]["url"], source.url)
        calls = (await app.state(token=token))["tool_calls"]
        nonempty, empty, failed = calls
        self.assertEqual(nonempty["status"], "completed")
        self.assertEqual(empty["result"]["result_count"], 0)
        self.assertEqual((failed["status"], failed["error"]), ("failed", "search_timeout"))

    async def test_encyclopedia_rechecks_only_one_reworked_lookup_after_critic_rejection(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        source = KnowledgeSource("充电资料", "https://example.com/charging", "车载充电机将交流电转换为直流电。")
        search = AsyncMock(return_value=(source,))
        manager = build_memory(store, self.model(), knowledge=SimpleNamespace(search=search, timeout=2))
        session, _ = store.open_session()
        question = "什么是交流充电？"
        self.respond({"intents": [self.intent(question, "general_qa.search", mode="question")]})
        for _ in range(2):
            self.respond({"answer": "不应直接展示的结论。", "citations": [1]})
            self.respond({"allowed": False})
        result = await manager.submit(session, question)
        self.assertIn("资料不足以支持", result["message"])
        self.assertNotIn("不应直接展示", result["message"])
        self.assertEqual([call.args[0] for call in search.await_args_list], [question, f"{question} 权威资料"])
        self.assertEqual(self.calls.qsize(), 5)

    async def test_bocha_adapter_sends_search_and_filters_unusable_sources(self):
        self.responses.put((200, {"code": 200, "data": {"webPages": {"value": [
            {"name": "网页标题", "url": "https://example.com/charging", "summary": "摘要"},
            {"name": "重复网页", "url": "https://example.com/charging", "summary": "重复摘要"},
            {"name": "无效链接", "url": "javascript:alert(1)", "summary": "无效摘要"},
            {"name": "另一条", "url": "https://example.com/second", "snippet": "简短片段"},
        ]}}}, {}))
        provider = BochaSearch("fixture-bocha-key", timeout=2)
        with patch("carbin_agent.adapters.bocha._SEARCH_URL", self.base_url + "/v1/web-search"):
            sources = await provider.search("什么是快充")
        self.assertEqual([source.excerpt for source in sources], ["摘要", "简短片段"])
        path, authorization, body = self.calls.get_nowait()
        self.assertTrue(path.endswith("/v1/web-search"))
        self.assertEqual(authorization, "Bearer fixture-bocha-key")
        self.assertEqual(body, {"query": "什么是快充", "summary": True, "count": 5})

    async def test_bocha_adapter_distinguishes_exhausted_quota_from_an_invalid_key(self):
        provider = BochaSearch("fixture-bocha-key", timeout=2)
        with patch("carbin_agent.adapters.bocha._SEARCH_URL", self.base_url + "/v1/web-search"):
            for status, code in ((401, "authorization"), (403, "quota_exhausted")):
                with self.subTest(status=status):
                    self.responses.put((status, {"code": str(status)}, {}))
                    with self.assertRaises(KnowledgeSearchError) as error:
                        await provider.search("什么是快充")
                    self.assertEqual(error.exception.code, code)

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
        self.respond({"intents": [self.intent("从公司出发", "navigation.nonexistent")]})
        with self.assertRaises(ModelAPIError):
            await commands.submit("从公司出发")
        self.respond({"intents": [self.intent("去之前那个地方", "navigation.start", mode="uncertain")]})
        result = await commands.submit("去之前那个地方")
        self.assertIsNone(result.task_id)
        self.assertEqual(result.intent_batch.intents[0].resolution_status, "low_confidence")
        self.assertIsNone(store.get_trip())

    async def test_structured_intents_distinguish_missing_slots_unsupported_and_unresolved(self):
        store, commands, _ = self.workflow()
        cases = (
            (self.intent("我想导航", "navigation.start"), "needs_clarification", ("stops",)),
            (self.intent("打开座椅加热", None, domain="vehicle", operation="打开座椅加热"), "unsupported", ()),
            (self.intent("xqz", None, act=None, mode="uncertain"), "unresolved", ()),
        )
        for candidate, status, missing in cases:
            self.respond({"intents": [candidate]})
            response = await commands.submit(candidate["source"])
            item, = response.intent_batch.intents
            self.assertEqual((item.resolution_status, item.missing_slots), (status, missing))
            self.assertIsNone(response.task_id)
        self.assertIsNone(store.get_trip())

    async def test_structured_multi_domain_request_dispatches_independent_actions(self):
        store, commands, _ = self.workflow()
        self.respond({"intents": [
            self.intent("导航去超市", "navigation.start", {"stops": ["超市"]}),
            self.intent("空调调到22度", "vehicle.climate.set_temperature", {"temperature_c": 22}),
        ]})
        response = await commands.submit("导航去超市，同时空调调到22度")
        self.assertEqual([item.action for item in response.intent_batch.intents],
                         ["navigation.start", "vehicle.climate.set_temperature"])
        self.assertEqual([item["status"] for item in response.worker_results], ["queued", "completed"])
        self.assertIsNotNone(response.task_id)
        self.assertEqual(store.get_trip().stops, ("超市",))
        self.assertEqual(store.get_vehicle_state()["climate"]["temperature_c"], 22)
        self.assertEqual(self.calls.qsize(), 1)

    async def test_model_vehicle_slots_and_execution_semantics_guard_writes(self):
        store, commands, _ = self.workflow()
        cases = (
            ("请把空调设为三十一度", 31, 0.98, "invalid_slot_value"),
            ("请把空调设为二十二度", 22, 0.85, "action_ambiguous"),
            ("先别把空调设为二十二度", 22, 0.98, "execution_not_requested"),
            ("如果热了就把空调设为二十二度", 22, 0.98, "condition_unconfirmed"),
            ("把空调设为二十四度吧", 22, 0.98, "slot_not_grounded"),
            ("把空调温度调低两度", 22, 0.98, "slot_not_grounded"),
        )
        for text, value, score, reason in cases:
            self.respond({"intents": [self.intent(text, "vehicle.climate.set_temperature",
                                                  {"temperature_c": value}, confidence=score)]})
            result = await commands.submit(text)
            self.assertEqual(result.intent_batch.intents[0].reason_code, reason)
        self.assertEqual(store.recent_vehicle_actions(), [])

        text = "请把空调设为二十二度"
        self.respond({"intents": [self.intent(text, "vehicle.climate.set_temperature", {"temperature_c": 22})]})
        result = await commands.submit(text)
        self.assertEqual(result.vehicle_result["state"]["climate"]["temperature_c"], 22)

    async def test_structured_protocol_errors_do_not_fall_back_to_a_mutating_command(self):
        store, commands, _ = self.workflow()
        for payload, code in (
            ('{"intents":[', "invalid_json"),
            ('{"intents":[],"intents":[]}', "invalid_schema"),
            ({"intents": [self.intent("导航去超市", "navigation.start", {"stops": ["超市"]})]}, "invalid_schema"),
        ):
            self.respond(payload)
            with self.assertRaises(ModelAPIError) as error:
                await commands.submit("导航去商场")
            self.assertEqual(error.exception.code, code)
        self.assertIsNone(store.get_trip())
        self.assertEqual(self.calls.qsize(), 3)

    async def test_semantics_api_uses_pending_music_without_replaying_history(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        manager = build_memory(store, self.model())
        session, token = store.open_session()
        other, _ = store.open_session()
        cases = (
            ("想听歌了", {}, "new_request", "implicit", None),
            ("播放孙燕姿的歌", {"artist": "孙燕姿"}, "answer", "requested", "pending_song"),
            ("遇见", {"song": "遇见"}, "answer", "requested", "pending_song"),
        )
        for text, slots, act, mode, ref in cases:
            self.respond({"intents": [self.intent(text, "media.play", slots, act=act, mode=mode, context_ref=ref)]})
            response = await manager.submit(session, text)
            _, _, request = self.calls.get_nowait()
            self.assertTrue(self.calls.empty())
            self.assertIn("Lead semantic understanding", request["messages"][0]["content"])
            payload = json.loads(request["messages"][1]["content"])
            if ref:
                self.assertNotIn("recent_messages", payload["context"])
                self.assertIn(ref, payload["context"]["targets"])
                self.assertNotIn(token, request["messages"][1]["content"])
                self.assertNotIn(session.session_id, request["messages"][1]["content"])
        self.assertEqual(response["intent_result"]["intents"][0]["context_ref"], "pending_song")
        self.assertIn("孙燕姿", response["message"])
        self.assertIn("几个版本", response["message"])
        self.assertNotIn("song_title", store.frames(session))
        self.assertIn("song_version", store.frames(session))
        self.respond({"intents": [self.intent("遇见", "media.play", {"song": "遇见"}, act="answer",
                                              context_ref="pending_song")]})
        rejected = await manager.submit(other, "遇见")
        self.assertEqual(rejected["intent_result"]["outcome"], "invalid_model_output")
        self.assertEqual(store.tasks(other, domain="music"), [])
        self.assertNotIn("context", json.loads(self.calls.get_nowait()[2]["messages"][1]["content"]))

    async def test_intent_payload_projects_pending_versions_and_ignores_them_for_weather(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        manager = build_memory(store, self.model())
        session, token = store.open_session()
        climate = "空调调到24度"
        song = "播放孙燕姿的《遇见》"
        self.respond({"intents": [
            self.intent(climate, "vehicle.climate.set_temperature", {"temperature_c": 24}),
            self.intent(song, "media.play", {"song": "遇见", "artist": "孙燕姿"}),
        ]})
        combined = await manager.submit(session, f"{climate}，并且{song}")
        self.calls.get_nowait()
        version = store.frames(session)["song_version"]
        self.assertEqual([item["status"] for item in combined["worker_results"]], ["completed", "waiting_user"])
        await manager.submit(session, "/start 公司 家")

        weather = "查一下现在的天气"
        self.respond({"intents": [self.intent(weather, "weather.get_current")]})
        await manager.submit(session, weather)
        weather_request = json.loads(self.calls.get_nowait()[2]["messages"][1]["content"])
        self.assertEqual(weather_request, {"text": weather})

        question = "刚才《遇见》有哪几个版本？"
        self.respond({"intents": [self.intent(question, "media.play", {"song": "遇见"}, mode="question")]})
        await manager.submit(session, question)
        request = self.calls.get_nowait()[2]["messages"][1]["content"]
        self.assertEqual(json.loads(request)["context"], {"task_facts": {"media": {
            "status": "waiting_user", "song": "遇见", "artist": "孙燕姿",
            "versions": [{"number": 1, "label": "The Moment"}, {"number": 2, "label": "现场版"}],
        }}})
        for secret in (token, session.session_id, version["token"], version["task_id"]):
            self.assertNotIn(secret, request)
        self.assertIn("正在播放", (await manager.submit(session, "现场版"))["message"])
        self.assertTrue(self.calls.empty())
        self.assertEqual(len(store.recent_vehicle_actions()), 1)

    async def test_standard_intent_payload_uses_vehicle_receipt_summary(self):
        store, commands, _ = self.workflow()
        first = await commands.submit("空调调到24度", turn=ConversationTurn(store, "cab-a", "空调调到24度"))
        receipt, = first.vehicle_result["receipts"]
        text = "稍微调低两度"
        self.respond({"intents": [self.intent(text, "vehicle.climate.adjust_temperature",
                                              {"direction": "cooler", "delta_c": 2}, act="follow_up",
                                              context_ref="recent_climate")]})
        result = await commands.submit(text, turn=ConversationTurn(store, "cab-a", text))
        self.assertEqual(result.vehicle_result["state"]["climate"]["temperature_c"], 22)
        request = self.calls.get_nowait()[2]["messages"][1]["content"]
        self.assertEqual(json.loads(request)["context"], {"targets": {"recent_climate": {
            "action": "vehicle.climate.set_temperature", "slots": {}, "status": "confirmed",
            "facts": {"last_confirmed_temperature_c": 24},
        }}})
        self.assertNotIn(receipt["operation_id"], request)

    async def test_model_cannot_bind_a_context_reference_omitted_from_request(self):
        store, commands, _ = self.workflow()
        climate = "空调调到24度"
        await commands.submit(climate, turn=ConversationTurn(store, "cab-a", climate))
        fresh = "把车里温度设置成25度"
        self.respond({"intents": [self.intent(fresh, "vehicle.climate.set_temperature", {"temperature_c": 25},
                                              act="follow_up", context_ref="recent_climate")]})
        with self.assertRaises(ModelAPIError) as error:
            await commands.submit(fresh, turn=ConversationTurn(store, "cab-a", fresh))
        self.assertEqual(error.exception.code, "invalid_schema")
        self.assertEqual(store.get_vehicle_state()["climate"]["temperature_c"], 24)
        self.assertEqual(json.loads(self.calls.get_nowait()[2]["messages"][1]["content"]), {"text": fresh})

    async def test_semantics_api_does_not_write_for_implicit_question_or_negated_intents(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        manager = build_memory(store, self.model())
        session, _ = store.open_session()
        tests = (
            (self.intent("这车像蒸笼一样", "vehicle.climate.adjust_comfort", {"direction": "cooler"},
                         act="statement", mode="implicit"), "need_clarification"),
            (self.intent("如果打开空调会不会很费电？", "vehicle.climate.energy_question", mode="question"),
             "informational"),
            (self.intent("我不想听歌", "media.play", {"song": "歌"}), "no_action"),
        )
        with patch.object(manager, "_play", side_effect=AssertionError("不应进入播放")):
            for candidate, expected in tests:
                self.respond({"intents": [candidate]})
                response = await manager.submit(session, candidate["source"])
                self.assertEqual(response["intent_result"]["intents"][0]["actionability"], expected)
        self.assertEqual(store.recent_vehicle_actions(), [])
        text = "开空调是不是很耗电"
        self.respond({"intents": [self.intent(text, "vehicle.climate.energy_question", mode="question")]})
        self.assertIn("能耗", (await manager.submit(session, text))["message"])
        self.assertEqual(self.calls.qsize(), len(tests) + 1)
        self.responses.put((408, {}, {}))
        failed = await manager.submit(session, "空调再稍微低一些")
        self.assertEqual(failed["intent_result"]["outcome"], "model_unavailable")
        self.assertEqual(failed["intent_result"]["error_code"], "timeout")
        self.assertEqual(store.recent_vehicle_actions(), [])

    async def test_semantics_api_uses_confirmed_climate_and_active_navigation(self):
        store = MemoryStore(":memory:")
        self.addCleanup(store.close)
        manager = build_memory(store, self.model())
        session, _ = store.open_session()
        await manager.submit(session, "空调调到24度")
        text = "不是24度，是26度"
        self.respond({"intents": [self.intent(text, "vehicle.climate.set_temperature", {"temperature_c": 26},
                                              act="correction", context_ref="recent_climate")]})
        result = await manager.submit(session, text)
        self.assertEqual(result["vehicle_result"]["state"]["climate"]["temperature_c"], 26)
        text = "稍微调高两度"
        self.respond({"intents": [self.intent(text, "vehicle.climate.adjust_temperature",
                                              {"direction": "warmer", "delta_c": 2},
                                              act="follow_up", context_ref="recent_climate")]})
        result = await manager.submit(session, text)
        self.assertEqual(result["vehicle_result"]["state"]["climate"]["temperature_c"], 28)
        started = await manager.submit(session, "/start 公司 超市 家")
        self.respond({"tools": ["map"]})
        self.respond({"allowed": True})
        self.respond({"allowed": True})
        await manager.drive(session, started["memory_task_id"], started["task_id"])
        await manager.submit(session, "/arrive 超市")
        self.respond({"intents": [self.intent("继续", "navigation.continue", act="confirmation",
                                              context_ref="active_navigation")]})
        resumed = await manager.submit(session, "继续")
        self.assertEqual(started["memory_task_id"], resumed["memory_task_id"])
        self.assertNotEqual(started["task_id"], resumed["task_id"])
        api_requests = [self.calls.get_nowait()[2] for _ in range(6)]
        self.assertTrue(self.calls.empty())
        planning, security, critic = (request["messages"][0]["content"] for request in api_requests[2:5])
        self.assertIn("Lead plan", planning)
        self.assertEqual({prompt.split(".")[0] for prompt in (security, critic)}, {"Security review", "Critic review"})
        request = api_requests[-1]
        context = json.loads(request["messages"][1]["content"])["context"]
        targets = context["targets"]
        self.assertEqual(targets["active_navigation"], {"action": "navigation.continue", "slots": {},
                                                         "status": "waiting_user"})
        self.assertEqual(context["task_facts"]["navigation"]["remaining"], ["家"])
        self.assertNotIn("recent_climate", targets)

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
