import asyncio
from contextlib import asynccontextmanager, closing
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from carbin_agent.adapters.amap import PlaceConfirmationRequired
from carbin_agent.adapters.sqlite_store import SqliteStore, TERMINAL_RUN_STATUSES
from carbin_agent.agents.roles import FakeModel
from carbin_agent.cabin.domain import Trip
from carbin_agent.cabin.media import MediaCommands
from carbin_agent.mcp.trace import record_calls
from carbin_agent.skills.critic import NAVIGATION, baseline
from carbin_agent.skills.evolution import SkillStore
from carbin_agent.web.server import _CabinApplication, _CabinServer


class WebTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = Path(directory) / "test.sqlite3"
        self.store = SqliteStore(self.database)
        self.addCleanup(self.store.close)
        application = _CabinApplication(
            self.store, FakeModel(), backend="fake", model_timeout=5, run_timeout=30
        )
        self.server = self.enterContext(
            _CabinServer(0, application, asyncio.get_running_loop(), request_timeout=5)
        )
        self.addAsyncCleanup(application.close)
        self.server_task = asyncio.create_task(
            asyncio.to_thread(self.server.serve_forever, poll_interval=0.02)
        )
        self.addAsyncCleanup(self.stop_server)

    async def stop_server(self):
        await asyncio.to_thread(self.server.shutdown)
        await self.server_task

    async def request(self, path, payload=None, *, headers=None):
        method = "GET" if payload is None else "POST"
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        request_headers = {} if body is None else {"Content-Type": "application/json"}
        request_headers.update(headers or {})

        def send():
            connection = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
            try:
                connection.request(method, path, body=body, headers=request_headers)
                response = connection.getresponse()
                return response.status, response.getheader("Content-Type"), response.read()
            finally:
                connection.close()

        return await asyncio.to_thread(send)

    async def api(self, path, payload=None, *, status=200, headers=None):
        actual_status, content_type, body = await self.request(path, payload, headers=headers)
        self.assertEqual(actual_status, status, body)
        self.assertIn("application/json", content_type)
        return json.loads(body)

    async def completed_state(self, task_id):
        async with asyncio.timeout(5):
            while True:
                state = await self.api("/api/state")
                run = state["run"]
                if run and run["task_id"] == task_id and run["status"] in TERMINAL_RUN_STATUSES:
                    self.assertEqual(run["status"], "completed", run["error"])
                    return state
                await asyncio.sleep(0.02)

    async def test_static_assets_are_served_without_exposing_local_files(self):
        for path, expected_type in (
            ("/", "text/html"),
            ("/styles.css", "text/css"),
            ("/app.js", "javascript"),
            ("/map.js", "javascript"),
        ):
            with self.subTest(path=path):
                status, content_type, body = await self.request(path)
                self.assertEqual(status, 200)
                self.assertIn(expected_type, content_type)
                self.assertTrue(body)
                if path == "/":
                    self.assertIn(b'href="/favicon.png?v=1"', body)
        status, content_type, body = await self.request("/favicon.png?v=1")
        self.assertEqual(status, 200)
        self.assertEqual(content_type, "image/png")
        self.assertTrue(body.startswith(b"\x89PNG\r\n\x1a\n"))
        for path in ("/carbin.local.toml", "/carbin_agent/config.py", "/%2e%2e/carbin.local.toml"):
            with self.subTest(path=path):
                status, content_type, body = await self.request(path)
                self.assertEqual(status, 404)
                self.assertIn("application/json", content_type)
                self.assertEqual(set(json.loads(body)), {"error"})
        await self.api("/api/demo/reset", {}, status=404)

    async def test_demo_reset_waits_for_navigation_and_rejects_old_requests(self):
        app = self.server.application
        app.demo_generation = "first-scene"
        first = {"demo_generation": app.demo_generation}
        control = await self.api("/api/commands", {**first, "text": "空调调到 22 度，副驾车窗开一半"})
        self.assertEqual(control["summary"]["outcome"], "success")
        route = await self.api("/api/commands", {**first, "text": "/start 公司 超市 家"})
        await self.completed_state(route["task_id"])

        planning = asyncio.Event()
        stopping = asyncio.Event()
        stopped = asyncio.Event()
        release = asyncio.Event()

        async def slow_plan(_):
            planning.set()
            try:
                await asyncio.Future()
            finally:
                stopping.set()
                await release.wait()
                stopped.set()

        with patch.object(app.workflow.lead, "plan", slow_plan):
            changed = await self.api("/api/commands", {**first, "text": "/replace 超市 商场"})
            await asyncio.wait_for(planning.wait(), 3)
            reset = asyncio.create_task(self.api("/api/demo/reset", first))
            try:
                await asyncio.wait_for(stopping.wait(), 3)
                self.assertFalse(reset.done())
                self.assertIsNotNone(self.store.get_run(changed["task_id"]))
                blocked = await self.api("/api/commands", {**first, "text": "/climate 24"}, status=409)
                self.assertIn("正在重置", blocked["error"])
            finally:
                release.set()
                restored = await reset

        self.assertTrue(stopped.is_set())
        self.assertNotEqual(restored["demo_generation"], first["demo_generation"])
        self.assertIsNone(restored["trip"])
        self.assertIsNone(restored["run"])
        self.assertEqual(restored["task_nodes"], [])
        self.assertEqual(restored["vehicle_actions"], [])
        self.assertEqual(restored["tool_calls"], [])
        self.assertEqual(restored["vehicle"]["climate"]["temperature_c"], 26)
        self.assertEqual(restored["vehicle"]["windows"]["front_right"], 0)
        self.assertIsNone(self.store.navigation_receipt(f"{route['task_id']}:navigation"))
        self.assertIsNone(self.store.get_run(changed["task_id"]))
        await self.api("/api/demo/reset", first, status=409)
        await self.api("/api/commands", {**first, "text": "/start 公司 商场 家"}, status=409)
        fresh = await self.api("/api/commands", {
            "demo_generation": restored["demo_generation"], "text": "/start 公司 超市 家",
        })
        self.assertEqual((await self.completed_state(fresh["task_id"]))["trip"]["applied_revision"], 1)

    async def test_web_server_cannot_share_a_listening_port(self):
        with self.assertRaises(OSError):
            with ThreadingHTTPServer(("127.0.0.1", self.server.server_port), BaseHTTPRequestHandler):
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as legacy:
            with self.assertRaises(OSError):
                with _CabinServer(legacy.server_port, self.server.application, asyncio.get_running_loop(), 5):
                    pass

        await self.api("/api/state")

    async def test_posted_trip_can_be_followed_to_navigation_confirmation(self):
        initial = await self.api("/api/state")
        self.assertEqual(initial["backend"], "fake")
        self.assertIsNone(initial["trip"])
        self.assertIsNone(initial["run"])
        self.assertIsNone(initial["run_summary"])
        self.assertEqual(initial["task_nodes"], [])
        self.assertEqual(initial["events"], [])

        submission = await self.api("/api/commands", {"text": "从公司出发，先去超市再回家"})
        self.assertTrue(submission["message"])
        self.assertTrue(submission["task_id"])
        state = await self.completed_state(submission["task_id"])
        self.assertEqual(state["trip"]["applied_stops"], ["超市", "家"])
        self.assertEqual(state["trip"]["applied_revision"], state["trip"]["revision"])
        self.assertEqual(state["run_summary"]["outcome"], "success")
        self.assertIn("超市", state["run_summary"]["message"])
        self.assertIn("navigation_confirmed", [event["kind"] for event in state["events"]])
        authorization = next(
            event for event in state["events"]
            if event["kind"] == "step_completed" and event["detail"].get("step_id") == "security:authorize:0:map"
        )
        worker = next(
            event for event in state["events"]
            if event["kind"] == "step_started" and event["detail"].get("step_id") == "worker:0:map"
        )
        self.assertTrue(authorization["detail"]["allowed"])
        self.assertLess(authorization["seq"], worker["seq"])

        nodes = state["task_nodes"]
        self.assertEqual(nodes[0]["output"], {"kind": "start", "origin": "公司", "stops": ["超市", "家"]})
        plan = next(node for node in nodes if (node["output"] or {}).get("tools") == ["map", "traffic"])
        map_node = next(node for node in nodes if (node["output"] or {}).get("source") == "simulated_map")
        self.assertLess(nodes.index(plan), nodes.index(map_node))
        self.assertEqual((map_node["status"], map_node["round"], map_node["attempt"]), ("completed", 1, 1))
        self.assertEqual(map_node["output"]["eta_minutes"], 20)
        self.assertEqual(map_node["tool"], {"source": "local", "name": "map"})
        self.assertGreaterEqual(map_node["duration_ms"], 0)
        self.assertEqual(nodes[-1]["output"], state["run_summary"])

        weather = await self.api("/api/commands", {"text": "等会儿下雨吗？"})
        self.assertIn("天气", weather["message"])
        self.assertIsNone(weather["task_id"])
        after = await self.api(f"/api/state?conversation_id={weather['conversation_id']}")
        self.assertEqual(after["trip"], state["trip"])
        call, = after["tool_calls"]
        self.assertEqual((call["source"], call["service"], call["tool"]), ("local", None, "weather"))
        self.assertTrue(any(node["role"] == "Worker" for node in after["conversation_nodes"]))
        self.assertEqual(call["result"]["temperature_c"], 22)

    async def test_tool_returns_from_another_database_connection_keep_their_mcp_source(self):
        with closing(SqliteStore(self.database)) as mcp_store:
            record_call = record_calls(mcp_store, "carbin-vehicle")

            @record_call
            def vehicle_get_state():
                return mcp_store.get_vehicle_state()

            @record_call
            async def vehicle_set_climate():
                raise ValueError("需要空调参数")

            returned = vehicle_get_state()
            with self.assertRaisesRegex(ValueError, "需要空调参数"):
                await vehicle_set_climate()

        state = await self.api("/api/state")
        self.assertEqual(state["task_nodes"], [])
        failed, read = state["tool_calls"]
        self.assertEqual((read["source"], read["service"], read["tool"]), ("mcp", "carbin-vehicle", "vehicle_get_state"))
        self.assertEqual(read["result"], returned)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["error"], "需要空调参数")
        self.assertIsNone(failed["result"])

    async def test_music_request_passes_song_and_artist_and_can_select_a_returned_version(self):
        calls = []

        @asynccontextmanager
        async def connect():
            async def call(tool, arguments):
                calls.append((tool, arguments))
                if tool == "media_get_state":
                    return {"status": "playing", "title": "七里香", "artist": "周杰伦"}
                if "reference" in arguments:
                    return {"status": "submitted", "id": arguments["reference"]}
                return {"status": "found", "candidates": [
                    {"id": "10", "title": "七里香", "artists": ["周杰伦"], "album": "专辑 A"},
                    {"id": "11", "title": "七里香", "artists": ["周杰伦"], "album": "专辑 B"},
                ]}
            yield call

        self.server.application.commands.media = MediaCommands(connect, self.store)
        reply = await self.api("/api/commands", {"text": "我想听周杰伦的《七里香》"})
        self.assertEqual(calls, [("media_search_song", {"title": "七里香", "artist": "周杰伦"})])
        self.assertIn("2. 专辑 B", reply["message"])
        self.assertIsNone(reply["task_id"])
        conversation_id = reply["conversation_id"]
        chat = await self.api("/api/commands", {"text": "你好", "conversation_id": conversation_id})
        self.assertEqual(chat["media_choice"], reply["media_choice"])
        self.assertEqual(len(calls), 1)
        self.server.application.commands.media = MediaCommands(connect, self.store)
        selected = await self.api("/api/commands", {"text": "第二个", "conversation_id": conversation_id})
        self.assertEqual(calls[1:], [("media_play_song", {"reference": "11"}), ("media_get_state", {})])
        self.assertIn("网易云正在播放周杰伦的《七里香》", selected["message"])
        self.assertNotIn("media_choice", selected)
        again = await self.api("/api/commands", {"text": "第二个", "media_choice": reply["media_choice"]})
        self.assertIn("已失效", again["message"])
        self.assertEqual(len(calls), 3)

    async def test_chat_keeps_context_by_conversation_and_resumes_a_climate_question(self):
        first = await self.api("/api/commands", {"text": "今天加班很晚"})
        conversation = {"conversation_id": first["conversation_id"]}
        other = await self.api("/api/commands", {"text": "有点累"})
        self.assertNotIn("刚才你说", other["message"])
        self.assertNotEqual(other["conversation_id"], first["conversation_id"])

        followed = await self.api("/api/commands", {**conversation, "text": "有点累"})
        self.assertIn("加班到很晚", followed["message"])
        state = await self.api(f"/api/state?conversation_id={first['conversation_id']}")
        nodes = [node for node in state["conversation_nodes"] if node["turn_id"] == followed["turn_id"]]
        self.assertEqual([(node["label"], node["status"]) for node in nodes],
                         [("识别意图", "completed"), ("生成闲聊回复", "completed")])
        self.assertEqual(nodes[0]["output"], {"intent": "chat"})
        self.assertEqual(nodes[0]["intent_result"], followed["intent_result"])
        self.assertEqual(followed["intent_result"]["intents"][0]["action"], "social.reply")
        self.assertNotIn(other["turn_id"], {node["turn_id"] for node in state["conversation_nodes"]})
        self.assertEqual(state["vehicle_actions"], [])

        clarify = await self.api("/api/commands", {**conversation, "text": "把空调调一下"})
        self.assertIn("多少度", clarify["message"])
        self.assertEqual(clarify["intent_result"]["intents"][0]["missing_slots"], ["temperature_c"])
        await self.api("/api/commands", {**conversation, "text": "你好"})
        control = await self.api("/api/commands", {**conversation, "text": "22 度"})
        self.assertEqual(control["vehicle_result"]["state"]["climate"]["temperature_c"], 22)
        self.assertEqual(control["intent_result"]["intents"][0]["dialogue_act"], "answer")

    async def test_offline_compound_navigation_does_not_use_the_whole_request_as_a_stop(self):
        reply = await self.api("/api/commands", {"text": "导航去超市，同时把空调调到22度，再播放孙燕姿的遇见。"})
        self.assertIsNone(reply["task_id"])
        self.assertEqual(reply["intent_result"]["intents"][0]["reason_code"], "multiple_requests")
        self.assertIsNone(self.store.get_trip())
        self.assertEqual(self.store.recent_vehicle_actions(), [])

    async def test_ordinary_web_temperature_dialogue_is_scoped_and_supports_relative_answers(self):
        first = await self.api("/api/commands", {"text": "好热"})
        conversation = {"conversation_id": first["conversation_id"]}
        self.assertEqual(first["intent_result"]["intents"][0]["speech_act"], "implicit_request")
        self.assertEqual(self.store.recent_vehicle_actions(), [])
        unrelated = await self.api("/api/commands", {"text": "调到24度"})
        self.assertNotIn("vehicle_result", unrelated)

        absolute = await self.api("/api/commands", {**conversation, "text": "调到24度"})
        self.assertEqual(absolute["vehicle_result"]["state"]["climate"]["temperature_c"], 24)
        question = await self.api("/api/commands", {**conversation, "text": "再低一点"})
        self.assertEqual(question["intent_result"]["intents"][0]["actionability"], "need_clarification")
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)
        answer = await self.api("/api/commands", {**conversation, "text": "两度"})
        self.assertEqual(answer["vehicle_result"]["state"]["climate"]["temperature_c"], 22)
        self.assertEqual(answer["intent_result"]["intents"][0]["context_task_id"], question["turn_id"])

    async def test_chat_failure_is_visible_while_running_and_after_timeout(self):
        app = self.server.application
        started, release = asyncio.Event(), asyncio.Event()
        conversation = (await self.api("/api/state"))["conversation_id"]

        async def fail_reply(text, history):
            started.set()
            await release.wait()
            raise TimeoutError

        with patch.object(app.commands.lead, "reply_chat", fail_reply):
            request = asyncio.create_task(self.api("/api/commands", {"conversation_id": conversation, "text": "你好"}))
            try:
                await asyncio.wait_for(started.wait(), 3)
                state = await self.api(f"/api/state?conversation_id={conversation}")
                self.assertEqual(state["conversation_nodes"][-1]["status"], "running")
            finally:
                release.set()
                reply = await request

        self.assertTrue(reply["dialogue_failed"])
        state = await self.api(f"/api/state?conversation_id={conversation}")
        self.assertEqual(state["conversation_nodes"][-1]["status"], "failed")
        self.assertEqual(state["conversation_nodes"][-1]["error"], "模型请求超时")
        self.assertEqual(self.store.conversation_history(conversation), [])

    async def test_critic_skill_is_visible_during_the_review_and_in_its_result(self):
        app = self.server.application
        with closing(SkillStore(self.database.with_name("skills.sqlite3"))) as skills:
            version = skills.seed(NAVIGATION, baseline(NAVIGATION))
            app.workflow.skills = skills
            started, release = asyncio.Event(), asyncio.Event()
            review = app.workflow.critic.review

            async def hold_review(view, skill):
                started.set()
                await release.wait()
                return await review(view, skill)

            with patch.object(app.workflow.critic, "review", hold_review):
                submission = await self.api("/api/commands", {"text": "/start 公司 家"})
                try:
                    await asyncio.wait_for(started.wait(), 3)
                    state = await self.api("/api/state")
                    node = next(node for node in state["task_nodes"] if node["step_id"] == "critic:0")
                    self.assertEqual(node["status"], "running")
                    self.assertEqual(node["skill"]["name"], "navigation-critic")
                    self.assertEqual(node["skill"]["version_id"], version["version_id"])
                    self.assertEqual(node["skill"]["content_sha256"], version["artifact"]["content_sha256"])
                    self.assertNotIn("artifact", node["skill"])
                finally:
                    release.set()
                finished = await self.completed_state(submission["task_id"])
        completed = next(item for item in finished["task_nodes"] if item["id"] == node["id"])
        self.assertEqual(completed["status"], "completed")
        self.assertEqual(completed["skill"], node["skill"])

    async def test_unfinished_run_can_resume_from_persisted_state(self):
        trip = Trip.start("pending-trip", "公司", ("家",))
        run = self.store.save_trip(None, trip, run_kind="route")
        state = await self.api("/api/state")
        self.assertEqual(state["run"]["task_id"], run.task_id)
        self.assertIsNone(state["run_summary"])
        self.assertTrue(state["can_resume"])
        self.assertFalse(any((node["output"] or {}).get("kind") == "start" for node in state["task_nodes"]))

        await self.api("/api/resume", {}, status=403, headers={"Origin": "https://example.invalid"})
        self.assertTrue((await self.api("/api/state"))["can_resume"])
        response = await self.api("/api/resume", {"task_id": run.task_id})
        self.assertEqual(response["task_id"], run.task_id)
        self.assertFalse((await self.completed_state(run.task_id))["can_resume"])

    async def test_vehicle_chat_and_manual_commands_share_state_and_receipts(self):
        initial = await self.api("/api/state")
        self.assertEqual(initial["vehicle"]["climate"]["temperature_c"], 26)
        self.assertEqual(initial["vehicle_actions"], [])

        result = await self.api("/api/commands", {"text": "空调调到 22 度，副驾车窗开一半"})
        self.assertIsNone(result["task_id"])
        self.assertEqual(result["summary"]["outcome"], "success")
        self.assertEqual(result["summary"]["message"], result["message"])
        state = await self.api("/api/state")
        self.assertEqual(result["vehicle_result"]["state"], state["vehicle"])
        self.assertEqual(state["vehicle"]["climate"]["temperature_c"], 22)
        self.assertEqual(state["vehicle"]["windows"]["front_right"], 50)
        self.assertEqual(len(state["vehicle_actions"]), 2)

        await self.api("/api/commands", {"text": "/climate 24"})
        query = await self.api("/api/commands", {"text": "空调现在设几度"})
        self.assertIn("24", query["message"])
        await self.api("/api/commands", {"text": "/climate 31"}, status=400)
        self.assertEqual((await self.api("/api/state"))["vehicle"]["climate"]["temperature_c"], 24)

    async def test_compound_vehicle_command_reports_partial_receipts(self):
        apply_action = self.store.apply_vehicle_action

        def apply_with_window_timeout(operation_id, tool, arguments, updates, **kwargs):
            if tool == "vehicle_set_window":
                raise TimeoutError("副驾车窗回执超时")
            return apply_action(operation_id, tool, arguments, updates, **kwargs)

        with patch.object(self.store, "apply_vehicle_action", side_effect=apply_with_window_timeout):
            result = await self.api("/api/commands", {"text": "空调调到 22 度，副驾车窗开一半"})

        summary = result["summary"]
        self.assertEqual(summary["outcome"], "partial")
        self.assertEqual(summary["message"], result["message"])
        self.assertTrue(summary["pending"])
        self.assertEqual(len(result["vehicle_result"]["receipts"]), 1)
        state = await self.api("/api/state")
        self.assertEqual(state["vehicle"]["climate"]["temperature_c"], 22)
        self.assertEqual(state["vehicle"]["windows"]["front_right"], 0)

    async def test_vehicle_timeout_before_first_receipt_reports_pending(self):
        with patch.object(self.store, "apply_vehicle_action", side_effect=TimeoutError):
            result = await self.api("/api/commands", {"text": "/climate 22"})

        self.assertNotIn("vehicle_result", result)
        self.assertEqual(result["summary"]["outcome"], "pending")
        self.assertEqual(result["summary"]["reason_code"], "vehicle_receipt_unconfirmed")
        self.assertEqual(result["summary"]["completed"], [])

    async def test_amap_route_is_displayed_only_for_the_confirmed_revision(self):
        replan_started = asyncio.Event()
        finish_replan = asyncio.Event()

        class MapFixture:
            timeout = 1.0

            async def plan_route(self, origin, stops):
                if stops == ["重复地点"]:
                    raise PlaceConfirmationRequired("找到多个地点，请补充地址")
                if stops == ["新终点"]:
                    replan_started.set()
                    await finish_replan.wait()
                return {
                    "source": "amap",
                    "distance_m": 8200,
                    "duration_s": 960,
                    "polyline": [[120.20, 30.25], [120.22, 30.28]],
                    "locations": [
                        {"name": origin, "address": "起点地址", "location": [120.20, 30.25]},
                        {"name": stops[-1], "address": "终点地址", "location": [120.22, 30.28]},
                    ],
                }

        application = _CabinApplication(
            self.store, FakeModel(), backend="fake", model_timeout=5, run_timeout=30,
            map_provider=MapFixture(), default_origin="演示起点",
        )
        self.server.application = application
        self.addAsyncCleanup(application.close)

        initial = await self.api("/api/state")
        self.assertEqual(initial["navigation_provider"], "amap")
        self.assertIsNone(initial["navigation_route"])

        await self.api("/api/commands", {"text": "导航到重复地点"})
        async with asyncio.timeout(5):
            while True:
                status = await self.api("/api/state")
                if status["run"]["status"] in TERMINAL_RUN_STATUSES:
                    break
                await asyncio.sleep(0.02)
        self.assertEqual(status["run"]["status"], "failed")
        self.assertIn("补充地址", status["run"]["error"])
        self.assertEqual(status["run_summary"]["outcome"], "pending")
        self.assertEqual(status["run_summary"]["reason_code"], "place_confirmation_required")
        self.assertIn("补充地址", status["run_summary"]["message"])
        self.assertFalse(status["can_resume"])
        self.assertIsNone(status["navigation_route"])

        submission = await self.api("/api/commands", {"text": "导航到终点"})
        original = await self.completed_state(submission["task_id"])
        self.assertEqual(original["trip"]["origin"], "演示起点")
        self.assertEqual(original["navigation_route"]["revision"], 2)
        self.assertEqual(original["navigation_route"]["distance_m"], 8200)
        node_output = next(node["output"] for node in original["task_nodes"] if (node["output"] or {}).get("source") == "amap")
        self.assertEqual(node_output["distance_m"], 8200)
        self.assertNotIn("polyline", node_output)
        self.assertNotIn("locations", node_output)

        submission = await self.api("/api/commands", {"text": "把终点换成新终点"})
        await asyncio.wait_for(replan_started.wait(), timeout=5)
        pending = await self.api("/api/state")
        self.assertEqual(pending["trip"]["revision"], 3)
        self.assertEqual(pending["navigation_route"], original["navigation_route"])
        self.assertIsNone(pending["run_summary"])
        in_progress, = [node for node in pending["task_nodes"] if node["status"] == "running"]
        self.assertIsNone(in_progress["output"])
        self.assertEqual(pending["task_nodes"][0]["output"]["new_stop"], "新终点")
        finish_replan.set()
        updated = await self.completed_state(submission["task_id"])
        self.assertEqual(updated["navigation_route"]["revision"], 3)
        self.assertEqual(updated["navigation_route"]["locations"][-1]["name"], "新终点")

        submission = await self.api("/api/commands", {"text": "取消导航"})
        cancelled = await self.completed_state(submission["task_id"])
        self.assertIsNone(cancelled["navigation_route"])
        self.assertEqual(cancelled["run_summary"]["outcome"], "success")
        self.assertIn("模拟导航已取消", cancelled["run_summary"]["message"])
