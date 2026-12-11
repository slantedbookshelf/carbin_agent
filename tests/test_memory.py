import asyncio
from contextlib import asynccontextmanager, closing, redirect_stdout, suppress
import http.client
from io import StringIO
import json
from pathlib import Path
import tempfile
from time import time
import unittest
from unittest.mock import patch

from carbin_agent.adapters.memory_store import MemoryStore, VEHICLE_FOCUS_TTL_SECONDS
from carbin_agent.adapters.sqlite_store import SqliteStore, StoreConflict
from carbin_agent.agents.roles import FakeModel
from carbin_agent.bootstrap import build_memory
from carbin_agent.cabin.media import MediaCommands
from carbin_agent.cabin.vehicle import VehicleControls
from carbin_agent.web.server import _CabinApplication, _CabinServer, run_web


class WorkingMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(tempfile.TemporaryDirectory())
        self.path = Path(directory) / "memory.sqlite3"
        self.now = 1000.0
        self.store = self.enterContext(closing(MemoryStore(self.path, clock=lambda: self.now)))
        self.manager = build_memory(self.store)
        self.driver, self.token = self.store.open_session("driver-a")

    async def send(self, text, **kwargs):
        return await self.manager.submit(self.driver, text, **kwargs)

    async def test_compound_media_choice_resumes_only_media(self):
        response = await self.send("空调调到24度，并且播放孙燕姿的《遇见》", request_id="compound")
        self.assertEqual([item["status"] for item in response["worker_results"]], ["completed", "waiting_user"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 24)
        self.assertIn("song_version", self.store.frames(self.driver))
        self.assertTrue((await self.send("空调调到24度，并且播放孙燕姿的《遇见》", request_id="compound"))["replayed"])
        self.assertIn("正在播放", (await self.send("第二个"))["message"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)

    async def test_compound_missing_song_resumes_without_repeating_vehicle_write(self):
        response = await self.send("播放孙燕姿的歌，同时空调调到24度")
        self.assertEqual([item["status"] for item in response["worker_results"]], ["waiting_user", "completed"])
        self.assertIn("几个版本", (await self.send("遇见"))["message"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)

    async def test_navigation_continues_after_restart_and_music_does_not_replace_focus(self):
        first = await self.send("先去超市，再回家", request_id="start")
        self.assertEqual(first["task_id"], (await self.send("先去超市，再回家", request_id="start"))["task_id"])
        with self.assertRaises(StoreConflict):
            await self.send("导航到商场", request_id="start")
        await self.manager.drive(self.driver, first["memory_task_id"], first["task_id"])
        self.assertEqual(self.store.get_trip().stops, ("超市",))
        self.assertIn("哪一首", (await self.send("播放孙燕姿的歌"))["message"])
        self.assertIn("几个版本", (await self.send("遇见"))["message"])
        self.assertIn("正在播放", (await self.send("第二个", request_id="choice"))["message"])
        self.assertTrue((await self.send("第二个", request_id="choice"))["replayed"])
        self.assertIn("1200 米", (await self.send("现在距离目的地还有多远？"))["message"])
        await self.send("/progress 450", expected_run_id=first["task_id"])
        distance = await self.send("现在距离目的地还有多远？")
        self.assertIn("450 米", distance["message"])
        entries = self.store.memory_audit(self.driver)["entries"]
        relevant = [entry for entry in entries if entry["turn_id"] == distance["turn_id"]]
        self.assertEqual([(entry["direction"], entry["memory_type"]) for entry in relevant],
                         [("live", None), ("read", "working")])
        self.assertTrue(all(entry["task_id"] == first["memory_task_id"] for entry in relevant))
        self.assertEqual(relevant[1]["fields"]["站点"], "超市")
        self.assertEqual(relevant[0]["fields"]["剩余距离"], "450 米")
        self.assertTrue(any(entry["title"] == "采用待回复事项" and entry["fields"].get("歌手") == "孙燕姿"
                            for entry in entries))
        self.assertTrue(any(entry["title"] == "采用已选歌曲版本" and entry["fields"].get("版本") == "现场版"
                            for entry in entries))
        self.assertTrue(any(entry["direction"] == "reuse" for entry in entries))
        with self.assertRaises(StoreConflict):
            await self.send("/arrive 超市", expected_run_id="stale")
        await self.send("/arrive 超市", expected_run_id=first["task_id"])
        self.assertEqual(self.store.get_trip().stops, ("超市",))
        self.assertEqual(self.store.tasks(self.driver, domain="navigation")[0]["steps"][1]["status"], "PENDING")

        with closing(MemoryStore(self.path, clock=lambda: self.now)) as reopened:
            manager = build_memory(reopened)
            same_driver, _ = reopened.open_session("driver-a")
            other, _ = reopened.open_session("driver-b")
            self.assertEqual(reopened.tasks(other), [])
            self.assertEqual(reopened.memory_audit(other)["entries"], [])
            self.assertIsNone(reopened.trip_for(other))
            with self.assertRaises(ValueError):
                reopened.events(other, first["memory_task_id"])
            with self.assertRaises(StoreConflict):
                await manager.submit(other, "导航到商场")
            with self.assertRaises(StoreConflict):
                await manager.submit(same_driver, "/continue", expected_run_id="stale")
            second = await manager.submit(same_driver, "/continue", expected_run_id=first["task_id"])
            with self.assertRaises(StoreConflict):
                await manager.submit(same_driver, "/continue")
            await manager.drive(same_driver, second["memory_task_id"], second["task_id"])
            self.assertEqual(reopened.get_trip().stops, ("家",))
            await manager.submit(same_driver, "/arrive 家", expected_run_id=second["task_id"])
            task = reopened.tasks(same_driver, domain="navigation")[0]
            self.assertEqual(task["status"], "COMPLETED")
            self.assertEqual([step["status"] for step in task["steps"]], ["COMPLETED", "COMPLETED"])
            self.assertIsNotNone(reopened.navigation_receipt(f"{first['task_id']}:navigation"))
            self.assertIsNotNone(reopened.navigation_receipt(f"{second['task_id']}:navigation"))

    async def test_memory_audit_only_shows_effective_uses_and_masks_route_details(self):
        parked = await self.send("播放孙燕姿的歌")
        unrelated = await self.send("天气怎么样")
        route = await self.send("导航到人民路 99 号")
        await self.manager.drive(self.driver, route["memory_task_id"], route["task_id"], route["turn_id"])
        audit = self.store.memory_audit(self.driver)
        self.assertEqual(audit["database"], {"engine": "SQLite", "name": self.path.name})
        self.assertNotIn("人民路", json.dumps(audit, ensure_ascii=False))
        self.assertNotIn(self.token, json.dumps(audit, ensure_ascii=False))
        self.assertTrue(any(entry["turn_id"] == parked["turn_id"] and entry["direction"] == "write"
                            for entry in audit["entries"]))
        self.assertFalse(any(entry["turn_id"] == unrelated["turn_id"] and entry["direction"] == "read"
                             for entry in audit["entries"]))
        self.assertTrue(any(entry["turn_id"] == route["turn_id"] and entry["title"] == "保存路线确认与到站等待"
                            for entry in audit["entries"]))
        same_driver, _ = self.store.open_session("driver-a")
        self.assertTrue(all(entry["task_id"] == route["memory_task_id"]
                            for entry in self.store.memory_audit(same_driver)["entries"]))

    async def test_frames_are_session_scoped_expire_and_survive_topic_switch(self):
        guest, _ = self.store.open_session()
        await self.send("播放孙燕姿的歌")
        await self.send("空调调一下")
        self.assertEqual(set(self.store.frames(self.driver)), {"song_title", "climate_temperature"})
        self.assertNotIn("版本", (await self.manager.submit(guest, "遇见"))["message"])
        await self.send("查天气")
        await self.send("22度")
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 22)
        self.assertEqual(set(self.store.frames(self.driver)), {"song_title"})
        self.now += 601
        self.assertNotIn("版本", (await self.send("遇见"))["message"])
        self.assertEqual(self.store.frames(self.driver), {})

    async def test_comfort_feedback_temperature_answer_reuses_pending_climate(self):
        guest, _ = self.store.open_session()
        first = await self.manager.submit(guest, "有点热")
        self.assertIn("空调", first["message"])
        self.assertEqual(self.store.recent_vehicle_actions(), [])
        self.assertIn("climate_temperature", self.store.frames(guest))
        self.assertEqual(self.store.conversation_history(guest.session_id)[-1]["user"], "有点热")

        self.assertIn("哪个设备", (await self.send("调到24度"))["message"])
        with self.assertRaisesRegex(ValueError, "16–30"):
            await self.manager.submit(guest, "调到32度")
        self.assertIn("climate_temperature", self.store.frames(guest))

        with patch.object(self.manager.commands.lead, "interpret", side_effect=AssertionError("重新识别了待答")):
            reply = await self.manager.submit(guest, "调到24度", request_id="climate-answer")
        self.assertEqual(reply["vehicle_result"]["state"]["climate"]["temperature_c"], 24)
        self.assertTrue((await self.manager.submit(guest, "调到24度", request_id="climate-answer"))["replayed"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)
        self.assertNotIn("climate_temperature", self.store.frames(guest))
        node, = [node for node in self.store.conversation_nodes(guest.session_id)
                 if node["turn_id"] == reply["turn_id"] and node["label"] == "识别意图"]
        self.assertEqual(node["output"]["intent"], "vehicle_control")
        self.assertEqual(node["output"]["dialogue_act"], "answer")
        adopted, = [entry for entry in self.store.memory_audit(guest)["entries"]
                    if entry["turn_id"] == reply["turn_id"] and entry["title"] == "采用待回复事项"]
        self.assertEqual(adopted["fields"]["来源话轮"], first["turn_id"])

    async def test_comfort_feedback_does_not_bind_an_expired_or_cancelled_answer(self):
        await self.send("太冷了")
        await self.send("/cancel-dialogue")
        self.assertIn("哪个设备", (await self.send("调到24度"))["message"])
        await self.send("有点热")
        self.now += 601
        self.assertIn("哪个设备", (await self.send("调到24度"))["message"])
        self.assertEqual(self.store.recent_vehicle_actions(), [])

    async def test_semantic_pending_slot_updates_and_task_switching(self):
        music = await self.send("想听歌")
        self.assertEqual(music["intent_result"]["intents"][0]["speech_act"], "implicit_request")
        artist = await self.send("播放周杰伦的歌")
        self.assertIn("周杰伦", artist["message"])
        music_frame = self.store.frames(self.driver)["song_title"]
        self.assertEqual(music_frame, {"source_turn_id": music["turn_id"], "artist": "周杰伦"})
        self.assertEqual(self.store.tasks(self.driver, domain="music"), [])

        prompt = await self.send("帮我调空调")
        self.assertIn("多少度", prompt["message"])
        route = await self.send("导航去超市")
        self.assertIsNotNone(route["task_id"])
        reply = await self.send("24度")
        self.assertEqual(reply["vehicle_result"]["state"]["climate"]["temperature_c"], 24)
        self.assertEqual(reply["intent_result"]["intents"][0]["context_task_id"], prompt["turn_id"])
        self.assertEqual(self.store.frames(self.driver), {"song_title": music_frame})

        correction = await self.send("不对，调到26度")
        self.assertEqual(correction["intent_result"]["intents"][0]["speech_act"], "correction")
        self.assertEqual(correction["vehicle_result"]["state"]["climate"]["temperature_c"], 26)
        vagueness = await self.send("再低一点")
        self.assertIn("多少度", vagueness["message"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 2)
        relative = await self.send("两度")
        self.assertEqual(relative["intent_result"]["intents"][0]["speech_act"], "answer")
        self.assertEqual(relative["vehicle_result"]["state"]["climate"]["temperature_c"], 24)
        self.assertEqual(self.store.frames(self.driver), {"song_title": music_frame})

    async def test_negation_retires_only_the_matching_pending_request(self):
        await self.send("有点热")
        await self.send("想听歌")
        rejected = await self.send("我不想听歌")
        self.assertEqual(rejected["intent_result"]["intents"][0]["actionability"], "no_action")
        self.assertEqual(set(self.store.frames(self.driver)), {"climate_temperature"})
        await self.send("遇见")
        self.assertEqual(self.store.tasks(self.driver, domain="music"), [])
        await self.send("我不想开空调")
        self.assertIn("哪个设备", (await self.send("调到24度"))["message"])
        self.assertEqual(self.store.recent_vehicle_actions(), [])

    async def test_adjustment_inherits_confirmed_climate_focus_and_records_its_source(self):
        first = await self.send("空调调到22度")
        reply = await self.send("还是有点冷，调到23度吧", request_id="adjustment")
        self.assertIn("23°C", reply["message"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 23)
        adopted = [entry for entry in self.store.memory_audit(self.driver)["entries"]
                   if entry["turn_id"] == reply["turn_id"] and entry["component"] == "focus" and entry["direction"] == "read"]
        self.assertEqual(len(adopted), 1)
        self.assertEqual(adopted[0]["fields"]["采用字段"], "空调目标温度")
        self.assertEqual(adopted[0]["fields"]["来源话轮"], first["turn_id"])
        self.assertEqual(adopted[0]["fields"]["回执编号"], first["vehicle_result"]["receipts"][0]["operation_id"])
        self.assertTrue((await self.send("还是有点冷，调到23度吧", request_id="adjustment"))["replayed"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 2)

    async def test_focus_expires_and_is_not_shared_between_sessions(self):
        await self.send("空调调到22度")
        for name in ("driver-a", "driver-b", None):
            session, _ = self.store.open_session(name)
            reply = await self.manager.submit(session, "调到23度吧")
            self.assertIn("哪个设备", reply["message"])
        self.now += VEHICLE_FOCUS_TTL_SECONDS
        self.assertIn("哪个设备", (await self.send("调到23度吧"))["message"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)

    async def test_focus_respects_explicit_targets_and_ignores_feedback_or_negation(self):
        await self.send("空调调到22度")
        for phrase in ("还是有点冷", "别调到23度", "还是有点冷，别调到23度吧", "假如调到23度会怎样"):
            await self.send(phrase)
        with self.assertRaisesRegex(ValueError, "16–30"):
            await self.send("还是有点冷，调到32度吧")
        self.assertEqual(len(self.store.recent_vehicle_actions()), 1)
        await self.send("副驾车窗调到30%")
        self.assertEqual(self.store.get_vehicle_state()["windows"]["front_right"], 30)
        self.assertIn("哪个设备", (await self.send("调到23度吧"))["message"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 22)

    async def test_partial_vehicle_command_builds_focus_from_confirmed_actions_only(self):
        apply_action = self.store.apply_vehicle_action

        def timeout_on_climate(operation_id, tool, arguments, updates, **kwargs):
            if tool == "vehicle_set_climate":
                raise TimeoutError("温度设置尚未确认")
            return apply_action(operation_id, tool, arguments, updates, **kwargs)

        with patch.object(self.store, "apply_vehicle_action", side_effect=timeout_on_climate):
            response = await self.send("副驾车窗开一半，空调调到22度")

        self.assertEqual(response["summary"]["outcome"], "partial")
        writes = [entry for entry in self.store.memory_audit(self.driver)["entries"]
                  if entry["component"] == "focus" and entry["direction"] == "write"]
        self.assertEqual([entry["fields"]["字段"] for entry in writes], ["副驾车窗开度"])
        self.assertIn("哪个设备", (await self.send("调到23度吧"))["message"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 26)

    async def test_relative_adjustment_uses_current_vehicle_temperature_and_is_idempotent(self):
        await self.send("空调调到22度")
        VehicleControls(self.store).execute("vehicle_set_climate", {"temperature_c": 24})
        response = await self.send("再调高一度", request_id="relative")
        self.assertIn("25°C", response["message"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 25)
        self.assertTrue((await self.send("再调高一度", request_id="relative"))["replayed"])
        self.assertEqual(len(self.store.recent_vehicle_actions()), 3)
        reads = [entry for entry in self.store.memory_audit(self.driver)["entries"]
                 if entry["turn_id"] == response["turn_id"] and entry["direction"] == "live"]
        self.assertEqual([entry["fields"]["当前目标温度"] for entry in reads], ["24°C"])

    async def test_relative_adjustment_refuses_to_overwrite_a_concurrent_change(self):
        await self.send("空调调到22度")
        apply_action = self.store.apply_vehicle_action

        def apply_after_another_adjustment(operation_id, tool, arguments, updates, *, expected_revision=None):
            apply_action("concurrent", tool, {"temperature_c": 27}, {"climate.temperature_c": 27})
            return apply_action(operation_id, tool, arguments, updates, expected_revision=expected_revision)

        with patch.object(self.store, "apply_vehicle_action", side_effect=apply_after_another_adjustment):
            with self.assertRaisesRegex(StoreConflict, "车辆状态刚刚发生变化"):
                await self.send("再调高一度")

        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 27)
        self.assertEqual(len(self.store.recent_vehicle_actions()), 2)

    async def test_explicit_relative_adjustment_does_not_require_focus(self):
        self.assertIn("哪个设备", (await self.send("再调高一度"))["message"])
        self.assertIn("25°C", (await self.send("空调调低一度"))["message"])
        reads = [entry for entry in self.store.memory_audit(self.driver)["entries"]
                 if entry["component"] == "focus" and entry["direction"] == "read"]
        self.assertEqual(reads, [])

    async def test_resume_uses_original_run_and_excludes_concurrent_claimants(self):
        started = await self.send("导航到超市")
        task_id, run_id = started["memory_task_id"], started["task_id"]
        token = self.store.claim_run(self.driver, task_id, run_id)
        self.assertIsNotNone(token)
        with closing(MemoryStore(self.path, clock=lambda: self.now)) as reopened:
            same_driver, _ = reopened.open_session("driver-a")
            self.assertIsNone(reopened.claim_run(same_driver, task_id, run_id))
            self.now += 36
            manager = build_memory(reopened)
            resumed = await manager.submit(same_driver, "/resume")
            self.assertEqual(resumed["task_id"], run_id)
            await manager.drive(same_driver, task_id, run_id)
            self.store.finish_run_claim(self.driver, task_id, token, self.store.get_run(run_id))
            self.assertEqual(reopened.tasks(same_driver)[0]["reason"], "arrival")
            self.assertEqual(sum(event["kind"] == "route_confirmed" for event in reopened.events(same_driver, task_id)), 1)

    async def test_pause_resume_and_cancel_use_the_original_navigation_task(self):
        started = await self.send("/start 公司 超市 家")
        await self.manager.drive(self.driver, started["memory_task_id"], started["task_id"])
        await self.send("/pause")
        self.assertEqual(self.store.tasks(self.driver)[0]["status"], "PAUSED")
        await self.send("/resume")
        cancelled = await self.send("/cancel")
        await self.manager.drive(self.driver, cancelled["memory_task_id"], cancelled["task_id"])
        self.assertEqual(self.store.tasks(self.driver)[0]["status"], "CANCELLED")
        self.assertEqual(self.store.get_trip().status, "cancelled")

    async def test_web_requires_the_scoped_session_and_hides_other_routes(self):
        app = _CabinApplication(self.store, FakeModel(), backend="fake", model_timeout=5, run_timeout=30,
                                memory_driver="driver-a", memory_key="local-demo-key")
        self.addAsyncCleanup(app.close)
        guest = await app.state()
        with self.assertRaises(PermissionError):
            await app.submit("/tasks", conversation_id=guest["conversation_id"])
        with self.assertRaises(PermissionError):
            await app.memory_session("invalid", guest["memory_token"])
        driver = await app.memory_session("local-demo-key", guest["memory_token"])
        with self.assertRaises(PermissionError):
            await app.state(token=guest["memory_token"])
        await app.submit("导航到超市", token=driver["memory_token"])
        await asyncio.gather(*app._runs.values())
        self.assertIsNotNone((await app.state(token=driver["memory_token"]))["trip"])
        self.assertIsNone((await app.state(driver["conversation_id"]))["trip"])

    async def test_web_memory_plans_each_leg_and_replacement_using_configured_map(self):
        requests = []

        class MapFixture:
            timeout = 1

            async def plan_route(self, origin, stops):
                requests.append((origin, stops))
                return {"source": "amap", "distance_m": 8200, "duration_s": 960,
                        "polyline": [[116.37, 39.86], [116.39, 39.92]]}

        app = _CabinApplication(
            self.store, FakeModel(), backend="fake", model_timeout=5, run_timeout=60,
            map_provider=MapFixture(), default_origin="北京南站",
        )
        self.addAsyncCleanup(app.close)
        guest = await app.state()
        token = guest["memory_token"]
        self.assertEqual(guest["navigation_provider"], "amap")

        first = await app.submit("先去天安门，再去什刹海", token=token)
        self.assertGreater(self.store.get_run(first["task_id"]).deadline_at - time(), 60)
        await asyncio.gather(*app._runs.values())
        first_state = await app.state(token=token)
        self.assertEqual(first_state["navigation_route"]["source"], "amap")
        self.assertEqual(first_state["navigation_route"]["distance_m"], 8200)
        self.assertTrue(any((node.get("output") or {}).get("source") == "amap" for node in first_state["task_nodes"]))

        await app.submit("/replace 天安门 北京西站", token=token)
        await asyncio.gather(*app._runs.values())
        await app.submit("/arrive 北京西站", token=token)
        resumed = await app.submit("/continue", token=token)
        await asyncio.gather(*app._runs.values())
        state = await app.state(token=token)
        self.assertEqual(state["run"]["status"], "completed")
        self.assertEqual(state["navigation_route"]["source"], "amap")
        self.assertEqual(resumed["memory_task_id"], first["memory_task_id"])
        self.assertEqual(requests, [
            ("北京南站", ["天安门"]),
            ("北京南站", ["北京西站"]),
            ("北京西站", ["什刹海"]),
        ])

    async def test_started_memory_web_connects_to_netease_when_the_user_requests_a_song(self):
        calls = []
        ready = asyncio.get_running_loop().create_future()
        db = self.path.with_name("web-music.sqlite3")

        @asynccontextmanager
        async def connect(database, *, memory_mode):
            self.assertEqual((database, memory_mode), (db, True))

            async def call(tool, arguments):
                calls.append((tool, arguments))
                if tool == "media_get_state":
                    return {"status": "playing", "title": "七里香", "artist": "周杰伦"}
                if "reference" in arguments:
                    return {"status": "submitted"}
                return {
                    "status": "found", "candidates": [
                        {"id": "101", "title": "七里香", "album": "候选 A", "artists": ["周杰伦"]},
                        {"id": "102", "title": "七里香", "album": "候选 B", "artists": ["周杰伦"]},
                    ],
                }

            yield call

        def capture_server(*args, **kwargs):
            server = _CabinServer(*args, **kwargs)
            ready.set_result(server.application)
            return server

        with patch("carbin_agent.web.server._CabinServer", side_effect=capture_server), patch(
            "carbin_agent.web.server.connect_media", side_effect=connect,
        ) as connector, redirect_stdout(StringIO()):
            web = asyncio.create_task(run_web(
                db, FakeModel(), backend="fake", model_timeout=5, run_timeout=30, port=0, memory_mode=True,
            ))
            try:
                app = await asyncio.wait_for(ready, timeout=5)
                token = (await app.state())["memory_token"]
                connector.assert_not_called()
                reply = await app.submit("播放周杰伦的《七里香》", token=token)
                self.assertIn("候选 B", reply["message"])
                played = await app.submit("第二个", token=token)
                self.assertIn("网易云正在播放", played["message"])
                self.assertEqual(app.memory.store.tasks(app.memory.session(token), domain="music")[0]["status"], "COMPLETED")
            finally:
                web.cancel()
                with suppress(asyncio.CancelledError):
                    await web

        self.assertEqual(calls, [
            ("media_search_song", {"title": "七里香", "artist": "周杰伦"}),
            ("media_play_song", {"reference": "102"}),
            ("media_get_state", {}),
        ])

    async def test_simulated_candidates_do_not_dispatch_a_real_song_id_after_switching_catalogs(self):
        await self.send("播放孙燕姿的《遇见》")
        self.assertIn("song_version", self.store.frames(self.driver))
        with patch("carbin_agent.web.server.connect_media") as connect:
            real_media = MediaCommands(connect, self.store, catalog="netease")
            manager = build_memory(self.store, media=real_media)
            reply = await manager.submit(self.driver, "第二个")
        self.assertIn("候选已失效", reply["message"])
        connect.assert_not_called()

    async def test_http_session_and_command_round_trip(self):
        app = _CabinApplication(self.store, FakeModel(), backend="fake", model_timeout=5, run_timeout=30,
                                memory_driver="driver-a", memory_key="local-demo-key")
        self.addAsyncCleanup(app.close)
        server = self.enterContext(_CabinServer(0, app, asyncio.get_running_loop(), request_timeout=5))
        http_task = asyncio.create_task(asyncio.to_thread(server.serve_forever, 0.02))

        async def shutdown():
            await asyncio.to_thread(server.shutdown)
            await http_task

        self.addAsyncCleanup(shutdown)

        def request(path, payload=None, token=None):
            headers = {"Content-Type": "application/json"}
            if token:
                headers["X-Carbin-Session"] = token
            with closing(http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=5)) as connection:
                connection.request("GET" if payload is None else "POST", path,
                                   body=json.dumps(payload) if payload is not None else None, headers=headers)
                response = connection.getresponse()
                return response.status, json.loads(response.read())

        status, guest = await asyncio.to_thread(request, "/api/state")
        self.assertEqual(status, 200)
        payload = {"text": "先去超市，再回家", "request_id": "a" * 32}
        status, _ = await asyncio.to_thread(request, "/api/commands", payload)
        self.assertEqual(status, 403)
        status, started = await asyncio.to_thread(request, "/api/commands", payload, guest["memory_token"])
        self.assertEqual(status, 200, started)
        await asyncio.gather(*app._runs.values())
        status, state = await asyncio.to_thread(request, "/api/state", None, guest["memory_token"])
        self.assertEqual(status, 200)
        self.assertEqual(state["trip"]["stops"], ["超市"])
        self.assertEqual(state["memory_tasks"][0]["status"], "WAITING_EVENT")
        self.assertEqual(state["memory_audit"]["database"]["name"], self.path.name)
        self.assertTrue(any(entry["turn_id"] == started["turn_id"] and entry["title"] == "保存路线确认与到站等待"
                            for entry in state["memory_audit"]["entries"]))
        arrive = {"text": "/arrive 超市", "request_id": "b" * 32, "expected_run_id": started["task_id"]}
        status, _ = await asyncio.to_thread(request, "/api/commands", arrive, guest["memory_token"])
        self.assertEqual(status, 200)
        status, replay = await asyncio.to_thread(request, "/api/commands", arrive, guest["memory_token"])
        self.assertEqual(status, 200)
        self.assertTrue(replay["replayed"])

        for text, request_id in (("有点热", "1" * 32), ("调到24度", "2" * 32)):
            status, comfort = await asyncio.to_thread(request, "/api/commands", {"text": text, "request_id": request_id},
                                                     guest["memory_token"])
            self.assertEqual(status, 200, comfort)
        self.assertEqual(comfort["vehicle_result"]["state"]["climate"]["temperature_c"], 24)

        for text, request_id in (("空调调到22度", "c" * 32), ("还是有点冷，调到23度吧", "d" * 32)):
            status, adjustment = await asyncio.to_thread(request, "/api/commands", {"text": text, "request_id": request_id},
                                                        guest["memory_token"])
            self.assertEqual(status, 200, adjustment)
        status, state = await asyncio.to_thread(request, "/api/state", None, guest["memory_token"])
        self.assertEqual(status, 200)
        self.assertEqual(state["vehicle"]["climate"]["temperature_c"], 23)
        self.assertTrue(any(entry["turn_id"] == adjustment["turn_id"] and entry["component"] == "focus"
                            and entry["direction"] == "read" for entry in state["memory_audit"]["entries"]))

        status, driver = await asyncio.to_thread(request, "/api/memory/session", {"key": "local-demo-key"}, guest["memory_token"])
        self.assertEqual(status, 200, driver)
        text = {"text": "我最喜欢孙燕姿的《天黑黑》", "request_id": "e" * 32}
        status, remembered = await asyncio.to_thread(request, "/api/commands", text, driver["memory_token"])
        self.assertEqual(status, 200, remembered)
        self.assertTrue(remembered["personal_memory"])
        payload = {"text": "/memory export", "request_id": "f" * 32}
        status, exported = await asyncio.to_thread(request, "/api/commands", payload, driver["memory_token"])
        self.assertEqual(status, 200)
        self.assertTrue(any(item.get("song", {}).get("title") == "天黑黑" for item in exported["memory_export"]["records"]))

    def test_legacy_entry_cannot_open_a_memory_database(self):
        with self.assertRaises(ValueError):
            SqliteStore(self.path)
