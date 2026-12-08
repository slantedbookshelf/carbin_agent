import asyncio
from contextlib import closing
import http.client
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from carbin_agent.adapters.memory_store import MemoryStore, VEHICLE_FOCUS_TTL_SECONDS
from carbin_agent.adapters.sqlite_store import SqliteStore, StoreConflict
from carbin_agent.agents.roles import FakeModel
from carbin_agent.bootstrap import build_memory
from carbin_agent.cabin.vehicle import VehicleControls
from carbin_agent.web.server import _CabinApplication, _CabinServer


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

        def timeout_on_climate(operation_id, tool, arguments, updates):
            if tool == "vehicle_set_climate":
                raise TimeoutError("温度设置尚未确认")
            return apply_action(operation_id, tool, arguments, updates)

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
