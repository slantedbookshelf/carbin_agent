from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from carbin_agent.adapters.memory_store import MemoryStore
from carbin_agent.bootstrap import build_memory


class PersonalMemoryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "cabin.sqlite3"
        self.now = 1764547200.0  # 2025-12-01 UTC
        self.store = self.enterContext(closing(MemoryStore(self.path, clock=lambda: self.now)))
        self.manager = build_memory(self.store)
        self.driver, _ = self.store.open_session("first")

    async def send(self, text, *, session=None, request_id=None):
        return await self.manager.submit(session or self.driver, text, request_id)

    async def start(self, text):
        result = await self.send(text)
        await self.manager.drive(self.driver, result["memory_task_id"], result["task_id"], result["turn_id"])
        return result

    async def test_confirmed_visit_is_recalled_by_category_across_sessions(self):
        route = await self.start("导航到东街生鲜卖场")
        self.assertEqual(self.store.personal.entries(self.driver, "episode"), [])
        await self.send("/arrive 东街生鲜卖场", request_id="arrival")
        replay = await self.send("/arrive 东街生鲜卖场", request_id="arrival")
        self.assertTrue(replay["replayed"])
        records = self.store.personal.entries(self.driver, "episode")
        self.assertEqual([row["kind"] for row in records].count("arrival"), 1)
        self.assertTrue(any(row["kind"] == "trip_completed" for row in records))
        search = await self.send("/memory search 超级市场 from=2025-12-01 before=2025-12-02")
        self.assertIn("到达东街生鲜卖场", search["message"])
        self.assertNotIn("东街", (await self.send("/memory search 超市 before=2025-12-01"))["message"])

        with closing(MemoryStore(self.path, clock=lambda: self.now)) as reopened:
            other, _ = reopened.open_session("other")
            self.assertEqual(reopened.personal.latest_places(other, "超市"), [])
            same, _ = reopened.open_session("first")
            manager = build_memory(reopened)
            reply = await manager.submit(same, "去上次去过的那个超市")
            self.assertNotEqual(reply["task_id"], route["task_id"])
            self.assertEqual(reopened.get_trip().stops, ("东街生鲜卖场",))
            self.assertTrue(any(row["memory_type"] == "episodic" and row["direction"] == "read"
                                for row in reopened.memory_audit(same)["entries"]))

    async def test_favorite_is_explicit_and_preserves_the_selected_version(self):
        await self.send("播放《天黑黑》")
        self.assertIn("还没有", (await self.send("播放我最喜欢的那首歌"))["message"])
        await self.send('/memory favorite "遇见" "孙燕姿" "The Moment"')
        result = await self.send("播放我最喜欢的那首歌")
        self.assertIn("正在播放", result["message"])
        self.assertEqual(self.store.personal.export(self.driver)["evidence"][-1]["topic"], "music")
        exported = await self.send("/memory export", request_id="export")
        bundle = exported["memory_export"]
        self.assertTrue(any(row.get("attributes", {}).get("album") == "The Moment" for row in bundle["records"]))
        self.assertTrue(any(row["relation"] == "performed_by" for row in bundle["relations"]))
        replay = await self.send("/memory export", request_id="export")
        self.assertTrue(replay["replayed"])
        self.assertNotIn("memory_export", replay)

    async def test_inferred_song_requires_repeated_confirmed_playback_and_user_choice(self):
        for index in range(2):
            await self.send("播放《天黑黑》", request_id=f"play-{index}")
        self.assertIn("还没有", (await self.send("播放我最喜欢的那首歌"))["message"])
        self.now += 86400
        self.driver, _ = self.store.open_session("first")
        await self.send("播放《天黑黑》", request_id="play-next-day")
        inferred = await self.send("播放我最喜欢的那首歌")
        self.assertIsNone(inferred["memory_task_id"])
        self.assertIn("天黑黑", inferred["message"])
        selected = await self.send("选记忆第1个")
        self.assertIn("正在播放", selected["message"])
        await self.send("我最喜欢孙燕姿的《遇见》")
        explicit = await self.send("播放我最喜欢的那首歌")
        self.assertIn("有几个版本", explicit["message"])
        self.assertNotIn("天黑黑", explicit["message"])

    async def test_alias_lookup_and_forgetting_an_inferred_preference(self):
        with self.store._write():
            self.store.personal.record_visit(self.driver, "东区购物广场", "old-visit")
        place = next(row for row in self.store.personal.entries(self.driver, "entity") if row["kind"] == "place")
        await self.send(f"/memory alias {place['id']} 周末常去的商场")
        self.assertIn("东区购物广场", (await self.send("/memory search 周末常去的商场"))["message"])
        self.assertIsNotNone((await self.send("去上次去过的那个周末常去的商场"))["task_id"])

        await self.send("空调调到22度")
        await self.send("空调调到22度")
        self.now += 86400
        self.driver, _ = self.store.open_session("first")
        await self.send("空调调到22度")
        self.assertIn("可能偏好", (await self.send("我喜欢空调多少度"))["message"])
        self.assertIn("推断", (await self.send("/memory list preference"))["message"])
        self.assertIn("已删除", (await self.send("/memory forget inferred-temperature-22"))["message"])
        self.assertIn("暂时没有", (await self.send("我喜欢空调多少度"))["message"])

    async def test_home_and_temperature_governance_and_guest_isolation(self):
        await self.send("记住我家在人民路99号")
        await self.send("我家现在搬到南区77号")
        await self.send("我喜欢空调23度")
        await self.send("我夏天喜欢空调26度")
        self.assertIn("26°C", (await self.send("夏天我喜欢空调多少度"))["message"])
        self.assertIn("23°C", (await self.send("空调调到我喜欢的温度"))["message"])
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 23)
        listing = await self.send("/memory list entity")
        self.assertNotIn("人民路", listing["message"])
        self.assertNotIn("南区77号", listing["message"])
        self.assertTrue(any(row["kind"] == "correction" for row in self.store.personal.entries(self.driver, "episode")))
        stored = self.store.conversation_history(self.driver.session_id)
        self.assertTrue(all("南区77号" not in row["user"] for row in stored))
        guest, _ = self.store.open_session()
        self.assertIn("先登录", (await self.send("/memory", session=guest))["message"])
        self.assertIn("先登录", (await self.send("我喜欢空调24度", session=guest))["message"])
        route = await self.start("导航回家")
        self.assertIsNotNone(route["task_id"])
        self.assertEqual(self.store.get_trip().stops, ("南区77号",))

    async def test_same_name_candidates_are_checked_again_after_deletion(self):
        with self.store._write():
            old = self.store.personal.record_visit(self.driver, "东区分店", "east", provider_id="amap:1", resolved_name="惠民超市")
            recent = self.store.personal.record_visit(self.driver, "西区分店", "west", provider_id="amap:2", resolved_name="惠民超市")
        response = await self.send("去上次去过的那家惠民超市")
        self.assertIn("多个同名地点", response["message"])
        self.assertIn("西区分店", response["message"])
        self.assertIsNone(response["task_id"])
        await self.send(f"/memory forget {recent}")
        self.assertIn("已变化", (await self.send("选记忆第1个"))["message"])
        with self.store._write():
            self.assertIsNone(self.store.personal.record_visit(self.driver, "西区分店", "west",
                                                               provider_id="amap:2", resolved_name="惠民超市"))
        self.assertEqual([row["id"] for row in self.store.personal.latest_places(self.driver, "超市")], [old])

    async def test_expired_visits_are_not_recalled(self):
        with self.store._write():
            self.store.personal.record_visit(self.driver, "东街超市", "expired-visit")
        self.now += 90 * 86400
        self.driver, _ = self.store.open_session("first")
        self.assertIn("找不到", (await self.send("去上次去过的那个超市"))["message"])

    async def test_approximate_place_match_waits_for_confirmation(self):
        with self.store._write():
            self.store.personal.record_visit(self.driver, "东区购物广场", "recorded")
        self.assertIn("找不到", (await self.send("去上次去过的那个#"))["message"])
        similar = await self.send("去上次去过的那个东区购物广厂")
        self.assertIn("名称相近", similar["message"])
        self.assertIsNone(similar["task_id"])
        self.assertIsNone(self.store.get_trip())
        self.assertIsNotNone((await self.send("选记忆第1个"))["task_id"])
        self.assertEqual(self.store.get_trip().stops, ("东区购物广场",))
