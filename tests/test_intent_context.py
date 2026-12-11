import unittest

from carbin_agent.cabin.intent import ContextTarget, IntentContext
from carbin_agent.cabin.intent_context import estimate_intent_context_tokens, select_intent_context


class IntentContextSelectionTests(unittest.TestCase):
    def setUp(self):
        self.available = IntentContext(
            recent_messages=({"user": "天气怎么样", "assistant": "现在晴天。"},
                             {"user": "个人记忆请求", "assistant": "私人数据"}),
            targets={
                "recent_climate": ContextTarget("vehicle.climate.set_temperature", "receipt-private", status="confirmed",
                                                facts={"last_confirmed_temperature_c": 24}),
                "active_navigation": ContextTarget("navigation.continue", "task-private", status="waiting_user"),
            },
            task_facts={"media": {"status": "waiting_user", "song": "遇见", "versions": [
                {"number": 1, "label": "The Moment"}, {"number": 2, "label": "现场版"},
            ]}, "navigation": {"status": "waiting_user", "destination": "家", "remaining": ["家"]}},
        )

    def test_fresh_requests_do_not_inherit_other_tasks_or_history(self):
        for text in ("查一下天气", "请把座舱温度设为23度", "播放孙燕姿的《天黑黑》", "为什么会有潮汐"):
            with self.subTest(text=text):
                self.assertEqual(select_intent_context(text, self.available).model_view(), {})

    def test_brief_control_preserves_competing_tasks(self):
        view = select_intent_context("继续", self.available).model_view()
        self.assertEqual(set(view["targets"]), {"active_navigation"})
        self.assertEqual(set(view["task_facts"]), {"navigation", "media"})
        nav_only = select_intent_context("继续导航", self.available).model_view()
        self.assertEqual(set(nav_only["task_facts"]), {"navigation"})
        vague = select_intent_context("还是刚才那个", self.available).model_view()
        self.assertIn("media", vague["task_facts"])

    def test_history_fallback_is_scoped_to_one_relevant_turn(self):
        view = select_intent_context("那明天的天气呢？", self.available).model_view()
        self.assertEqual(view, {"recent_messages": ({"user": "天气怎么样", "assistant": "现在晴天。"},)})

    def test_history_does_not_restore_an_expired_choice(self):
        available = IntentContext(recent_messages=({"user": "播放《遇见》", "assistant": "选现场版还是原版？"},))
        self.assertEqual(select_intent_context("还是刚才那个现场版", available).model_view(), {})

    def test_oversized_route_retains_destination_and_next_stop(self):
        available = IntentContext(targets=self.available.targets, task_facts={
            "navigation": {"status": "waiting_user", "destination": "家",
                           "remaining": ["超市", *(["某个较长的途经道路名称"] * 100), "家"]},
        })
        selected = select_intent_context("下一站是哪？", available, token_budget=180)
        self.assertLessEqual(estimate_intent_context_tokens(selected), 180)
        self.assertEqual(selected.task_facts["navigation"], {
            "status": "waiting_user", "destination": "家", "next_stop": "超市", "remaining_count": 102,
        })
        self.assertEqual(set(selected.targets), {"active_navigation"})
