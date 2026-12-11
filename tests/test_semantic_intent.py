import unittest
from unittest.mock import patch

from carbin_agent.__main__ import interactive
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.roles import FakeModel, LeadAgent
from carbin_agent.bootstrap import build
from carbin_agent.cabin.intent import ContextTarget, IntentContext
from carbin_agent.cabin.intent_compat import to_command


CLIMATE = IntentContext(targets={"recent_climate": ContextTarget("vehicle.climate.set_temperature", "t1")})
MEDIA = IntentContext(targets={"recent_media": ContextTarget("media.play", "m1")})
ROUTE = IntentContext(targets={"active_navigation": ContextTarget("navigation.continue", "n1", status="waiting_user")})


class OfflineSemanticMatrixTests(unittest.IsolatedAsyncioTestCase):
    async def test_interactive_cli_uses_one_conversation_for_pending_answers(self):
        store = SqliteStore(":memory:")
        self.addCleanup(store.close)
        commands, workflow = build(store)
        with patch("builtins.input", side_effect=["有点热", "调到24度", "/quit"]), patch("builtins.print"):
            await interactive(store, commands, workflow)
        receipts = store.recent_vehicle_actions()
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["arguments"], {"temperature_c": 24})

    async def test_speech_act_slots_actionability_and_tool_policy(self):
        comfort = "vehicle.climate.adjust_comfort"
        relative = "vehicle.climate.adjust_temperature"
        set_temp = "vehicle.climate.set_temperature"
        play = "media.play"
        clarify = "need_clarification"
        cases = (
            ("好热", None, "vehicle", comfort, "implicit_request", {"direction": "cooler"}, clarify, False),
            ("有点热", None, "vehicle", comfort, "implicit_request", {"direction": "cooler"}, clarify, False),
            ("太冷了", None, "vehicle", comfort, "implicit_request", {"direction": "warmer"}, clarify, False),
            ("冷死我了", None, "vehicle", comfort, "implicit_request", {"direction": "warmer"}, clarify, False),
            ("车里有点闷", None, "vehicle", comfort, "implicit_request", {"direction": "improve_comfort"}, clarify, False),
            ("我还是觉得热", CLIMATE, "vehicle", comfort, "implicit_request", {"direction": "cooler"}, clarify, False),
            ("把温度调到24度", None, "vehicle", set_temp, "explicit_request", {"temperature_c": 24}, "ready", True),
            ("再低一点", CLIMATE, "vehicle", relative, "follow_up", {"direction": "cooler"}, clarify, False),
            ("调高两度", CLIMATE, "vehicle", relative, "follow_up", {"direction": "warmer", "delta_c": 2}, "ready", True),
            ("不是24度，是26度", CLIMATE, "vehicle", set_temp, "correction", {"temperature_c": 26}, "ready", True),
            ("不是24度，是26度", None, "vehicle", set_temp, "uncertain", {"temperature_c": 26}, "ambiguous", False),
            ("想听歌了", None, "media", play, "implicit_request", {}, clarify, False),
            ("来点音乐", None, "media", play, "implicit_request", {}, clarify, False),
            ("放首歌", None, "media", play, "explicit_request", {}, clarify, False),
            ("播放周杰伦的歌", None, "media", play, "explicit_request", {"artist": "周杰伦"}, clarify, False),
            ("来点轻音乐", None, "media", play, "implicit_request", {"genre": "轻音乐"}, clarify, False),
            ("换一首", MEDIA, "media", "media.next", "follow_up", {}, "no_action", False),
            ("暂停一下", MEDIA, "media", "media.pause", "follow_up", {}, "no_action", False),
            ("暂停一下", None, None, None, "uncertain", {}, "ambiguous", False),
            ("我不想听歌", MEDIA, "media", play, "negated", {}, "no_action", False),
            ("继续", ROUTE, "navigation", "navigation.continue", "confirmation", {}, "ready", True),
            ("今天真热啊。", CLIMATE, "social", "social.reply", "social", {}, "informational", False),
            ("如果打开空调会不会很费电？", None, "vehicle", "vehicle.climate.energy_question", "question", {},
             "informational", False),
            ("现在空调开着吗？", None, "vehicle", "vehicle.climate.get_status", "query", {}, "ready", True),
            ("我不想开空调。", None, "vehicle", "vehicle.climate.set_power", "negated", {}, "no_action", False),
            ("有点不舒服。", None, None, None, "uncertain", {}, "ambiguous", False),
            ("你觉得今天热不热？", None, "social", "social.reply", "social", {}, "informational", False),
        )
        lead = LeadAgent(FakeModel())
        for text, context, domain, action, speech, slots, actionability, tool_allowed in cases:
            with self.subTest(text=text, context=context):
                batch, legacy = await lead.understand(text, None, context)
                item, = batch.intents
                self.assertEqual((item.domain, item.action, item.speech_act, item.slots, item.actionability),
                                 (domain, action, speech, slots, actionability))
                command = to_command(batch, legacy)
                runtime_follow_up = action in {relative, "navigation.continue"} and item.actionability == "ready"
                tool_command = command is not None and command.kind not in {"chat", "clarify"}
                self.assertEqual(tool_allowed, runtime_follow_up or tool_command)
