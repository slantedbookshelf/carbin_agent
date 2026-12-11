from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from carbin_agent.adapters.sqlite_store import SqliteStore, StoreConflict
from carbin_agent.bootstrap import build
from carbin_agent.cabin.vehicle import VehicleControls


class VehicleControlTests(unittest.TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "vehicle.sqlite3"
        self.store = self.enterContext(closing(SqliteStore(self.path)))
        self.vehicle = VehicleControls(self.store)

    def test_receipt_replay_preserves_newer_state_across_connections(self):
        first = self.vehicle.execute("vehicle_set_climate", {"temperature_c": 22}, "climate-1")
        self.assertEqual(first["changes"], [{"field": "climate.temperature_c", "before": 26, "after": 22}])

        with closing(SqliteStore(self.path)) as other:
            controls = VehicleControls(other)
            second = controls.execute("vehicle_set_window", {"window": "front_right", "opening_pct": 50}, "window-1")
            self.assertEqual(controls.get_state()["climate"]["temperature_c"], 22)

        self.assertEqual(self.vehicle.execute("vehicle_set_climate", {"temperature_c": 22}, "climate-1"), first)
        self.assertEqual(self.vehicle.get_state(), second["state"])
        self.assertEqual([item["operation_id"] for item in self.store.recent_vehicle_actions()], ["window-1", "climate-1"])
        with self.assertRaises(StoreConflict):
            self.vehicle.execute("vehicle_set_climate", {"temperature_c": 23}, "climate-1")

    def test_invalid_values_leave_state_and_receipts_untouched(self):
        initial = self.vehicle.get_state()
        for tool, arguments in (
            ("vehicle_set_climate", {}),
            ("vehicle_set_climate", {"on": False, "temperature_c": 31}),
            ("vehicle_set_climate", {"on": 1}),
            ("vehicle_set_window", {"window": "front_right", "opening_pct": True}),
            ("vehicle_set_window", {"window": "front_right", "opening_pct": 101}),
            ("vehicle_set_window", {"window": "sunroof", "opening_pct": 50}),
        ):
            with self.subTest(tool=tool, arguments=arguments), self.assertRaises(ValueError):
                self.vehicle.execute(tool, arguments)
        self.assertEqual(self.vehicle.get_state(), initial)
        self.assertEqual(self.store.recent_vehicle_actions(), [])


class VehicleSummaryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.store = self.enterContext(closing(SqliteStore(":memory:")))
        self.commands, _ = build(self.store)

    async def test_partial_summary_lists_confirmed_and_remaining_settings(self):
        write_vehicle = self.commands.tools.write_vehicle

        async def lose_window_receipt(role, tool, arguments, operation_id, **kwargs):
            receipt = await write_vehicle(role, tool, arguments, operation_id, **kwargs)
            if tool == "vehicle_set_window":
                raise TimeoutError("车窗回执超时")
            return receipt

        with patch.object(self.commands.tools, "write_vehicle", side_effect=lose_window_receipt):
            result = await self.commands.submit("空调调到 26 度，副驾车窗开一半，左后车窗开一半")

        self.assertEqual(result.summary.outcome, "partial")
        self.assertEqual(result.summary.completed, ("空调目标温度已设为 26°C",))
        self.assertEqual(result.summary.pending, ("副驾车窗开度设为 50%", "左后车窗开度设为 50%"))
        self.assertEqual(result.summary.reason_code, "vehicle_receipt_unconfirmed")
        self.assertEqual(result.summary.message, result.message)
        self.assertEqual(len(result.vehicle_result["receipts"]), 1)
        self.assertEqual(result.vehicle_result["changes"], [])
        self.assertEqual(self.store.get_vehicle_state()["windows"]["front_right"], 50)
        self.assertEqual(self.store.get_vehicle_state()["windows"]["rear_left"], 0)

    async def test_first_lost_receipt_is_pending_even_if_setting_was_applied(self):
        write_vehicle = self.commands.tools.write_vehicle

        async def lose_receipt(*args, **kwargs):
            await write_vehicle(*args, **kwargs)
            raise ConnectionError("连接已断开")

        with patch.object(self.commands.tools, "write_vehicle", side_effect=lose_receipt):
            result = await self.commands.submit("空调调到 22 度，副驾车窗开一半")

        self.assertEqual(result.summary.outcome, "pending")
        self.assertEqual(result.summary.completed, ())
        self.assertIsNone(result.vehicle_result)
        self.assertEqual(result.summary.reason_code, "vehicle_receipt_unconfirmed")
        self.assertEqual(self.store.get_vehicle_state()["climate"]["temperature_c"], 22)
        self.assertEqual(self.store.get_vehicle_state()["windows"]["front_right"], 0)
