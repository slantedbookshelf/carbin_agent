from contextlib import closing
import unittest

from carbin_agent.__main__ import describe_run
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.cabin.domain import Trip
from carbin_agent.mcp.navigation import _action_result


class SummaryChannelTests(unittest.TestCase):
    def test_cli_and_mcp_report_the_same_confirmed_historical_route(self):
        with closing(SqliteStore(":memory:")) as store:
            trip = Trip.start("trip", "公司", ("超市", "家"))
            first = store.save_trip(None, trip, run_kind="route")
            operation_id = f"{first.task_id}:navigation"
            receipt = {
                "operation_id": operation_id, "trip_id": trip.trip_id,
                "revision": first.revision, "kind": "route", "stops": ["超市", "家"],
            }
            attempt = store.begin_step(first.task_id, "navigation", "navigation")
            store.complete_step(first.task_id, "navigation", attempt, receipt)
            store.confirm_navigation(first.task_id, receipt)

            trip = store.get_trip(trip.trip_id)
            store.save_trip(trip, trip.replace_stop("超市", "商场"), run_kind="route")
            first = store.get_run(first.task_id)
            result = _action_result(store, first)

            self.assertIsNone(store.navigation_receipt(operation_id))
            self.assertEqual(result["receipt"], receipt)
            self.assertEqual(result["summary"]["outcome"], "success")
            self.assertEqual(describe_run(first, store), result["summary"]["message"])
            self.assertIn("超市", result["summary"]["message"])
            self.assertNotIn("商场", result["summary"]["message"])

    def test_mcp_apply_summary_waits_for_runtime_receipt_confirmation(self):
        with closing(SqliteStore(":memory:")) as store:
            trip = Trip.start("trip", "公司", ("家",))
            run = store.save_trip(None, trip, run_kind="route")
            operation_id = f"{run.task_id}:navigation"
            store.apply_navigation(trip.trip_id, trip.revision, operation_id, "route", trip.remaining)
            store.finish_run(run.task_id, "needs_reconciliation", "导航提交尚待核对")
            run = store.get_run(run.task_id)
            result = _action_result(store, run)

            self.assertIsNotNone(store.navigation_receipt(operation_id))
            self.assertIsNone(result["receipt"])
            self.assertIsNone(result["route"])
            self.assertEqual(result["summary"]["outcome"], "pending")
            self.assertEqual(result["summary"]["completed"], [])
            self.assertEqual(describe_run(run, store), result["summary"]["message"])
