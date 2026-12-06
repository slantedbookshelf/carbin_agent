import unittest

from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.cabin.domain import Trip
from carbin_agent.cabin.navigation_summary import summarize_navigation
from carbin_agent.cabin.task_trace import build_task_nodes


class TaskTraceTests(unittest.TestCase):
    def setUp(self):
        self.store = SqliteStore(":memory:")
        self.addCleanup(self.store.close)
        trip = Trip.start("trace-trip", "公司", ("家",))
        self.task_id = self.store.save_trip(None, trip, run_kind="route").task_id

    def trace(self, *, active=False):
        run = self.store.get_run(self.task_id)
        return build_task_nodes(
            self.store, run, summarize_navigation(self.store, run),
            events=self.store.get_events(self.task_id), active=active,
        )

    def test_abandoned_attempt_does_not_look_active_after_retry_or_finish(self):
        self.store.set_stage(self.task_id, "planning", {"revision": 1})
        step_id = "lead:plan"
        self.store.begin_step(self.task_id, step_id, "model")
        self.assertEqual(self.trace(active=True)[-1]["status"], "running")
        self.assertEqual(self.trace()[-1]["status"], "interrupted")

        self.store.begin_step(self.task_id, step_id, "model")
        attempts = [node for node in self.trace(active=True) if node["step_id"] == step_id]
        self.assertEqual([(node["attempt"], node["status"]) for node in attempts], [(1, "interrupted"), (2, "running")])

        self.store.finish_run(self.task_id, "failed", "无法生成计划")
        self.assertNotIn("running", {node["status"] for node in self.trace(active=True)})

    def test_map_output_projects_route_facts_and_preserves_legacy_registration(self):
        step_id = "worker:0:map"
        attempt = self.store.begin_step(self.task_id, step_id, "tool")
        self.store.complete_step(self.task_id, step_id, attempt, {
            "stops": ["家"], "eta_minutes": 15, "locations": [[1, 2]], "polyline": [[1, 2]],
            "provider_response": {"internal": "excluded"},
        })
        registration, worker = self.trace()
        self.assertEqual(registration["label"], "登记任务")
        self.assertEqual(worker["status"], "completed")
        self.assertEqual(worker["output"], {"stops": ["家"], "eta_minutes": 15})


if __name__ == "__main__":
    unittest.main()
