import asyncio
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import AsyncMock, patch

from carbin_agent.adapters.model_api import OpenAICompatibleModel
from carbin_agent.adapters.sqlite_store import SqliteStore
from carbin_agent.agents.experiment import ExperimentConfig
from carbin_agent.agents.roles import FakeModel
from carbin_agent.agents.tools import SimulatedNavigation, ToolGateway, simulated_readers
from carbin_agent.bootstrap import build
from carbin_agent.cabin.workflow import CabinCommands, TripWorkflow
from carbin_agent.skills.cli import evaluate
from carbin_agent.skills.critic import (
    CRITIC_GUIDANCE, MANUAL, NAVIGATION, NAV_MAP_SOURCE, baseline, examples, navigation_view,
)
from carbin_agent.skills.evolution import Decision, SkillStore, artifact, has_rule, validate_artifact


class SkillEvolutionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.store = self.enterContext(closing(SkillStore(self.root / "skills.sqlite3")))
        self.base = self.store.seed(NAVIGATION, baseline(NAVIGATION))
        self.model = FakeModel()

    def propose_from_feedback(self):
        inputs = examples(NAVIGATION)[0].inputs | {"candidate_trip_id": "observed-trip"}
        feedback = self.store.feedback(
            self.base["version_id"], "observed-trip:critic:0", "missed_issue", NAV_MAP_SOURCE,
            "确认缺少地图来源", inputs, Decision(True), Decision(False, ("map",)),
        )
        return self.store.auto(feedback, CRITIC_GUIDANCE)

    async def test_activation_requires_a_pass_for_the_matching_evaluator_and_base(self):
        candidate = self.propose_from_feedback()
        self.assertEqual(self.propose_from_feedback(), candidate)
        value = candidate["artifact"]
        second = self.store.propose(NAVIGATION, artifact(
            value["name"], value["description"], value["files"] | {"references/notes.md": "Review coverage"},
        ))
        version = candidate["version_id"]
        evaluator = self.model.skill_evaluator
        with self.assertRaisesRegex(ValueError, "尚未通过"):
            self.store.activate(version, evaluator)
        self.assertTrue((await evaluate(self.store, version, self.model))["passed"])
        self.assertTrue((await evaluate(self.store, second["version_id"], self.model))["passed"])
        with self.assertRaisesRegex(ValueError, "尚未通过"):
            self.store.activate(version, "api:another-backend")
        self.store.activate(version, evaluator)
        self.assertEqual(self.store.active_for(NAVIGATION, evaluator), candidate)
        with self.assertRaisesRegex(ValueError, "所用模型"):
            self.store.active_for(NAVIGATION, "api:another-backend")
        with self.assertRaisesRegex(ValueError, "已更新"):
            self.store.activate(second["version_id"], evaluator)
        self.assertEqual(self.store.rollback(NAVIGATION), self.base)

    async def test_false_positive_candidate_removes_only_the_bound_rule(self):
        candidate = self.propose_from_feedback()
        value = candidate["artifact"]
        extra = "<!-- evoagent:learned:OTHER-RULE:start -->\nPreserve this rule.\n<!-- evoagent:learned:OTHER-RULE:end -->"
        version = self.store.propose(NAVIGATION, artifact(value["name"], value["description"], {
            "SKILL.md": value["files"]["SKILL.md"] + "\n" + extra + "\n",
            "references/notes.md": "Review coverage",
        }))["version_id"]
        await evaluate(self.store, version, self.model)
        self.store.activate(version, self.model.skill_evaluator)
        inputs = examples(NAVIGATION)[0].inputs
        feedback = self.store.feedback(
            version, "false-positive:critic:0", "false_positive", NAV_MAP_SOURCE, "人工核对后确认误判",
            inputs, Decision(False, ("map",)), Decision(True),
        )
        removal = self.store.auto(feedback, CRITIC_GUIDANCE)
        self.assertFalse(has_rule(removal["artifact"], NAV_MAP_SOURCE))
        self.assertIn(extra, removal["artifact"]["files"]["SKILL.md"])
        self.assertEqual(removal["artifact"]["files"]["references/notes.md"], "Review coverage")
        report = await evaluate(self.store, removal["version_id"], self.model)
        self.assertFalse(report["passed"])
        with self.assertRaisesRegex(ValueError, "尚未通过"):
            self.store.activate(removal["version_id"], self.model.skill_evaluator)

    async def test_run_resumes_with_its_saved_skill_after_a_new_version_is_published(self):
        class InterruptedReview(FakeModel):
            async def review_critic_with_skill(self, view, skill):
                raise asyncio.CancelledError

        async def missing_source(arguments):
            return (await simulated_readers()["map"](arguments)) | {"source": None}

        def tools(trips):
            return ToolGateway(simulated_readers() | {"map": missing_source}, SimulatedNavigation(trips))

        path = self.root / "trips.sqlite3"
        with closing(SqliteStore(path)) as trips:
            submission = await CabinCommands(trips, self.model, tools(trips)).submit("/start 公司 家")
            workflow = TripWorkflow(trips, InterruptedReview(), tools(trips), skills=self.store)
            with self.assertRaises(asyncio.CancelledError):
                await workflow.execute(submission.task_id)

        candidate = self.propose_from_feedback()
        await evaluate(self.store, candidate["version_id"], self.model)
        self.store.activate(candidate["version_id"], self.model.skill_evaluator)

        with closing(SqliteStore(path)) as trips:
            run = await TripWorkflow(trips, self.model, tools(trips), skills=self.store).execute(submission.task_id)
            self.assertEqual(run.status, "completed")
            result = trips.get_step(run.task_id, "critic:0").result
            self.assertEqual(result["skill"]["version_id"], self.base["version_id"])
            self.assertTrue(result["allowed"])

    async def test_fixed_and_evolving_share_a_baseline_and_pin_before_the_first_step(self):
        base_id = self.base["version_id"]
        evolving = ExperimentConfig(name="evolving", skill_mode="evolving")
        fixed = ExperimentConfig(name="fixed")
        path = self.root / "experiment.sqlite3"
        with closing(SqliteStore(path)) as trips:
            evolving_commands, _ = build(trips, self.model, skills=self.store, experiment=evolving)
            fixed_commands, _ = build(trips, self.model, skills=self.store, experiment=fixed)
            self.assertEqual(fixed_commands.navigation_experiment()["critic_skill"],
                             evolving_commands.navigation_experiment()["critic_skill"])
            pending = await evolving_commands.submit("/start 公司 家")
            self.assertIsNone(trips.get_step(pending.task_id, "lead:plan"))

        candidate_id = self.propose_from_feedback()["version_id"]
        await evaluate(self.store, candidate_id, self.model)
        self.store.activate(candidate_id, self.model.skill_evaluator)

        with closing(SqliteStore(path)) as trips:
            _, resumed = build(trips, self.model, skills=self.store, experiment=ExperimentConfig(critic=False))
            run = await resumed.execute(pending.task_id)
            self.assertEqual(run.status, "completed", run.error)
            self.assertEqual(trips.get_step(run.task_id, "critic:0").result["skill"]["version_id"], base_id)

        for config, expected in ((fixed, base_id), (evolving, candidate_id)):
            with self.subTest(config=config.name), closing(SqliteStore(":memory:")) as trips:
                commands, workflow = build(trips, self.model, skills=self.store, experiment=config)
                submission = await commands.submit("/start 公司 家")
                run = await workflow.execute(submission.task_id)
                self.assertEqual(run.status, "completed", run.error)
                self.assertEqual(trips.get_step(run.task_id, "critic:0").result["skill"]["version_id"], expected)

    async def test_api_critic_includes_the_candidate_guidance_and_supporting_files(self):
        model = OpenAICompatibleModel(base_url="https://model.example/v1", api_key="fixture-key", model="fixture")
        skill = self.propose_from_feedback()["artifact"]
        skill = artifact(skill["name"], skill["description"], skill["files"] | {"references/evidence.md": "Evidence notes"})
        view = navigation_view(examples(NAVIGATION)[0].inputs)
        with patch.object(model, "_ask", new=AsyncMock(return_value={"allowed": False, "rework": ["map"]})) as ask:
            result = await model.review_critic_with_skill(view, skill)
        self.assertEqual(result.rework, ("map",))
        prompt, payload = ask.await_args.args
        self.assertIn(NAV_MAP_SOURCE, prompt)
        self.assertIn("Evidence notes", prompt)
        self.assertNotIn("SKILL.md", payload)

    def test_artifact_digest_covers_supporting_files(self):
        skill = baseline(MANUAL)
        self.assertEqual(validate_artifact(skill), skill)
        with self.assertRaisesRegex(ValueError, "摘要"):
            validate_artifact(skill | {"files": skill["files"] | {"references/extra.md": "Changed"}})
        with self.assertRaisesRegex(ValueError, "相对 Markdown"):
            artifact(skill["name"], skill["description"], skill["files"] | {"../extra.md": "Invalid path"})
