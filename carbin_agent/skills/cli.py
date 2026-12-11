"""Local entry point for proposing, evaluating, and releasing Critic Skills."""

import argparse
import asyncio
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from ..adapters.model_api import OpenAICompatibleModel
from ..adapters.sqlite_store import SqliteStore
from ..agents.roles import FakeModel
from ..agents.tools import SimulatedNavigation, ToolGateway, simulated_readers
from ..cabin.workflow import CabinCommands, TripWorkflow
from ..config import load_api_model, load_local_config
from .critic import (
    CRITIC_GUIDANCE, MANUAL, MANUAL_PROCEDURE, NAVIGATION, NAV_MAP_SOURCE,
    baseline, examples, manual_feedback_example, navigation_view,
)
from .evolution import Decision, SkillBinding, SkillStore, has_rule


_BINDINGS = {binding.task_type: binding for binding in (NAVIGATION, MANUAL)}


def _show(value: dict) -> None:
    print(json.dumps(value, ensure_ascii=False, indent=2))


async def _simulate_manual(value: dict, inputs: dict) -> Decision:
    # This fixture adapter exercises release mechanics using the known test passages.
    passage = inputs["citation"]["passage"]
    procedure_question = inputs["question"].startswith("怎么")
    if has_rule(value, MANUAL_PROCEDURE) and procedure_question and "位于" in passage:
        return Decision(False, ("manual",))
    return Decision(True)


async def evaluate(store: SkillStore, candidate_id: str, model: FakeModel | OpenAICompatibleModel) -> dict:
    version = store.version(candidate_id)
    binding = next(binding for binding in _BINDINGS.values() if binding.key == version["binding"])

    async def review(value: dict, inputs: dict) -> Decision:
        if binding == NAVIGATION:
            decision = await model.review_critic_with_skill(navigation_view(inputs), value)
            return Decision.from_dict(decision.to_dict())
        if isinstance(model, FakeModel):
            return await _simulate_manual(value, inputs)
        return await model.review_manual_with_skill(inputs, value)

    return await store.evaluate(candidate_id, model.skill_evaluator, examples(binding), review)


def record_navigation_feedback(
    skills: SkillStore, trips: SqliteStore, task_id: str, round_index: int, kind: str, evidence: str,
) -> str:
    step_id = f"critic:{round_index}"
    step = trips.get_step(task_id, step_id)
    if step is None or step.status != "completed" or not step.result or "skill" not in step.result:
        raise ValueError("该运行没有已完成且关联 Skill 版本的 Critic 审查")
    review = step.result
    version = skills.version(review["skill"]["version_id"])
    if (
        version["binding"] != NAVIGATION.key
        or version["artifact"]["content_sha256"] != review["skill"]["content_sha256"]
    ):
        raise ValueError("审查记录与 Skill 资产不匹配")
    view = navigation_view(review["review_input"])
    if kind == "missed_issue" and (view.status != "active" or view.map_evidence is None or view.map_evidence.source):
        raise ValueError("该规则只接收活动路线中地图来源缺失的反馈")
    expected = Decision(False, ("map",)) if kind == "missed_issue" else Decision(True)
    return skills.feedback(
        version["version_id"], f"{task_id}:{step_id}", kind, NAV_MAP_SOURCE, evidence,
        review["review_input"], Decision.from_dict(review), expected,
    )


async def _demo() -> int:
    with TemporaryDirectory(prefix="carbin-evolution-") as directory:
        root = Path(directory)
        model = FakeModel()
        calls = 0

        async def map_reader(arguments: dict) -> dict:
            nonlocal calls
            calls += 1
            result = await simulated_readers()["map"](arguments)
            return result | {"source": None} if calls <= 2 else result

        async def drive(trips: SqliteStore, skills: SkillStore):
            tools = ToolGateway(simulated_readers() | {"map": map_reader}, SimulatedNavigation(trips))
            command = await CabinCommands(trips, model, tools).submit("/start 公司 商场 家")
            if command.task_id is None:
                raise RuntimeError("演示导航未登记运行")
            run = await TripWorkflow(trips, model, tools, skills=skills).execute(command.task_id)
            review = trips.get_step(run.task_id, "critic:0")
            if run.status != "completed" or review is None or review.result is None:
                raise RuntimeError(f"演示导航未完成：{run.error or run.status}")
            return run, review.result

        db = root / "skills.sqlite3"
        with closing(SkillStore(db)) as skills, closing(SqliteStore(root / "before.sqlite3")) as trips:
            nav_base = skills.seed(NAVIGATION, baseline(NAVIGATION))
            run, original = await drive(trips, skills)
            feedback = record_navigation_feedback(
                skills, trips, run.task_id, 0, "missed_issue", "地图站点齐全，但地图证据的 source 为空。",
            )
            nav_version = skills.auto(feedback, CRITIC_GUIDANCE)["version_id"]
            nav_report = await evaluate(skills, nav_version, model)
            skills.activate(nav_version, model.skill_evaluator)

        with closing(SkillStore(db)) as skills, closing(SqliteStore(root / "after.sqlite3")) as trips:
            run, updated = await drive(trips, skills)
            if (
                original["skill"]["version_id"] != nav_base["version_id"] or not original["allowed"]
                or updated["skill"]["version_id"] != nav_version or updated["allowed"]
                or updated["rework"] != ["map"] or calls != 3
            ):
                raise RuntimeError("发布后任务没有按新版 Skill 执行单独的地图返工")
            manual = skills.seed(MANUAL, baseline(MANUAL))
            manual_feedback = skills.feedback(
                manual["version_id"], "manual-demo:0", "missed_issue", MANUAL_PROCEDURE,
                "引用片段只描述位置，无法支持回答中的操作步骤。", manual_feedback_example(),
                Decision(True), Decision(False, ("manual",)),
            )
            manual_version = skills.auto(manual_feedback, CRITIC_GUIDANCE)["version_id"]
            manual_report = await evaluate(skills, manual_version, model)
            skills.activate(manual_version, model.skill_evaluator)
            restored = skills.rollback(NAVIGATION)
            if restored["version_id"] != nav_base["version_id"]:
                raise RuntimeError("回滚未恢复原导航 Skill")

        _show({
            "mode": "offline-fixture", "navigation": nav_report, "manual_answer": manual_report,
            "navigation_followup": {"rework": updated["rework"], "status": run.status, "rollback_verified": True},
        })
    return 0


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="座舱 Critic Skill 反馈与演化")
    parser.add_argument("--db", type=Path, default=Path(".carbin.skills.sqlite3"), help="独立 Skill 数据库")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("demo", help="用独立临时库回放导航和车书评测")
    commands.add_parser("status", help="查看启用的版本")
    init = commands.add_parser("init", help="初始化内置 Skill")
    init.add_argument("task_type", choices=_BINDINGS)
    feedback = commands.add_parser("feedback", help="从已记录的导航 Critic 审查登记确认反馈")
    feedback.add_argument("--run-db", type=Path, required=True)
    feedback.add_argument("--task-id", required=True)
    feedback.add_argument("--round", type=int, default=0, choices=(0, 1))
    feedback.add_argument("--kind", required=True, choices=("missed_issue", "false_positive"))
    feedback.add_argument("--evidence", required=True)
    auto = commands.add_parser("auto", help="从经确认反馈生成候选")
    auto.add_argument("feedback_id")
    propose = commands.add_parser("propose", help="从完整 Skill artifact JSON 提交候选")
    propose.add_argument("task_type", choices=_BINDINGS)
    propose.add_argument("artifact", type=Path)
    for action in ("evaluate", "activate"):
        command = commands.add_parser(action, help="对照回放候选" if action == "evaluate" else "启用通过评测的候选")
        command.add_argument("version_id")
        command.add_argument("--backend", choices=("fake", "api"), default="fake")
    rollback = commands.add_parser("rollback", help="恢复上一启用版本")
    rollback.add_argument("task_type", choices=_BINDINGS)
    return parser.parse_args()


async def _run(args: argparse.Namespace) -> int:
    if args.action == "demo":
        return await _demo()
    with closing(SkillStore(args.db)) as store:
        if args.action == "init":
            binding = _BINDINGS[args.task_type]
            result = store.seed(binding, baseline(binding))
        elif args.action == "status":
            result = {kind: store.active(binding) for kind, binding in _BINDINGS.items()}
        elif args.action == "feedback":
            if not args.run_db.is_file() or args.run_db.samefile(args.db):
                raise ValueError("请选择已有的独立行程数据库")
            with closing(SqliteStore(args.run_db, memory_mode=True)) as trips:
                result = {"feedback_id": record_navigation_feedback(
                    store, trips, args.task_id, args.round, args.kind, args.evidence,
                )}
        elif args.action == "auto":
            result = store.auto(args.feedback_id, CRITIC_GUIDANCE)
        elif args.action == "propose":
            result = store.propose(_BINDINGS[args.task_type], json.loads(args.artifact.read_text(encoding="utf-8-sig")))
        elif args.action == "rollback":
            result = store.rollback(_BINDINGS[args.task_type])
        else:
            model = load_api_model(load_local_config())[0] if args.backend == "api" else FakeModel()
            if args.action == "evaluate":
                result = await evaluate(store, args.version_id, model)
                _show(result)
                return 0 if result["passed"] else 1
            result = store.activate(args.version_id, model.skill_evaluator)
        _show(result)
    return 0


def main() -> int:
    try:
        return asyncio.run(_run(_args()))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        print(f"Skill 操作失败：{str(error) or '请求超时'}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
