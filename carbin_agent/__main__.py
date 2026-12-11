"""Text interface and a repeatable recovery demonstration."""

import argparse
import asyncio
from contextlib import closing, nullcontext
import json
import os
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from uuid import uuid4

from .adapters.sqlite_store import SqliteStore
from .adapters.memory_store import MemoryStore
from .agents.experiment import ExperimentConfig
from .agents.roles import FakeModel, LeadAgent, ModelPort
from .agents.tools import MapProvider
from .bootstrap import build, build_memory
from .cabin.conversation import ConversationTurn
from .cabin.knowledge import KnowledgeSearch
from .cabin.demo_replay import replay_home_trip, run_demo
from .cabin.navigation_summary import describe_run
from .cabin.workflow import CabinCommands, TripWorkflow
from .config import load_amap_provider, load_api_model, load_knowledge_search, load_local_config, navigation_origin
from .skills.critic import NAVIGATION, baseline
from .skills.evolution import SkillStore


HELP = """座舱模拟指令
  /start 公司 超市 家       开始行程，最后一个地点是终点
  /weather [区域]          查询模拟天气
  /replace 超市 商场        更换尚未到达的站点
  /arrive 商场             发送模拟到站事件
  /status                  查看期望路线和导航确认路线
  /cancel                  取消行程
  /resume                  恢复未结束运行
  /trace                   查看最近一次运行的事件
  /vehicle                 查询空调和车窗状态
  /climate 22              设置空调目标温度，on/off 控制开关
  /window front_right 50   设置右前车窗开度百分比
  /quit                    等待当前运行结束后退出
也可以输入“从公司出发，先去超市再回家”“等会儿下雨吗”或“把超市换成商场，最后还是回家”。
“导航到地点”会从当前模拟位置开始规划。
"""


async def interactive(store: SqliteStore, commands: CabinCommands, workflow: TripWorkflow) -> None:
    tasks: dict[str, asyncio.Task[None]] = {}
    last_task_id: str | None = None
    conversation_id = uuid4().hex

    async def execute(task_id: str) -> None:
        try:
            print(describe_run(await workflow.execute(task_id), store))
        except Exception as error:
            print(f"运行错误：{error}")
        finally:
            tasks.pop(task_id, None)

    def schedule(task_id: str) -> None:
        nonlocal last_task_id
        last_task_id = task_id
        if task_id not in tasks:
            tasks[task_id] = asyncio.create_task(execute(task_id))

    print(HELP.rstrip())
    try:
        while True:
            text = (await asyncio.to_thread(input, "> ")).strip()
            if text == "/quit":
                break
            if text == "/help":
                print(HELP.rstrip())
            elif text == "/resume":
                for run in store.pending_runs():
                    schedule(run.task_id)
            elif text == "/trace":
                if last_task_id is None:
                    print("本次会话还没有运行")
                    continue
                for event in store.get_events(last_task_id):
                    print(f"{event['seq']:>2} {event['node']} {event['kind']} {event['detail']}")
            elif text:
                try:
                    submission = await commands.submit(text, turn=ConversationTurn(store, conversation_id, text))
                    print(submission.message)
                    if submission.task_id is not None:
                        schedule(submission.task_id)
                except (ValueError, RuntimeError, TimeoutError, ConnectionError) as error:
                    print(f"指令未完成：{str(error) or '请求超时'}")
    except EOFError:
        pass
    finally:
        await asyncio.gather(*tasks.values())


async def run_cli(args: argparse.Namespace) -> int:
    memory_mode = getattr(args, "memory", False) or getattr(args, "web", False)
    if args.demo:
        if args.db is None:
            with TemporaryDirectory(prefix="carbin-demo-") as directory:
                await run_demo(Path(directory) / "demo.sqlite3")
        else:
            await run_demo(args.db)
        return 0

    web_demo = getattr(args, "web_demo", False)
    if web_demo or getattr(args, "replay", False):
        with TemporaryDirectory(prefix="carbin-scene-") as directory:
            database = Path(directory) / "home-trip.sqlite3"
            if web_demo:
                from .web.server import run_web

                await run_web(
                    database, FakeModel(), backend="fake", model_timeout=5, run_timeout=30,
                    port=args.port, demo_mode=True,
                )
            else:
                experiment = load_local_config().experiment or ExperimentConfig()
                replay_skills = Path(directory) / "skills.sqlite3"
                if source := getattr(args, "skill_db", None):
                    uri = source.resolve(strict=True).as_uri() + "?mode=ro"
                    with closing(sqlite3.connect(uri, uri=True)) as original, closing(sqlite3.connect(replay_skills)) as copy:
                        original.backup(copy)
                model = FakeModel()
                with closing(SqliteStore(database)) as store, closing(SkillStore(replay_skills)) as skills:
                    skills.seed(NAVIGATION, baseline(NAVIGATION))
                    commands, workflow = build(store, model, skills=skills, experiment=experiment)
                    snapshot = commands.navigation_experiment()
                    print("实验组 " + json.dumps(snapshot["settings"], ensure_ascii=False))
                    if pin := snapshot["critic_skill"]:
                        print(f"Skill {pin['artifact']['content_sha256']} · {pin['evaluator']}")
                    print("下班回家 · 首轮")
                    await replay_home_trip(store, commands, workflow)
                    store.reset_simulation()
                    print("下班回家 · 重置后再跑")
                    await replay_home_trip(store, commands, workflow)
                    print("组合回放验证通过")
        return 0

    config = load_local_config()
    backend = args.backend or config.backend
    if backend == "api" or args.check_model:
        model, model_timeout = load_api_model(config)
        run_timeout = max(30.0, 6 * model_timeout + 15)
    else:
        model, model_timeout, run_timeout = FakeModel(), 5.0, 30.0

    if args.check_model:
        batch, _ = await asyncio.wait_for(
            LeadAgent(model).understand("查询当前行程状态", None), timeout=model_timeout,
        )
        if len(batch.intents) != 1 or batch.intents[0].action != "navigation.get_status" or (
            batch.intents[0].actionability != "ready"
        ):
            raise RuntimeError("模型 API 已响应，返回的指令类型与状态查询不符")
        print("模型 API 连接成功，已验证结构化指令响应")
        return 0

    database = args.db or (Path(".carbin.memory.sqlite3") if memory_mode else config.db)
    map_provider = load_amap_provider(config)
    knowledge = load_knowledge_search(config) if backend == "api" else None
    default_origin = navigation_origin(config)
    experiment = config.experiment or (ExperimentConfig() if memory_mode else None)
    skill_path = getattr(args, "skill_db", None)
    if skill_path is None and experiment is not None and experiment.critic:
        skill_path = Path(".carbin.skills.sqlite3")
    if skill_path is not None and (skill_path.resolve() == database.resolve() or (
        skill_path.exists() and database.exists() and skill_path.samefile(database)
    )):
        raise ValueError("Skill 数据库需要与行程数据库分开")
    with closing(SkillStore(skill_path)) if skill_path is not None else nullcontext() as skills:
        if skills is not None:
            skills.seed(NAVIGATION, baseline(NAVIGATION))
            if experiment is None:
                skills.active_for(NAVIGATION, model.skill_evaluator)
        run = run_memory if memory_mode else _run_cabin
        return await run(args, database, model, backend, model_timeout, run_timeout, map_provider,
                         default_origin, skills, experiment, knowledge)


async def _run_cabin(
    args: argparse.Namespace, database: Path, model: ModelPort, backend: str,
    model_timeout: float, run_timeout: float, map_provider: MapProvider | None,
    default_origin: str, skills: SkillStore | None, experiment: ExperimentConfig | None = None,
    knowledge: KnowledgeSearch | None = None,
) -> int:
    with closing(SqliteStore(database)) as store:
        commands, workflow = build(
            store, model, model_timeout=model_timeout, run_timeout=run_timeout,
            map_provider=map_provider, default_origin=default_origin, skills=skills, experiment=experiment, knowledge=knowledge,
        )
        if args.command:
            submission = await commands.submit(args.command)
            print(submission.message)
            if submission.task_id is not None:
                run = await workflow.execute(submission.task_id)
                print(describe_run(run, store))
                return 0 if run.status == "completed" else 1
        elif args.resume:
            pending = store.pending_runs()
            if not pending:
                print("没有待恢复运行")
            succeeded = True
            for item in pending:
                run = await workflow.execute(item.task_id)
                print(describe_run(run, store))
                succeeded &= run.status in {"completed", "superseded"}
            return 0 if succeeded else 1
        else:
            await interactive(store, commands, workflow)
    return 0


async def run_memory(
    args: argparse.Namespace, database: Path, model: ModelPort, backend: str,
    model_timeout: float, run_timeout: float, map_provider: MapProvider | None,
    default_origin: str, skills: SkillStore | None, experiment: ExperimentConfig | None = None,
    knowledge: KnowledgeSearch | None = None,
) -> int:
    if args.web:
        from .web.server import run_web

        key = os.environ.get("CARBIN_MEMORY_DRIVER_KEY") if args.memory_driver else None
        if args.memory_driver and (not key or not 12 <= len(key) <= 512):
            raise ValueError("Web 司机模式需要设置 12 到 512 字符的 CARBIN_MEMORY_DRIVER_KEY")
        await run_web(
            database, model, backend=backend, model_timeout=model_timeout, run_timeout=run_timeout, port=args.port,
            map_provider=map_provider, default_origin=default_origin, skills=skills,
            memory_mode=True, memory_driver=args.memory_driver, memory_key=key, experiment=experiment, knowledge=knowledge,
        )
        return 0

    with closing(MemoryStore(database)) as store:
        manager = build_memory(
            store, model, model_timeout=model_timeout, run_timeout=run_timeout,
            map_provider=map_provider, default_origin=default_origin, skills=skills, experiment=experiment, knowledge=knowledge,
        )
        session, _ = store.open_session(args.memory_driver)
        background: set[asyncio.Task] = set()

        def schedule(owner, task_id, run_id, turn_id=None):
            task = asyncio.create_task(manager.drive(owner, task_id, run_id, turn_id))
            background.add(task)
            return task

        async def perform(text: str) -> None:
            for owner, task_id in store.expire_tasks():
                run = store.stop_navigation(owner, task_id, expired=True, timeout_seconds=manager.commands.run_timeout)
                if run:
                    schedule(owner, task_id, run.task_id)
            reply = await manager.submit(session, text)
            if "memory_export" in reply:
                print(json.dumps(reply["memory_export"], ensure_ascii=False, indent=2))
            else:
                print(reply["message"])
            if reply["task_id"]:
                task = schedule(session, reply["memory_task_id"], reply["task_id"], reply["turn_id"])
                if args.command or args.resume:
                    await task
                    run = store.get_run(reply["task_id"])
                    if run is not None:
                        print(describe_run(run, store))

        if args.command or args.resume:
            try:
                await perform(args.command or "/resume")
            finally:
                await asyncio.gather(*background)
            return 0

        print("座舱记忆演示。/tasks 查看任务，/continue 确认续程，/resume 恢复，/quit 退出。")
        try:
            while True:
                text = (await asyncio.to_thread(input, "> ")).strip()
                if text == "/quit":
                    break
                if text:
                    try:
                        await perform(text)
                    except (ValueError, RuntimeError, TimeoutError) as error:
                        print(f"指令未完成：{error}")
                finished = {task for task in background if task.done()}
                for task in finished:
                    if not task.cancelled() and task.exception():
                        print(f"运行错误：{task.exception()}")
                background.difference_update(finished)
        except EOFError:
            pass
        finally:
            await asyncio.gather(*background)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="智能座舱 Agent 模拟运行")
    parser.add_argument("--db", type=Path, help="SQLite 数据库路径")
    parser.add_argument("--skill-db", type=Path, help="指定独立的 Critic Skill 数据库")
    parser.add_argument("--backend", choices=("fake", "api"), help="覆盖本地配置中的模型后端")
    parser.add_argument("--port", type=int, default=8765, help="本地 Web 端口，默认 8765")
    parser.add_argument("--memory", action="store_true", help="进入记忆 CLI；Web 默认支持记忆")
    parser.add_argument("--memory-driver", help="本地模拟司机档案名称，用于跨会话恢复")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--demo", action="store_true", help="回放改线和导航恢复场景")
    modes.add_argument("--command", help="执行一条指令后退出")
    modes.add_argument("--resume", action="store_true", help="恢复持久化的未结束运行")
    modes.add_argument("--check-model", action="store_true", help="发送一条模型 API 测试请求")
    modes.add_argument("--web", action="store_true", help="启动本地座舱 Web 界面")
    modes.add_argument("--web-demo", action="store_true", help="用独立临时数据库启动可重置的座舱演示")
    modes.add_argument("--replay", action="store_true", help="验证组合行程及重置后的重复回放")
    args = parser.parse_args()
    if args.memory_driver is not None and (not (args.web or args.memory) or not 1 <= len(args.memory_driver.strip()) <= 64):
        parser.error("--memory-driver 需要 --web 或 --memory，以及 1 到 64 字符的司机名称")
    if args.memory_driver:
        args.memory_driver = args.memory_driver.strip()
    if args.memory and (args.demo or args.web_demo or args.replay or args.check_model):
        parser.error("--memory 可与 --web、--command 或 --resume 一起使用")
    if args.demo and args.backend == "api":
        parser.error("--demo 使用离线模型，请用 --backend api 启动交互或单次命令")
    if args.check_model and args.backend == "fake":
        parser.error("--check-model 使用 API 后端")
    if (args.web_demo or args.replay) and (args.backend == "api" or args.db is not None):
        parser.error("--web-demo 和 --replay 使用离线模型与独立临时数据库")
    if args.skill_db is not None and (args.demo or args.web_demo or args.check_model):
        parser.error("--skill-db 适用于普通 Web、CLI、行程恢复及 --replay")
    try:
        return asyncio.run(run_cli(args))
    except (ValueError, RuntimeError, OSError, sqlite3.Error) as error:
        print(f"运行错误：{str(error) or '请求超时'}")
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
