"""Cabin commands and explicit trip orchestration."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
import re
from typing import Any, Protocol
from uuid import uuid4

from ..adapters.amap import PlaceConfirmationRequired
from ..adapters.model_api import ModelAPIError
from ..adapters.sqlite_store import Run, StoreConflict
from ..agents.roles import CriticAgent, LeadAgent, ModelPort, SecurityAgent, WorkerAgent
from ..agents.runtime import OperationRunner, OperationStore, StepFailed
from ..agents.task_access import TaskAuthorization, WorkerAuthorizationRequest, WorkerTask
from ..agents.task_summary import TaskOutcome, TaskOutcomeView, TaskSummary
from ..agents.tools import ToolGateway
from ..agents.views import CriticReviewView, LeadView, SecurityReviewView
from ..skills.critic import NAVIGATION
from ..skills.evolution import SkillStore, validate_artifact
from .conversation import ConversationTurn
from .domain import Approval, Candidate, Command, Trip, VehicleAction, VEHICLE_WINDOW_LABELS
from .media import MediaCommands
from .tool_trace import ToolCallStore, trace_tool_call
from .vehicle import validate_vehicle_action


class TripStore(OperationStore, ToolCallStore, Protocol):
    def get_trip(self, trip_id: str | None = None) -> Trip | None: ...

    def save_trip(
        self, previous: Trip | None, trip: Trip, *, run_kind: str | None = None,
        timeout_seconds: float = 30, max_attempts: int = 40, intent: dict[str, Any] | None = None,
    ) -> Run | None: ...

    def get_run(self, task_id: str) -> Run | None: ...
    def latest_run(self, trip_id: str) -> Run | None: ...
    def get_run_skill(self, task_id: str, binding: str) -> dict | None: ...
    def bind_run_skill(self, task_id: str, binding: str, snapshot: dict) -> dict: ...

    def set_stage(self, task_id: str, node: str, state: dict[str, Any]) -> None: ...

    def finish_run(
        self, task_id: str, status: str, error: str | None = None, *, reason_code: str | None = None,
    ) -> None: ...

    def confirm_navigation(self, task_id: str, receipt: dict[str, Any]) -> None: ...


class RunSuperseded(RuntimeError):
    """The active trip changed while this run was in flight."""


class NavigationUnconfirmed(RuntimeError):
    """A navigation action may have taken effect."""


class TaskDenied(PermissionError):
    """Security denied a required task or write."""


class ReworkLimitReached(ValueError):
    """Critic requested another rework after the permitted round."""


@dataclass(frozen=True)
class Submission:
    message: str
    task_id: str | None = None
    vehicle_result: dict[str, Any] | None = None
    summary: TaskSummary | None = None
    media_choice: str | None = None
    dialogue_failed: bool = False


class CabinCommands:
    def __init__(
        self, store: TripStore, model: ModelPort, tools: ToolGateway, *,
        model_timeout: float = 5, run_timeout: float = 30, default_origin: str = "公司",
        media: MediaCommands | None = None,
    ) -> None:
        self.store = store
        self.lead = LeadAgent(model)
        self.tools = tools
        self.model_timeout = model_timeout
        self.run_timeout = run_timeout
        self.default_origin = default_origin
        self.media = media
        self._input_lock = asyncio.Lock()

    async def submit(
        self, text: str, media_choice: str | None = None, *, turn: ConversationTurn | None = None,
    ) -> Submission:
        async with self._input_lock:
            if turn is not None:
                turn.start()
                turn.media_choice = turn.media_choice or media_choice
                media_choice = turn.media_choice
            result = await self._dispatch(text, media_choice, turn)
            if turn is not None and not result.dialogue_failed:
                turn.finish(result.message)
            return result

    async def _dispatch(
        self, text: str, media_choice: str | None, turn: ConversationTurn | None,
    ) -> Submission:
        if media_choice is not None and self.media is not None:
            choice = await self.media.select(media_choice, text)
            if choice is not None:
                if turn is not None:
                    with turn.step("接续歌曲选择") as step:
                        step["message"] = choice.message.splitlines()[0]
                    turn.media_choice = choice.choice
                return Submission(choice.message, media_choice=choice.choice)
        trip = self.store.get_trip()
        with turn.step("识别意图") if turn is not None else nullcontext({}) as step:
            value = re.fullmatch(r"(?:调(?:到|成)\s*)?([+-]?\d{1,3})\s*(?:度|℃|°C)?(?:吧)?[。！!]?", text.strip())
            if turn is not None and turn.clarification == "climate_temperature" and value is not None:
                action = VehicleAction("vehicle_set_climate", {"temperature_c": int(value[1])})
                command = Command("vehicle_control", vehicle_actions=(action,))
            else:
                command = await asyncio.wait_for(
                    self.lead.interpret(text, LeadView.from_trip(trip)), timeout=self.model_timeout
                )
            step["output"] = {"intent": command.kind}

        if command.kind == "chat":
            return await self._reply_chat(text, turn)
        if command.kind == "clarify" and command.clarification == "climate_temperature":
            if turn is not None:
                if self.media is not None:
                    self.media.discard(media_choice)
                turn.media_choice = None
                turn.clarification = command.clarification
            return Submission("想把空调调到多少度？")

        if command.kind == "media_play_song" and command.song is not None:
            if self.media is None:
                return Submission("当前座舱入口尚未连接网易云音乐。")
            reply = await self.media.play(command.song, media_choice)
            if turn is not None:
                turn.media_choice = reply.choice
                if reply.choice is not None:
                    turn.clarification = None
            return Submission(reply.message, media_choice=reply.choice)

        if command.kind == "vehicle_control":
            result = await self._apply_vehicle(command)
            if turn is not None and any("temperature_c" in action.arguments for action in command.vehicle_actions):
                turn.clarification = None
            return result
        if command.kind == "vehicle_status":
            return await self._get_vehicle(command.vehicle_field)

        if command.kind == "start":
            origin = command.origin or (trip.completed[-1] if trip and trip.completed else self.default_origin)
            if trip and trip.status in {"active", "cancelling"}:
                latest = self.store.latest_run(trip.trip_id)
                if not (
                    trip.status == "active" and trip.applied_revision is None
                    and latest and latest.revision == trip.revision and latest.status == "failed"
                ):
                    raise ValueError("已有进行中的行程，请先改线或取消")
                updated = replace(Trip.start(trip.trip_id, origin, command.stops), revision=trip.revision + 1)
            else:
                updated = Trip.start(uuid4().hex, origin, command.stops)
            run = self.store.save_trip(
                trip, updated, run_kind="route", timeout_seconds=self.run_timeout,
                intent={"kind": command.kind, "origin": command.origin, "stops": list(command.stops)},
            )
            assert run is not None
            return Submission("已收到，正在规划路线", run.task_id)

        if command.kind == "weather":
            return await self.weather(command.stop, trip)

        if command.kind == "status":
            return Submission(format_trip(self.store.get_trip()))

        if command.kind == "unknown":
            return Submission("可以和我聊聊天，也可以告诉我你想去哪、想听哪首歌，或怎么调整空调和车窗。")
        if trip is None:
            raise ValueError("当前没有行程")

        # Route acknowledgement can arrive while the intent adapter is running.
        previous = self.store.get_trip()
        if previous is None or (
            previous.trip_id, previous.revision, previous.completed
        ) != (trip.trip_id, trip.revision, trip.completed):
            raise StoreConflict("行程已变化，请重新确认指令")

        if command.kind == "replace_stop":
            updated = previous.replace_stop(command.old_stop or "", command.new_stop or "")
            run = self.store.save_trip(
                previous, updated, run_kind="route", timeout_seconds=self.run_timeout,
                intent={"kind": command.kind, "old_stop": command.old_stop, "new_stop": command.new_stop},
            )
            assert run is not None
            return Submission("已收到，正在重新规划", run.task_id)
        if command.kind == "cancel":
            updated = previous.request_cancel()
            run = self.store.save_trip(
                previous, updated, run_kind="cancel", timeout_seconds=self.run_timeout,
                intent={"kind": command.kind},
            )
            assert run is not None
            return Submission("已收到，正在取消导航", run.task_id)
        if command.kind == "arrive":
            updated = previous.arrive(command.stop or "")
            self.store.save_trip(previous, updated)
            return Submission(format_trip(updated))
        raise ValueError(f"未知指令类型 {command.kind}")

    async def weather(self, stop: str | None, trip: Trip | None) -> Submission:
        region = stop or (trip.completed[-1] if trip and trip.completed else None)
        region = region or (trip.origin if trip else "当前位置")
        weather = await self._read_tool("weather", {"region": region})
        return Submission(f"{weather['region']}天气：{weather['summary']}，{weather['temperature_c']}°C")

    async def _reply_chat(self, text: str, turn: ConversationTurn | None) -> Submission:
        try:
            with turn.step("生成闲聊回复") if turn is not None else nullcontext({}) as step:
                history = turn.history() if turn is not None else []
                reply = await asyncio.wait_for(self.lead.reply_chat(text, history), timeout=self.model_timeout)
                step["message"] = reply[:100]
        except (TimeoutError, ConnectionError, ModelAPIError):
            return Submission("刚才没能生成回复，可以再试一次。", dialogue_failed=True)
        return Submission(reply)

    async def _read_tool(self, tool: str, arguments: dict) -> dict:
        with trace_tool_call(self.store, "local", "Lead", tool) as returned:
            return returned(await asyncio.wait_for(self.tools.read("lead", tool, arguments), timeout=5))

    async def _apply_vehicle(self, command: Command, *, expected_revision: int | None = None) -> Submission:
        actions = command.vehicle_actions
        if not actions:
            raise ValueError("请指定需要调整的空调或车窗设置")
        requested = [validate_vehicle_action(action.tool, action.arguments) for action in actions]

        receipts = []
        reason = reason_code = None
        write_options = {} if expected_revision is None else {"expected_revision": expected_revision}
        try:
            for action in actions:
                receipt = await asyncio.wait_for(
                    self.tools.write_vehicle("runtime", action.tool, action.arguments, uuid4().hex, **write_options),
                    timeout=5,
                )
                receipts.append(receipt)
        except (TimeoutError, ConnectionError) as error:
            reason = str(error) or "未收到车控回执"
            reason_code = "vehicle_receipt_unconfirmed"
        except (ValueError, StoreConflict) as error:
            if not receipts:
                raise
            reason = str(error) or "车控操作被拒绝"
            reason_code = "vehicle_action_rejected"

        completed = []
        for receipt, updates in zip(receipts, requested):
            for field in updates:
                section, key = field.split(".", 1)
                completed.append(_vehicle_setting(field, receipt["state"][section][key], confirmed=True))
        pending = tuple(
            _vehicle_setting(field, value, confirmed=False)
            for updates in requested[len(receipts):]
            for field, value in updates.items()
        )
        outcome: TaskOutcome = "success"
        if pending:
            outcome = "partial" if receipts else "pending"
        summary = self.lead.summarize(TaskOutcomeView(
            outcome, "车控", tuple(completed), pending, reason=reason, reason_code=reason_code,
        ))
        changes = [change for receipt in receipts for change in receipt["changes"]]
        vehicle_result = (
            {"state": receipts[-1]["state"], "changes": changes, "receipts": receipts} if receipts else None
        )
        return Submission(
            summary.message, vehicle_result=vehicle_result, summary=summary,
        )

    async def _get_vehicle(self, field: str | None) -> Submission:
        state = await self._read_tool("vehicle_get_state", {})
        climate = state["climate"]
        power = "开启" if climate["on"] else "关闭"
        climate_text = f"空调已{power}，目标温度为 {climate['temperature_c']}°C"
        if field in VEHICLE_WINDOW_LABELS:
            message = f"{VEHICLE_WINDOW_LABELS[field]}开度为 {state['windows'][field]}%"
        elif field == "climate":
            message = climate_text
        else:
            windows = "、".join(f"{label} {state['windows'][key]}%" for key, label in VEHICLE_WINDOW_LABELS.items())
            message = "车窗开度为 " + windows
            if field is None:
                message = climate_text + "。" + message
        return Submission(message + "。", vehicle_result={"state": state, "changes": []})


def _vehicle_setting(field: str, value: bool | int, *, confirmed: bool) -> str:
    if field == "climate.on":
        verb = "开启" if value else "关闭"
        return f"空调已{verb}" if confirmed else f"{verb}空调"
    verb = "已设为" if confirmed else "设为"
    if field == "climate.temperature_c":
        return f"空调目标温度{verb} {value}°C"
    window = field.removeprefix("windows.")
    return f"{VEHICLE_WINDOW_LABELS[window]}开度{verb} {value}%"


def format_trip(trip: Trip | None) -> str:
    if trip is None:
        return "当前没有行程"
    status = {
        "active": "进行中",
        "cancelling": "等待取消确认",
        "cancelled": "已取消",
        "completed": "已到达",
    }[trip.status]
    desired = " → ".join(trip.stops)
    completed = " → ".join(trip.completed) or "暂无"
    applied = " → ".join(trip.applied_stops) or "暂无"
    return (
        f"行程 v{trip.revision} · {status} · 从{trip.origin}出发 · 计划 {desired}"
        f" · 导航确认 {applied} · 已到 {completed}"
    )


class TripWorkflow:
    def __init__(
        self, store: TripStore, model: ModelPort, tools: ToolGateway, *,
        model_timeout: float = 5, map_timeout: float | None = None, skills: SkillStore | None = None,
    ) -> None:
        self.store = store
        self.lead = LeadAgent(model)
        self.security = SecurityAgent(model)
        self.critic = CriticAgent(model)
        self.worker = WorkerAgent()
        self.tools = tools
        self.skills = skills
        self.model_timeout = model_timeout
        self.map_timeout = map_timeout
        self.operations = OperationRunner(store)
        self._active: set[str] = set()

    async def execute(self, task_id: str) -> Run:
        run = self.store.get_run(task_id)
        if run is None:
            raise ValueError(f"找不到运行 {task_id}")
        if run.status in {"completed", "failed", "superseded", "cancelled"}:
            return run
        if task_id in self._active:
            raise RuntimeError(f"运行 {task_id} 正在推进")
        self._active.add(task_id)
        try:
            await self._drive(run)
        except RunSuperseded as error:
            self.store.finish_run(task_id, "superseded", str(error))
        except StoreConflict as error:
            trip = self.store.get_trip(run.trip_id)
            status = "superseded" if trip is None or trip.revision != run.revision else "failed"
            self.store.finish_run(task_id, status, str(error))
        except NavigationUnconfirmed as error:
            self.store.finish_run(task_id, "needs_reconciliation", str(error))
        except PlaceConfirmationRequired as error:
            self.store.finish_run(task_id, "failed", str(error), reason_code="place_confirmation_required")
        except TaskDenied as error:
            self.store.finish_run(task_id, "failed", str(error), reason_code="security_denied")
        except ReworkLimitReached as error:
            self.store.finish_run(task_id, "failed", str(error), reason_code="rework_limit")
        except Exception as error:
            self.store.finish_run(task_id, "failed", str(error) or type(error).__name__)
        finally:
            self._active.remove(task_id)
        result = self.store.get_run(task_id)
        assert result is not None
        return result

    def _current(self, run: Run) -> Trip:
        trip = self.store.get_trip(run.trip_id)
        if trip is None or trip.revision != run.revision:
            raise RunSuperseded("行程已更新，旧版本停止推进")
        return trip

    async def _drive(self, run: Run) -> None:
        trip = self._current(run)
        operation_id = f"{run.task_id}:navigation"
        if await self._recover_navigation(run, operation_id):
            return

        if run.kind == "route":
            candidate, approvals = await self._plan_route(run, trip)
        else:
            candidate = Candidate(trip.trip_id, trip.revision, (), {})
            approvals = await self._review(run, trip, candidate, round_index=0)

        trip = self._current(run)
        security, critic = approvals
        if not security.allowed:
            raise TaskDenied(self._rejection_reason(approvals))
        if not critic.allowed:
            raise ValueError(self._rejection_reason(approvals))
        self.store.set_stage(run.task_id, "submitting", {"operation_id": operation_id})
        try:
            receipt = await self.operations.run(
                run,
                "navigation",
                "navigation",
                lambda: self.tools.commit(
                    "runtime", trip, candidate, approvals, operation_id, run.kind
                ),
                retry_transient=False,
            )
        except (TimeoutError, ConnectionError) as error:
            if await self._recover_navigation(run, operation_id):
                return
            raise NavigationUnconfirmed("导航提交尚待核对") from error
        self.store.confirm_navigation(run.task_id, receipt)

    async def _recover_navigation(self, run: Run, operation_id: str) -> bool:
        step = self.store.get_step(run.task_id, "navigation")
        if step is None:
            return False
        try:
            receipt = step.result if step.status == "completed" else await asyncio.wait_for(
                self.tools.lookup_navigation(operation_id), timeout=5
            )
        except (TimeoutError, ConnectionError) as error:
            raise NavigationUnconfirmed("导航结果尚待核对") from error
        if receipt is None:
            return False
        if step.status != "completed":
            self.store.complete_step(run.task_id, "navigation", step.attempt, receipt, recovered=True)
        self.store.confirm_navigation(run.task_id, receipt)
        return True

    async def _plan_route(self, run: Run, trip: Trip) -> tuple[Candidate, tuple[Approval, ...]]:
        self.store.set_stage(run.task_id, "planning", {"revision": trip.revision})
        lead_view = LeadView.from_trip(trip)
        assert lead_view is not None

        async def plan() -> dict[str, Any]:
            return {"tools": list(await self.lead.plan(lead_view))}

        plan_result = await self.operations.run(
            run, "lead:plan", "model", plan, call_timeout=self.model_timeout
        )
        names = tuple(dict.fromkeys(plan_result["tools"]))
        if "map" not in names:
            raise ValueError("路线规划需要地图证据")
        if not self.tools.has_reader("traffic"):
            names = tuple(name for name in names if name != "traffic")

        trip = self._current(run)
        evidence = await self._workers(run, trip, names, round_index=0)
        candidate = Candidate(trip.trip_id, trip.revision, tuple(evidence["map"]["stops"]), evidence)
        approvals = await self._review(run, self._current(run), candidate, round_index=0)
        security, critic = approvals
        if security.allowed and not critic.allowed and critic.rework:
            requested = tuple(dict.fromkeys(critic.rework))
            if not set(requested).issubset(names):
                raise ValueError("返工请求引用了未登记的分支")
            trip = self._current(run)
            replacements = await self._workers(run, trip, requested, round_index=1)
            evidence = {name: value for name, value in evidence.items() if name not in requested}
            evidence.update(replacements)
            candidate = Candidate(
                trip.trip_id, trip.revision, tuple(evidence["map"]["stops"]), evidence
            )
            approvals = await self._review(run, self._current(run), candidate, round_index=1)
            security, critic = approvals
            if (
                security.allowed and not critic.allowed and critic.rework
                and set(critic.rework).issubset(names)
            ):
                self._current(run)
                raise ReworkLimitReached(self._rejection_reason(approvals))
        return candidate, approvals

    async def _workers(
        self, run: Run, trip: Trip, names: tuple[str, ...], *, round_index: int
    ) -> dict[str, Any]:
        self.store.set_stage(
            run.task_id, "executing", {"revision": trip.revision, "workers": names, "round": round_index}
        )
        origin = trip.completed[-1] if trip.completed else trip.origin
        evidence = {}
        authorized: list[tuple[WorkerTask, TaskAuthorization]] = []

        def worker_access(task: WorkerTask, authorization: TaskAuthorization):
            return self.tools.worker_access(
                task, authorization, current_trip=lambda: self._current(run), deadline_at=run.deadline_at,
            )

        for name in names:
            task = WorkerTask(
                task_id=run.task_id,
                step_id=f"worker:{round_index}:{name}",
                agent_id=f"worker:{run.task_id}:{round_index}:{name}",
                trip_id=trip.trip_id,
                revision=trip.revision,
                tool=name,
                origin=origin,
                stops=trip.remaining,
                round_index=round_index,
            )
            authorization_step = f"security:authorize:{round_index}:{name}"
            authorization = await self._authorize_worker(run, task, authorization_step)
            self._current(run)
            if not authorization.allowed:
                if name != "traffic":
                    raise TaskDenied(authorization.reason or "Worker 任务未获授权")
                continue

            previous = self.store.get_step(run.task_id, task.step_id)
            with worker_access(task, authorization):
                # Validate the scope before dispatch and reuse evidence without repeating its tool call.
                if previous is not None and previous.status == "completed":
                    assert previous.result is not None
                    evidence[name] = previous.result
                else:
                    authorized.append((task, authorization))

        async def read(task: WorkerTask, authorization: TaskAuthorization) -> dict[str, Any]:
            async def execute() -> dict[str, Any]:
                with worker_access(task, authorization) as reader:
                    return await self.worker.execute(task, reader)

            return await self.operations.run(
                run, task.step_id, "tool", execute,
                call_timeout=self.map_timeout if task.tool == "map" else None,
            )

        results = await asyncio.gather(*(read(task, grant) for task, grant in authorized), return_exceptions=True)
        for (task, _), result in zip(authorized, results, strict=True):
            if isinstance(result, (TimeoutError, ConnectionError, StepFailed)) and task.tool != "map":
                continue
            if isinstance(result, BaseException):
                raise result
            evidence[task.tool] = result
        return evidence

    async def _authorize_worker(self, run: Run, task: WorkerTask, step_id: str) -> TaskAuthorization:
        request = WorkerAuthorizationRequest.from_task(task)

        async def decide() -> dict[str, Any]:
            return self.security.authorize(request).to_dict()

        result = await self.operations.run(run, step_id, "authorization", decide)
        authorization = TaskAuthorization.from_dict(result)
        if authorization.task_digest != task.digest:
            raise PermissionError("任务授权与当前 Worker 请求不匹配")
        return authorization

    async def _review(
        self, run: Run, trip: Trip, candidate: Candidate, *, round_index: int
    ) -> tuple[Approval, Approval]:
        self.store.set_stage(
            run.task_id,
            "reviewing",
            {"revision": trip.revision, "candidate": candidate.digest, "round": round_index},
        )

        security_view = SecurityReviewView.from_candidate(trip, candidate)
        critic_view = CriticReviewView.from_candidate(trip, candidate)
        pin = self._critic_skill(run) if run.kind == "route" else {}
        skill_details = {
            "name": pin["artifact"]["name"], "binding": NAVIGATION.key, "version_id": pin["version_id"],
            "content_sha256": pin["artifact"]["content_sha256"], "evaluator": pin["evaluator"],
        } if pin else None

        async def security_review() -> dict[str, Any]:
            return (await self.security.review(security_view)).to_dict()

        async def critic_review() -> dict[str, Any]:
            if not pin:
                return (await self.critic.review(critic_view)).to_dict()
            skill = validate_artifact(pin["artifact"])
            result = (await self.critic.review(critic_view, skill)).to_dict()
            return result | {
                "skill": skill_details,
                "review_input": asdict(critic_view),
            }

        async def review(role: str, decide: Callable[[], Awaitable[dict[str, Any]]]) -> Approval:
            result = await self.operations.run(
                run, f"{role}:{round_index}", "model", decide, call_timeout=self.model_timeout,
                skill=skill_details if role == "critic" else None,
            )
            approval = Approval.from_dict(result)
            if (
                approval.role, approval.trip_id, approval.revision, approval.candidate_digest
            ) != (role, trip.trip_id, trip.revision, candidate.digest):
                raise ValueError(f"{role} 的审查结果和候选路线不匹配")
            return approval

        security, critic = await asyncio.gather(
            review("security", security_review), review("critic", critic_review), return_exceptions=True
        )
        for result in (security, critic):
            if isinstance(result, BaseException):
                raise result
        return security, critic

    def _critic_skill(self, run: Run) -> dict:
        pin = self.store.get_run_skill(run.task_id, NAVIGATION.key)
        if pin is None:
            pin = {}
            if self.skills is not None and self.store.get_step(run.task_id, "critic:0") is None:
                evaluator = self.critic.skill_evaluator
                if evaluator is None:
                    raise ValueError("当前模型适配器缺少 Critic Skill 评测标识")
                version = self.skills.active_for(NAVIGATION, evaluator)
                pin = {"version_id": version["version_id"], "artifact": version["artifact"], "evaluator": evaluator}
            pin = self.store.bind_run_skill(run.task_id, NAVIGATION.key, pin)
        if pin and pin["evaluator"] != self.critic.skill_evaluator:
            raise ValueError("恢复任务需要原 Critic 模型配置")
        return pin

    @staticmethod
    def _rejection_reason(approvals: tuple[Approval, ...]) -> str:
        return "；".join(
            f"{approval.role}：{approval.reason or '未通过'}"
            for approval in approvals
            if not approval.allowed
        )
