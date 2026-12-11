"""Cabin commands and explicit trip orchestration."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from typing import Any, Protocol
from uuid import uuid4

from ..adapters.amap import PlaceConfirmationRequired
from ..adapters.model_api import ModelAPIError
from ..adapters.sqlite_store import Run, StoreConflict
from ..agents.experiment import ExperimentConfig
from ..agents.roles import LeadAgent, ModelPort
from ..agents.runtime import OperationRunner, OperationStore, StepFailed
from ..agents.task_access import TaskAuthorization, WorkerAuthorizationRequest, WorkerTask, authorize_navigation_read
from ..agents.task_summary import TaskOutcome, TaskOutcomeView, TaskSummary
from ..agents.tools import ToolGateway
from ..agents.views import CriticReviewView, LeadView, SecurityReviewView
from ..skills.critic import NAVIGATION, baseline
from ..skills.evolution import SkillStore, validate_artifact
from .conversation import ConversationTurn
from .domain import Approval, Candidate, Command, Trip, VehicleAction, VEHICLE_WINDOW_LABELS
from .intent import Intent, IntentBatch, IntentContext
from .intent_compat import guard_batch, pending_song_answer, pending_temperature_answer, to_command
from .intent_workers import IntentOutcome, run_intent_workers
from .knowledge import KnowledgeSearch, KnowledgeSearchError, KnowledgeSource
from .media import MediaCommands
from .tool_trace import ToolCallStore
from .tool_workflow import ToolExecution
from .vehicle import MAX_TEMPERATURE_C, MIN_TEMPERATURE_C, validate_vehicle_action


class TripStore(OperationStore, ToolCallStore, Protocol):
    def get_trip(self, trip_id: str | None = None) -> Trip | None: ...

    def save_trip(
        self, previous: Trip | None, trip: Trip, *, run_kind: str | None = None,
        timeout_seconds: float = 30, max_attempts: int = 40, intent: dict[str, Any] | None = None,
        experiment: dict | None = None,
    ) -> Run | None: ...

    def get_run(self, task_id: str) -> Run | None: ...
    def latest_run(self, trip_id: str) -> Run | None: ...
    def get_run_skill(self, task_id: str, binding: str) -> dict | None: ...
    def get_run_experiment(self, task_id: str) -> dict | None: ...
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
    intent_batch: IntentBatch | None = None
    knowledge_sources: tuple[KnowledgeSource, ...] = ()
    action_status: str = "completed"
    worker_results: tuple[dict, ...] = ()
    memory_task_id: str | None = None


class CabinCommands:
    def __init__(
        self, store: TripStore, model: ModelPort, tools: ToolGateway, *,
        model_timeout: float = 5, run_timeout: float = 30, default_origin: str = "公司",
        media: MediaCommands | None = None, experiment: ExperimentConfig | None = None,
        skills: SkillStore | None = None, knowledge: KnowledgeSearch | None = None,
    ) -> None:
        self.store = store
        self.lead = LeadAgent(model)
        self.tools = tools
        self.execution = ToolExecution(model, tools, experiment)
        self.model_timeout = model_timeout
        self.run_timeout = run_timeout
        self.default_origin = default_origin
        self.media = media
        self.experiment = experiment
        self.skills = skills
        self.knowledge = knowledge
        self.skill_evaluator = getattr(model, "skill_evaluator", None)
        self._input_lock = asyncio.Lock()

    def navigation_experiment(self) -> dict | None:
        config = self.experiment
        if config is None:
            return None
        pin = None
        if config.critic:
            if self.skill_evaluator is None:
                raise ValueError("当前模型适配器缺少 Critic Skill 评测标识")
            if config.skill_mode == "evolving":
                if self.skills is None:
                    raise ValueError("evolving 模式需要 Skill 数据库")
                version = self.skills.active_for(NAVIGATION, self.skill_evaluator)
            elif self.skills is not None:
                version = self.skills.baseline_version(NAVIGATION)
            else:
                artifact = baseline(NAVIGATION)
                version = {"version_id": artifact["content_sha256"], "artifact": artifact}
            pin = {"version_id": version["version_id"], "artifact": version["artifact"], "evaluator": self.skill_evaluator}
        return {"settings": config.to_dict(), "evaluator": self.skill_evaluator, "critic_skill": pin}

    def _trip_experiment(self, trip: Trip) -> dict | None:
        prior = self.store.latest_run(trip.trip_id)
        return self.store.get_run_experiment(prior.task_id) if prior else None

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
            choice = await self.media.select(media_choice, text, execution=self.execution, turn=turn)
            if choice is not None:
                if turn is not None:
                    with turn.step("接续歌曲选择") as step:
                        step["message"] = choice.message.splitlines()[0]
                    turn.media_choice = choice.choice
                    if choice.outcome == "playing":
                        turn.remember_intent("recent_media", "media.play",
                                             facts=asdict(choice.played_song) if choice.played_song else None)
                return Submission(choice.message, media_choice=choice.choice)
        trip = self.store.get_trip()
        with turn.step("识别意图") if turn is not None else nullcontext({}) as step:
            try:
                batch, legacy = await self._understand(text, trip, turn, media_choice=media_choice)
            except (ModelAPIError, TimeoutError, ConnectionError) as error:
                step["intent_result"] = intent_failure(error).summary()
                raise
            batch = guard_batch(batch, text).disable_action("navigation.continue")
            if self.media is None:
                batch = batch.disable_action("media.play")
            command = to_command(batch, legacy)
            if command is not None:
                step["output"] = {"intent": command.kind}
            elif legacy is not None and legacy.kind != "unknown":
                step["output"] = {"intent": legacy.kind}
            step["intent_result"] = batch.summary()

        if self.is_worker_batch(batch, command):
            return await self.execute_batch(batch, text, turn)

        if command is None:
            if legacy is not None and legacy.kind == "vehicle_control" and text.lstrip().startswith("/"):
                for action in legacy.vehicle_actions:
                    validate_vehicle_action(action.tool, action.arguments)
            if len(batch.intents) == 1:
                item, = batch.intents
                if item.action == "vehicle.climate.adjust_temperature" and item.actionability == "ready":
                    delta = item.slots["delta_c"] * (-1 if item.slots["direction"] == "cooler" else 1)
                    action, state = await self._relative_temperature(delta, turn)
                    relative = Command("vehicle_control", vehicle_actions=(action,))
                    result = await self._execute_command(
                        relative, text, trip, media_choice, turn, expected_vehicle_revision=state["revision"],
                    )
                    return replace(result, intent_batch=batch)
                if turn is not None and item.execution_intent == "negated":
                    if item.domain == "media":
                        turn.intent_targets.pop("pending_song", None)
                        if self.media is not None:
                            self.media.discard(media_choice)
                        turn.media_choice = None
                    elif item.domain == "vehicle":
                        turn.intent_targets.pop("pending_climate", None)
                if turn is not None and item.actionability == "need_clarification" and item.reason_code in {
                    "implicit_confirmation", "missing_slots",
                }:
                    if item.action in {"vehicle.climate.adjust_comfort", "vehicle.climate.adjust_temperature"}:
                        relative = item.slots.get("direction") if item.action == "vehicle.climate.adjust_temperature" else None
                        turn.remember_intent("pending_climate", "vehicle.climate.set_temperature",
                                             {"direction": relative} if relative else None)
                    elif item.action == "media.play" and item.reason_code in {"implicit_confirmation", "missing_slots"}:
                        if media_choice is not None and (item.slots or item.execution_intent == "requested"):
                            self.media.discard(media_choice)
                            turn.media_choice = None
                        turn.remember_intent("pending_song", "media.play", {
                            key: value for key, value in item.slots.items() if key in {"artist", "album", "genre"}
                        })
            return Submission(_intent_reply(batch), intent_batch=batch)

        result = await self._execute_command(command, text, trip, media_choice, turn)
        return replace(result, intent_batch=batch)

    @staticmethod
    def is_worker_batch(batch: IntentBatch, command: Command | None) -> bool:
        return len(batch.intents) > 1 and (command is None or any(item.depends_on for item in batch.intents))

    async def execute_batch(
        self, batch: IntentBatch, text: str, turn: ConversationTurn | None,
        execute: Callable[[Intent, Command | None, str], Awaitable[Submission]] | None = None,
    ) -> Submission:
        async def run(intent: Intent, command: Command | None) -> IntentOutcome[Submission]:
            if intent.execution_intent == "negated":
                return IntentOutcome("skipped", message=_intent_reply(IntentBatch((intent,))))
            start, end = intent.source_span
            clause = text[start:end].strip()
            result = await (execute(intent, command, clause) if execute is not None
                            else self.execute_worker_intent(intent, command, clause, turn))
            status = result.action_status
            if result.task_id is not None and status == "completed":
                status = "queued"
            if result.dialogue_failed:
                status = "failed"
            return IntentOutcome(status, result, result.message)

        outcomes = await run_intent_workers(batch.intents, run, turn)
        replies = [outcome.value for outcome in outcomes if outcome.value is not None]
        queued = next((result for result in replies if result.task_id is not None), None)
        memory_task_id = queued.memory_task_id if queued else next(
            (result.memory_task_id for result in replies if result.memory_task_id), None,
        )
        vehicles = [result.vehicle_result for result in replies if result.vehicle_result is not None]
        vehicle = None
        if vehicles:
            vehicle = {"state": vehicles[-1]["state"],
                       "changes": [change for result in vehicles for change in result["changes"]],
                       "receipts": [receipt for result in vehicles for receipt in result.get("receipts", [])]}
        records = tuple({"intent_id": intent.id, "action": intent.action, "status": outcome.status,
                         "message": outcome.message} for intent, outcome in zip(batch.intents, outcomes, strict=True))
        messages = dict.fromkeys(outcome.message for outcome in outcomes if outcome.message)
        return Submission(
            "\n".join(messages), queued.task_id if queued else None, vehicle_result=vehicle,
            media_choice=next((result.media_choice for result in reversed(replies) if result.media_choice), None),
            intent_batch=batch, knowledge_sources=tuple(source for result in replies for source in result.knowledge_sources),
            worker_results=records, memory_task_id=memory_task_id,
        )

    async def execute_worker_intent(
        self, intent: Intent, command: Command | None, text: str, turn: ConversationTurn | None,
    ) -> Submission:
        revision = None
        if intent.action == "vehicle.climate.adjust_temperature" and intent.actionability == "ready":
            delta = intent.slots["delta_c"] * (-1 if intent.slots["direction"] == "cooler" else 1)
            action, state = await self._relative_temperature(delta, turn)
            command, revision = Command("vehicle_control", vehicle_actions=(action,)), state["revision"]
        if command is None:
            if turn and intent.action == "media.play" and intent.reason_code in {"missing_slots", "implicit_confirmation"}:
                if self.media is not None:
                    self.media.discard(turn.media_choice)
                turn.media_choice = None
                turn.remember_intent("pending_song", "media.play", {
                    key: value for key, value in intent.slots.items() if key in {"artist", "album", "genre"}
                })
            if turn and intent.action == "vehicle.climate.adjust_temperature" and intent.reason_code == "missing_slots":
                turn.remember_intent("pending_climate", "vehicle.climate.set_temperature", {"direction": intent.slots["direction"]})
            status = {"informational": "completed", "need_clarification": "waiting_user"}.get(intent.actionability, "failed")
            return Submission(_intent_reply(IntentBatch((intent,))), action_status=status)
        choice = turn.media_choice if turn else None
        return await self._execute_command(
            command, text, self.store.get_trip(), choice, turn, expected_vehicle_revision=revision, batch_action=True,
        )

    async def _understand(
        self, text: str, trip: Trip | None, turn: ConversationTurn | None, *, media_choice: str | None,
    ) -> tuple[IntentBatch, Command | None]:
        choice = self.media.choice_facts(media_choice) if self.media is not None and media_choice else {}
        task_facts = {"media": choice} if choice else {}
        context = turn.intent_context(task_facts=task_facts) if turn is not None else IntentContext(task_facts=task_facts)
        if batch := pending_temperature_answer(text, context) or pending_song_answer(text, context):
            return batch, None
        return await asyncio.wait_for(
            self.lead.understand(text, LeadView.from_trip(trip), context), timeout=self.model_timeout,
        )

    async def _execute_command(
        self, command: Command, text: str, trip: Trip | None, media_choice: str | None, turn: ConversationTurn | None,
        *, expected_vehicle_revision: int | None = None, batch_action: bool = False,
    ) -> Submission:
        if command.kind == "chat":
            return await self._reply_chat(text, turn)
        if command.kind == "knowledge_search":
            return await self.answer_knowledge(text, turn, follow_up=command.knowledge_follow_up)
        if command.kind == "clarify" and command.clarification == "climate_temperature":
            if turn is not None:
                if not batch_action:
                    if self.media is not None:
                        self.media.discard(media_choice)
                    turn.media_choice = None
                turn.remember_intent("pending_climate", "vehicle.climate.set_temperature")
            return Submission("想把空调调到多少度？", action_status="waiting_user")

        if command.kind == "media_play_song" and command.song is not None:
            if self.media is None:
                return Submission("当前座舱入口尚未连接网易云音乐。", action_status="failed")
            reply = await self.media.play(command.song, media_choice, execution=self.execution, turn=turn)
            if turn is not None:
                turn.media_choice = reply.choice
                turn.intent_targets.pop("pending_song", None)
                if reply.outcome == "playing":
                    turn.remember_intent("recent_media", "media.play",
                                         facts=asdict(reply.played_song) if reply.played_song else None)
                if reply.choice is not None and not batch_action:
                    turn.intent_targets.pop("pending_climate", None)
            return Submission(reply.message, media_choice=reply.choice, action_status=media_action_status(reply.outcome))

        if command.kind == "vehicle_control":
            result = await self._apply_vehicle(command, expected_revision=expected_vehicle_revision, turn=turn)
            receipts = (result.vehicle_result or {}).get("receipts", [])
            if turn is not None and receipts:
                temperature = next((receipt["arguments"]["temperature_c"] for receipt in reversed(receipts)
                                    if "temperature_c" in receipt["arguments"]), None)
                if temperature is not None:
                    turn.intent_targets.pop("pending_climate", None)
                    turn.remember_intent("recent_climate", "vehicle.climate.set_temperature",
                                         facts={"last_confirmed_temperature_c": temperature})
                else:
                    turn.intent_targets.pop("recent_climate", None)
            return result
        if command.kind == "vehicle_status":
            return await self._get_vehicle(command.vehicle_field, turn)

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
                experiment=self.navigation_experiment(),
            )
            assert run is not None
            return Submission("已收到，正在规划路线", run.task_id)

        if command.kind == "weather":
            result = await self.weather(command.stop, trip, turn)
            if "下雨" in text or "降雨" in text:
                return replace(result, message=f"{result.message}。这是模拟的当前天气，暂不提供降雨预报。")
            return result

        if command.kind == "status":
            return await self.navigation_status(turn=turn)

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
                experiment=self._trip_experiment(previous),
            )
            assert run is not None
            return Submission("已收到，正在重新规划", run.task_id)
        if command.kind == "cancel":
            updated = previous.request_cancel()
            run = self.store.save_trip(
                previous, updated, run_kind="cancel", timeout_seconds=self.run_timeout,
                intent={"kind": command.kind},
                experiment=self._trip_experiment(previous),
            )
            assert run is not None
            return Submission("已收到，正在取消导航", run.task_id)
        if command.kind == "arrive":
            updated = previous.arrive(command.stop or "")
            self.store.save_trip(previous, updated)
            return Submission(format_trip(updated))
        raise ValueError(f"未知指令类型 {command.kind}")

    async def weather(self, stop: str | None, trip: Trip | None, turn: ConversationTurn | None = None) -> Submission:
        region = stop or (trip.completed[-1] if trip and trip.completed else None)
        region = region or (trip.origin if trip else "当前位置")
        weather = await self._read_tool("weather", {"region": region}, turn)
        return Submission(f"{weather['region']}天气：{weather['summary']}，{weather['temperature_c']}°C")

    async def navigation_status(
        self, *, turn: ConversationTurn | None, read_status: Callable[[], str] | None = None,
    ) -> Submission:
        async def read(_: dict) -> dict:
            return {"message": read_status() if read_status is not None else format_trip(self.store.get_trip())}

        status = await self.execution.invoke(
            "navigation_get_status", {}, read, turn=turn, label="读取导航状态",
            check=lambda result: isinstance(result.get("message"), str) and bool(result["message"]),
        )
        return Submission(status["message"])

    async def _reply_chat(self, text: str, turn: ConversationTurn | None) -> Submission:
        try:
            with turn.step("生成闲聊回复") if turn is not None else nullcontext({}) as step:
                history = turn.history() if turn is not None else []
                reply = await asyncio.wait_for(self.lead.reply_chat(text, history), timeout=self.model_timeout)
                step["message"] = reply[:100]
        except (TimeoutError, ConnectionError, ModelAPIError):
            return Submission("刚才没能生成回复，可以再试一次。", dialogue_failed=True)
        return Submission(reply)

    async def answer_knowledge(
        self, text: str, turn: ConversationTurn | None, *, follow_up: bool = False, rework: bool = False,
    ) -> Submission:
        question = " ".join(text.split())[:250]
        if follow_up and turn is not None:
            prior = turn.intent_targets.get("recent_knowledge", {})
            topic = prior.get("slots", {}).get("topic")
            if isinstance(topic, str) and topic:
                question = f"{topic} {question}"
        if self.knowledge is None:
            with turn.step("联网搜索", role="工作流") if turn else nullcontext({}) as node:
                node.update(status="failed", error="not_configured")
            return Submission("联网百科需要配置博查 API Key。", dialogue_failed=True)

        async def search(arguments: dict) -> dict:
            return {"pages": [asdict(source) for source in await self.knowledge.search(arguments["query"])]}

        def search_trace(result: dict) -> dict:
            pages = result["pages"]
            return {"source": "bocha", "result_count": len(pages),
                    "pages": [{"title": page["title"], "url": page["url"]} for page in pages]}

        try:
            query = f"{question} 权威资料" if rework else question
            result = await self.execution.invoke(
                "bocha_web_search", {"query": query}, search, turn=turn, label="补查百科证据" if rework else "联网搜索",
                source="http", service="博查", timeout=self.knowledge.timeout, trace_result=search_trace,
                check=lambda result: isinstance(result.get("pages"), list),
            )
        except TimeoutError:
            return Submission("联网搜索超时了，请稍后再试。", dialogue_failed=True)
        except KnowledgeSearchError as error:
            return Submission(str(error), dialogue_failed=True)
        sources = tuple(KnowledgeSource(**page) for page in result["pages"])

        if not sources:
            return Submission("没有搜到相关资料。可以换个关键词再查。")

        with turn.step("生成百科回答") if turn is not None else nullcontext({}) as node:
            try:
                answer = await asyncio.wait_for(self.lead.answer_knowledge(question, sources), timeout=self.model_timeout)
            except (ModelAPIError, TimeoutError, ConnectionError) as error:
                node.update(status="failed", error=intent_failure(error).error_code)
                return Submission(
                    "搜到了网页，但暂时没能整理成回答。可以先查看下方资料。",
                    dialogue_failed=True, knowledge_sources=sources,
                )
            if answer.text is None:
                node["output"] = {"outcome": "insufficient_evidence"}
                return Submission("搜到了网页，但没有足够的资料回答这个问题。", knowledge_sources=sources)

            cited = tuple(sources[index - 1] for index in answer.citations)
            node["output"] = {"citation_count": len(cited)}
        with turn.step("审查百科回答", role="Critic") if turn else nullcontext({}) as node:
            if self.execution.config.critic:
                try:
                    accepted = await asyncio.wait_for(
                        self.execution.critic.review_knowledge(question, answer, cited), timeout=self.model_timeout,
                    )
                except (ModelAPIError, TimeoutError, ConnectionError) as error:
                    node.update(status="failed", error=intent_failure(error).error_code)
                    return Submission("搜到了网页，但暂时无法核实回答。可以先查看下方资料。",
                                      dialogue_failed=True, knowledge_sources=cited)
                node.update(status="completed" if accepted else "denied", output={"allowed": accepted})
                if not accepted and rework:
                    return Submission("搜到了网页，但引用资料不足以支持这次回答。", knowledge_sources=cited)
            else:
                node.update(status="skipped", message="已跳过 Critic，保留引用编号校验")
                accepted = True
        if not accepted:
            return await self.answer_knowledge(text, turn, follow_up=follow_up, rework=True)
        if turn is not None:
            turn.remember_intent("recent_knowledge", "general_qa.search", {"topic": question[:250]})
        return Submission(answer.text, knowledge_sources=cited)

    async def _read_tool(self, tool: str, arguments: dict, turn: ConversationTurn | None = None) -> dict:
        async def read(payload: dict) -> dict:
            return await self.tools.read_cabin_state(tool, payload)

        def matches(result: dict) -> bool:
            if tool == "weather":
                return (result.get("region") == arguments["region"] and isinstance(result.get("summary"), str)
                        and type(result.get("temperature_c")) in (int, float))
            return (type(result.get("revision")) is int and isinstance(result.get("climate"), dict)
                    and isinstance(result.get("windows"), dict))

        return await self.execution.invoke(tool, arguments, read, turn=turn, check=matches)

    async def _relative_temperature(self, delta: int, turn: ConversationTurn | None = None) -> tuple[VehicleAction, dict]:
        state = await self._read_tool("vehicle_get_state", {}, turn)
        target = state["climate"]["temperature_c"] + delta
        return VehicleAction("vehicle_set_climate", {"temperature_c": target}), state

    async def _apply_vehicle(
        self, command: Command, *, expected_revision: int | None = None, turn: ConversationTurn | None = None,
    ) -> Submission:
        actions = command.vehicle_actions
        if not actions:
            raise ValueError("请指定需要调整的空调或车窗设置")
        requested = [validate_vehicle_action(action.tool, action.arguments) for action in actions]
        revision = expected_revision
        if revision is None:
            revision = (await self._read_tool("vehicle_get_state", {}, turn))["revision"]

        receipts = []
        reason = reason_code = None
        try:
            for action, updates in zip(actions, requested, strict=True):
                operation_id = uuid4().hex

                async def write(payload: dict) -> dict:
                    return await self.tools.write_vehicle(
                        "runtime", action.tool, payload["arguments"], payload["operation_id"],
                        expected_revision=payload["revision"],
                    )

                receipt = await self.execution.invoke(
                    action.tool, {"arguments": action.arguments, "operation_id": operation_id, "revision": revision},
                    write, turn=turn, writes=True,
                    check=lambda payload: validate_vehicle_action(action.tool, payload["arguments"]) == updates,
                )
                def receipt_matches() -> bool:
                    state = receipt.get("state")
                    if (
                        receipt.get("operation_id") != operation_id or receipt.get("tool") != action.tool
                        or receipt.get("arguments") != action.arguments or not isinstance(state, dict)
                        or state.get("revision") not in {revision, revision + 1}
                    ):
                        return False
                    for field, value in updates.items():
                        section, key = field.split(".", 1)
                        if not isinstance(state.get(section), dict) or state[section].get(key) != value:
                            return False
                    return True
                if not self.execution.review("核对车控回执", receipt_matches, turn):
                    raise TimeoutError("车控回执与目标参数不匹配")
                receipts.append(receipt)
                revision = receipt["state"]["revision"]
        except (TimeoutError, ConnectionError) as error:
            reason = str(error) or "未收到车控回执"
            reason_code = "vehicle_receipt_unconfirmed"
        except (ValueError, StoreConflict, PermissionError) as error:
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
            action_status="completed" if outcome == "success" else "unconfirmed" if reason_code == "vehicle_receipt_unconfirmed" else "failed",
        )

    async def _get_vehicle(self, field: str | None, turn: ConversationTurn | None = None) -> Submission:
        state = await self._read_tool("vehicle_get_state", {}, turn)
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


_MISSING_SLOT_QUESTIONS = {
    "stops": "想导航到哪里？",
    "old_stop": "你想换掉哪个未到达的站点？",
    "new_stop": "想换成哪个地点？",
    "stop": "你到了哪一站？",
    "song": "想听哪首歌？请带上歌名再点一次。",
    "on": "你想打开还是关闭空调？",
    "window": "你想调整哪一扇车窗？",
    "opening_pct": "想把车窗开到百分之多少？",
}


def media_action_status(outcome: str) -> str:
    return {"playing": "completed", "submitted": "unconfirmed", "choice": "waiting_user"}.get(outcome, "failed")


def intent_failure(error: ModelAPIError | TimeoutError | ConnectionError) -> IntentBatch:
    if isinstance(error, ModelAPIError):
        code = error.code
        outcome = "model_unavailable" if code in {"http_error", "tls_error"} else "invalid_model_output"
    else:
        code = "timeout" if isinstance(error, TimeoutError) else "transport_error"
        outcome = "model_unavailable"
    return IntentBatch((), outcome=outcome, error_code=code)


def _intent_reply(batch: IntentBatch) -> str:
    if any(item.reason_code == "conflicting_slots" for item in batch.intents):
        return "同一车控设置有多个值，请确认要用哪个。"
    item = batch.intents[0]
    if item.reason_code == "conflicting_media":
        return "你想先播放哪一首？"
    if item.reason_code == "conflicting_navigation":
        return "这句话包含多次导航变更，请确认先执行哪一项。"
    if len(batch.intents) > 1 or item.reason_code == "multiple_requests":
        return "这次有多项操作，请分开说，我可以逐项处理。"
    if item.resolution_status == "unsupported":
        if item.reason_code == "capability_disabled" and item.action == "media.play":
            return "当前座舱入口尚未连接网易云音乐。"
        return "当前座舱暂不支持这项操作。"
    if item.reason_code == "execution_not_requested":
        return "明白，这次没有执行操作。"
    if item.reason_code == "condition_unconfirmed":
        return "等条件满足后，请重新发出这项指令。"
    if item.reason_code == "missing_context":
        return "你想调整哪个设备的温度？"
    if item.action == "vehicle.climate.energy_question" and item.actionability == "informational":
        return "空调通常会增加能耗，实际用量取决于环境、温差和设定。这台座舱模拟器没有实时空调能耗数据。"
    if item.action == "vehicle.climate.adjust_comfort" and item.actionability == "need_clarification":
        if item.slots.get("direction") == "improve_comfort":
            return "你想先调空调还是调整车窗？如果想调空调，可以告诉我目标温度。"
        return "如果想调空调，可以告诉我目标温度。"
    if item.action == "vehicle.climate.adjust_temperature" and item.reason_code == "missing_slots":
        direction = "调低" if item.slots.get("direction") == "cooler" else "调高"
        return f"想{direction}几度？也可以说空调要调到多少度。"
    if item.action == "media.play" and item.actionability == "need_clarification" and "song" in item.missing_slots:
        artist = item.slots.get("artist")
        if artist:
            return f"你想听{artist}的哪一首？"
        if genre := item.slots.get("genre"):
            return f"你想听哪首{genre}？可以告诉我歌名或歌手。"
        return "你想听哪首歌？可以告诉我歌名或歌手。"
    if item.invalid_slots:
        if "temperature_c" in item.invalid_slots:
            return f"请提供 {MIN_TEMPERATURE_C}–{MAX_TEMPERATURE_C}°C 的整数温度。"
        if "opening_pct" in item.invalid_slots:
            return "请提供 0–100% 的整数车窗开度。"
        return "请检查指令里的参数，再说一次。"
    if item.missing_slots and item.resolution_status == "needs_clarification":
        return _MISSING_SLOT_QUESTIONS.get(item.missing_slots[0], "请补充这项操作的具体参数。")
    if item.resolution_status == "low_confidence":
        if item.dialogue_act == "cancellation":
            return "你想取消哪一项？"
        return "请再明确一下你想执行的操作。"
    if item.resolution_status == "resolved" and item.execution_intent == "informational":
        return "知道了。"
    return "可以和我聊聊天，也可以告诉我你想去哪、想听哪首歌，或怎么调整空调和车窗。"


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
        self.execution = ToolExecution(model, tools)
        self.security = self.execution.security
        self.critic = self.execution.critic
        self.worker = self.execution.worker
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
        snapshot = self.store.get_run_experiment(run.task_id)
        config = ExperimentConfig.from_dict(snapshot["settings"]) if snapshot is not None else ExperimentConfig()
        if await self._recover_navigation(run, operation_id, config):
            return
        if snapshot is not None and snapshot["evaluator"] != self.critic.skill_evaluator:
            raise ValueError("恢复任务需要使用原模型配置")
        pin = snapshot["critic_skill"] if snapshot is not None else None

        if run.kind == "route":
            candidate, approvals = await self._plan_route(run, trip, config, pin)
        else:
            candidate = Candidate(trip.trip_id, trip.revision, (), {})
            approvals = await self._review(run, trip, candidate, config, None, round_index=0)

        trip = self._current(run)
        if any(review.role == "security" and not review.allowed for review in approvals):
            raise TaskDenied(self._rejection_reason(approvals))
        if any(not review.allowed for review in approvals):
            raise ValueError(self._rejection_reason(approvals))
        self.store.set_stage(run.task_id, "submitting", {
            "operation_id": operation_id, "executor": "worker" if config.worker else "runtime",
        })

        async def submit(payload: dict) -> dict:
            return await self.tools.commit(
                "runtime", self._current(run), candidate, approvals, payload["operation_id"], payload["kind"],
                review_roles=frozenset(config.review_roles),
            )

        try:
            receipt = await self.operations.run(
                run,
                "navigation",
                "navigation",
                lambda: self.execution.invoke(
                    "navigation_submit", {"operation_id": operation_id, "kind": run.kind,
                                          "candidate_digest": candidate.digest, "revision": trip.revision},
                    submit, config=config, scope=run.task_id, writes=True,
                    check=lambda payload: payload["revision"] == self._current(run).revision
                    and payload["candidate_digest"] == candidate.digest,
                ),
                retry_transient=False,
            )
        except (TimeoutError, ConnectionError) as error:
            if await self._recover_navigation(run, operation_id, config):
                return
            raise NavigationUnconfirmed("导航提交尚待核对") from error
        self.store.confirm_navigation(run.task_id, receipt)

    async def _recover_navigation(self, run: Run, operation_id: str, config: ExperimentConfig) -> bool:
        step = self.store.get_step(run.task_id, "navigation")
        if step is None:
            return False
        async def lookup(payload: dict) -> dict:
            return {"receipt": await self.tools.lookup_navigation(payload["operation_id"])}

        try:
            if step.status == "completed":
                receipt = step.result
            else:
                result = await self.execution.invoke(
                    "navigation_get_receipt", {"operation_id": operation_id}, lookup, config=config, scope=run.task_id,
                    check=lambda result: result["receipt"] is None
                    or result["receipt"].get("operation_id") == operation_id,
                )
                receipt = result["receipt"]
        except (TimeoutError, ConnectionError) as error:
            raise NavigationUnconfirmed("导航结果尚待核对") from error
        if receipt is None:
            return False
        if step.status != "completed":
            self.store.complete_step(run.task_id, "navigation", step.attempt, receipt, recovered=True)
        self.store.confirm_navigation(run.task_id, receipt)
        return True

    async def _plan_route(
        self, run: Run, trip: Trip, config: ExperimentConfig, pin: dict | None,
    ) -> tuple[Candidate, tuple[Approval, ...]]:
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
        evidence = await self._workers(run, trip, names, config, round_index=0)
        candidate = Candidate(trip.trip_id, trip.revision, tuple(evidence["map"]["stops"]), evidence)
        approvals = await self._review(run, self._current(run), candidate, config, pin, round_index=0)
        rework = self._requested_rework(approvals)
        if rework:
            requested = tuple(dict.fromkeys(rework))
            if not set(requested).issubset(names):
                raise ValueError("返工请求引用了未登记的分支")
            trip = self._current(run)
            replacements = await self._workers(run, trip, requested, config, round_index=1)
            evidence = {name: value for name, value in evidence.items() if name not in requested}
            evidence.update(replacements)
            candidate = Candidate(
                trip.trip_id, trip.revision, tuple(evidence["map"]["stops"]), evidence
            )
            approvals = await self._review(run, self._current(run), candidate, config, pin, round_index=1)
            rework = self._requested_rework(approvals)
            if rework and set(rework).issubset(names):
                self._current(run)
                raise ReworkLimitReached(self._rejection_reason(approvals))
        return candidate, approvals

    @staticmethod
    def _requested_rework(approvals: tuple[Approval, ...]) -> tuple[str, ...]:
        if any(review.role == "security" and not review.allowed for review in approvals):
            return ()
        return next((review.rework for review in approvals if review.role == "critic" and not review.allowed), ())

    async def _workers(
        self, run: Run, trip: Trip, names: tuple[str, ...], config: ExperimentConfig, *, round_index: int
    ) -> dict[str, Any]:
        self.store.set_stage(
            run.task_id, "executing", {
                "revision": trip.revision, "workers": names, "round": round_index,
                "executor": "worker" if config.worker else "runtime",
            },
        )
        origin = trip.completed[-1] if trip.completed else trip.origin
        evidence = {}
        authorized: list[tuple[WorkerTask, TaskAuthorization]] = []

        def worker_access(task: WorkerTask, authorization: TaskAuthorization):
            return self.tools.worker_access(
                task, authorization, current_trip=lambda: self._current(run), deadline_at=run.deadline_at,
            )

        for name in names:
            executor = "worker" if config.worker else "runtime"
            task = WorkerTask(
                task_id=run.task_id,
                step_id=f"{executor}:{round_index}:{name}",
                agent_id=f"{executor}:{run.task_id}:{round_index}:{name}",
                trip_id=trip.trip_id,
                revision=trip.revision,
                tool=name,
                origin=origin,
                stops=trip.remaining,
                round_index=round_index,
            )
            authorization = await self._authorize_worker(run, task, config.security)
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
                    if config.worker:
                        return await self.worker.execute(task, reader)
                    return await reader(task)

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

    async def _authorize_worker(self, run: Run, task: WorkerTask, security_enabled: bool) -> TaskAuthorization:
        request = WorkerAuthorizationRequest.from_task(task)
        authorize = self.security.authorize if security_enabled else authorize_navigation_read
        role = "security" if security_enabled else "runtime"
        step_id = f"{role}:authorize:{task.round_index}:{task.tool}"

        async def decide() -> dict[str, Any]:
            return authorize(request).to_dict()

        result = await self.operations.run(run, step_id, "authorization", decide)
        authorization = TaskAuthorization.from_dict(result)
        if authorization.task_digest != task.digest:
            raise PermissionError("任务授权与当前 Worker 请求不匹配")
        return authorization

    async def _review(
        self, run: Run, trip: Trip, candidate: Candidate, config: ExperimentConfig, pinned: dict | None,
        *, round_index: int,
    ) -> tuple[Approval, ...]:
        self.store.set_stage(
            run.task_id,
            "reviewing",
            {
                "revision": trip.revision, "candidate": candidate.digest, "round": round_index,
                "skipped_roles": [role for role in ("security", "critic") if role not in config.review_roles],
            },
        )

        pin = self._critic_skill(run, pinned) if config.critic and run.kind == "route" else {}
        skill_details = {
            "name": pin["artifact"]["name"], "binding": NAVIGATION.key, "version_id": pin["version_id"],
            "content_sha256": pin["artifact"]["content_sha256"], "evaluator": pin["evaluator"],
        } if pin else None

        async def security_review() -> dict[str, Any]:
            security_view = SecurityReviewView.from_candidate(trip, candidate)
            return (await self.security.review(security_view)).to_dict()

        async def critic_review() -> dict[str, Any]:
            critic_view = CriticReviewView.from_candidate(trip, candidate)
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

        reviewers = {"security": security_review, "critic": critic_review}
        results = await asyncio.gather(
            *(review(role, reviewers[role]) for role in config.review_roles), return_exceptions=True,
        )
        approvals = []
        for result in results:
            if isinstance(result, BaseException):
                raise result
            approvals.append(result)
        return tuple(approvals)

    def _critic_skill(self, run: Run, pinned: dict | None) -> dict:
        pin = self.store.get_run_skill(run.task_id, NAVIGATION.key)
        if pin is None:
            pin = pinned or {}
            if pinned is None and self.skills is not None and self.store.get_step(run.task_id, "critic:0") is None:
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
