"""Role decisions and an offline model adapter for the demonstration."""

from __future__ import annotations

import re
import shlex
from collections.abc import Awaitable, Callable
from dataclasses import replace
from typing import Any, Protocol, TypeVar

from ..cabin.domain import Approval, Candidate, Command, SongRequest, Trip, VehicleAction
from ..cabin.intent import IntentBatch, IntentContext
from ..cabin.intent_compat import compound_clauses, legacy_intents, offline_semantics
from ..cabin.knowledge import KnowledgeAnswer, KnowledgeSource
from ..skills.critic import navigation_rule_applies
from .task_access import TaskAuthorization, ToolTask, WorkerAuthorizationRequest, WorkerTask, authorize_navigation_read
from .task_summary import TaskOutcomeView, TaskSummary
from .views import CriticReviewView, LeadView, SecurityReviewView


_WINDOW_ALIASES = {
    "主驾驶": "front_left", "主驾": "front_left", "左前": "front_left",
    "副驾驶": "front_right", "副驾": "front_right", "右前": "front_right",
    "左后": "rear_left", "后排左侧": "rear_left",
    "右后": "rear_right", "后排右侧": "rear_right",
}
_WINDOW_NAME = rf"({'|'.join(_WINDOW_ALIASES)})(?:的)?(?:车窗|窗户|窗)"
_REQUEST_PREFIX = r"(?:请(?:帮我)?|帮我)?(?:把)?"
_TEMPERATURE_UNIT = r"(?:摄氏度|度|°[cC]?|℃)"
_ACTIVATE = {"开", "打开", "开启"}
_SWITCH_VERB = r"打开|开启|关闭|关上|开|关"
_SET_VERB = r"(?:调(?:整|节)?|设(?:定|置)?)"
_CLIMATE = r"空调(?:目标温度|温度)?"


def _vehicle_action(text: str) -> VehicleAction | None:
    if match := re.fullmatch(
        rf"{_REQUEST_PREFIX}(?:{_CLIMATE}{_SET_VERB}|{_SET_VERB}{_CLIMATE})"
        rf"(?:到|为|成|至)?(-?[0-9]{{1,4}}){_TEMPERATURE_UNIT}",
        text,
    ):
        return VehicleAction("vehicle_set_climate", {"temperature_c": int(match[1])})
    if match := re.fullmatch(
        rf"{_REQUEST_PREFIX}(?:({_SWITCH_VERB})(?:一下)?空调|空调({_SWITCH_VERB}))", text
    ):
        return VehicleAction("vehicle_set_climate", {"on": (match[1] or match[2]) in _ACTIVATE})
    if match := re.fullmatch(
        rf"{_REQUEST_PREFIX}{_WINDOW_NAME}(?:打开|开启|开|调)(?:到|至)?"
        r"(?:一半|(?:百分之)?([0-9]{1,4})[%％]?)",
        text,
    ):
        opening = int(match[2]) if match[2] is not None else 50
        return VehicleAction(
            "vehicle_set_window", {"window": _WINDOW_ALIASES[match[1]], "opening_pct": opening}
        )
    if match := re.fullmatch(rf"{_REQUEST_PREFIX}({_SWITCH_VERB})(?:一下)?{_WINDOW_NAME}", text):
        verb, window = match.groups()
    elif match := re.fullmatch(rf"{_REQUEST_PREFIX}{_WINDOW_NAME}({_SWITCH_VERB})", text):
        window, verb = match.groups()
    else:
        return None
    return VehicleAction(
        "vehicle_set_window", {"window": _WINDOW_ALIASES[window], "opening_pct": 100 if verb in _ACTIVATE else 0}
    )


def interpret_vehicle(text: str) -> Command | None:
    value = re.sub(r"\s+", "", text).rstrip("。！？?!")
    if value in {"车控状态", "查看车控状态", "车辆状态", "查看车辆状态", "查看空调和车窗状态"}:
        return Command("vehicle_status")
    if re.fullmatch(
        r"(?:查询|看看|查看)?(?:现在|当前)?空调(?:目标温度|温度)?(?:现在|当前)?"
        r"(?:设(?:在|置|定|成|为|了)?)?(?:是)?(?:几度|多少度|多少|状态|开着吗|开了吗|打开了吗)",
        value,
    ) or value in {"看看空调", "查看空调", "查询空调", "查空调温度"}:
        return Command("vehicle_status", vehicle_field="climate")
    if value in {"车窗状态", "查看车窗", "查看车窗状态", "查看车窗开度"}:
        return Command("vehicle_status", vehicle_field="windows")
    if match := re.fullmatch(
        rf"(?:查询|查看|看看)?(?:现在|当前)?{_WINDOW_NAME}"
        r"(?:现在|当前)?(?:的)?(?:状态|开了多少|开了没|开着吗|开度)(?:是多少|是多少了|多少|是几成)?",
        value,
    ):
        return Command("vehicle_status", vehicle_field=_WINDOW_ALIASES[match[1]])
    actions = []
    for part in re.split(r"[,，、;；]|然后|顺便|并且|并", value):
        action = _vehicle_action(part)
        if action is None:
            return None
        actions.append(action)
    return Command("vehicle_control", vehicle_actions=tuple(actions))


class ModelPort(Protocol):
    async def interpret(self, text: str, trip: LeadView | None) -> Command: ...

    async def reply_chat(self, text: str, history: list[dict[str, str]]) -> str: ...
    async def answer_knowledge(self, question: str, sources: tuple[KnowledgeSource, ...]) -> KnowledgeAnswer: ...
    async def review_knowledge(self, question: str, answer: KnowledgeAnswer, sources: tuple[KnowledgeSource, ...]) -> bool: ...

    async def plan(self, trip: LeadView) -> tuple[str, ...]: ...

    async def review_security(self, view: SecurityReviewView) -> Approval: ...

    async def review_critic(self, view: CriticReviewView) -> Approval: ...


class LeadAgent:
    def __init__(self, model: ModelPort) -> None:
        self._model = model
        self._interpret = model.interpret
        self._plan = model.plan

    async def interpret(self, text: str, view: LeadView | None) -> Command:
        return await self._interpret(text, view)

    async def understand(
        self, text: str, view: LeadView | None, context: IntentContext | None = None,
    ) -> tuple[IntentBatch, Command | None]:
        structured = getattr(self._model, "interpret_intents", None)
        if text.lstrip().startswith("/"):
            command = await self.interpret(text, view)
        elif structured is not None:
            command = interpret_vehicle(text)
            if command is None or (len(command.vehicle_actions) > 1 and any(c[2] for c in compound_clauses(text))):
                return await structured(text, view, context), None
        else:
            if batch := offline_semantics(text, context):
                return batch, None
            if isinstance(self._model, FakeModel) and (batch := await self._offline_compound(text, view)):
                return batch, None
            command = await self.interpret(text, view)
        return legacy_intents(command, text), command

    async def _offline_compound(self, text: str, view: LeadView | None) -> IntentBatch | None:
        clauses = compound_clauses(text)
        if len(clauses) < 2 or (not any(after for _, _, after in clauses) and interpret_vehicle(text) is not None):
            return None
        intents = []
        for start, end, after in clauses:
            phrase = text[start:end].strip()
            if not intents:
                phrase = phrase.removeprefix("先").lstrip()
            batch = offline_semantics(phrase, None)
            if batch is None:
                batch = legacy_intents(await self.interpret(phrase, view), phrase)
            if len(batch.intents) != 1 or batch.intents[0].action is None:
                return None
            intent = batch.intents[0]
            intents.append(replace(intent, id=f"i{len(intents) + 1}", source_span=(start, end),
                                   depends_on=(intents[-1].id,) if after and intents else ()))
        return IntentBatch(tuple(intents))

    async def reply_chat(self, text: str, history: list[dict[str, str]]) -> str:
        return await self._model.reply_chat(text, history)

    async def answer_knowledge(self, question: str, sources: tuple[KnowledgeSource, ...]) -> KnowledgeAnswer:
        return await self._model.answer_knowledge(question, sources)

    async def plan(self, view: LeadView) -> tuple[str, ...]:
        return await self._plan(view)

    @staticmethod
    def summarize(view: TaskOutcomeView) -> TaskSummary:
        labels = {
            "success": "已完成",
            "partial": "部分完成",
            "pending": "待确认",
            "failed": "未完成",
            "superseded": "已被新任务替代",
            "cancelled": "任务已取消",
        }
        facts = ["，".join(view.completed) or f"{view.subject}{labels[view.outcome]}"]
        if view.pending:
            facts.append(f"待处理（{'、'.join(view.pending)}）")
        if view.reason:
            facts.append(view.reason)
        message = "。".join(fact.rstrip("。！？.!?") for fact in facts) + "。"
        return TaskSummary(view.outcome, message, view.completed, view.pending, view.reason, view.reason_code)


_WorkerInput = TypeVar("_WorkerInput", ToolTask, WorkerTask)


class WorkerAgent:
    async def execute(
        self, task: _WorkerInput, reader: Callable[[_WorkerInput], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        return await reader(task)


class SecurityAgent:
    def __init__(self, model: ModelPort) -> None:
        self._review = model.review_security

    def authorize(self, request: WorkerAuthorizationRequest) -> TaskAuthorization:
        return authorize_navigation_read(request)

    def authorize_tool(self, task: ToolTask) -> TaskAuthorization:
        from .tools import authorize_cabin_tool

        return authorize_cabin_tool(task)

    async def review(self, view: SecurityReviewView) -> Approval:
        return await self._review(view)


class CriticAgent:
    def __init__(self, model: ModelPort) -> None:
        self._review = model.review_critic
        self._review_with_skill = getattr(model, "review_critic_with_skill", None)
        self.skill_evaluator = getattr(model, "skill_evaluator", None)
        self._review_knowledge = getattr(model, "review_knowledge", None)

    def review_tool(self, check: Callable[[], bool]) -> bool:
        return check()

    async def review_knowledge(self, question: str, answer: KnowledgeAnswer, sources: tuple[KnowledgeSource, ...]) -> bool:
        return self._review_knowledge is not None and await self._review_knowledge(question, answer, sources)

    async def review(self, view: CriticReviewView, skill: dict | None = None) -> Approval:
        if skill is None:
            return await self._review(view)
        if self._review_with_skill is None:
            raise ValueError("当前模型适配器无法执行已绑定的 Critic Skill")
        return await self._review_with_skill(view, skill)


def interpret_direct_navigation(text: str) -> Command | None:
    value = text.strip().rstrip("。！？?!").strip()
    match = re.fullmatch(r"(?:请(?:帮我)?|帮我)?\s*(?:导航(?:到|去)|带我去)\s*(.+)", value)
    if match:
        return Command("start", stops=(match[1].strip(),))
    return None


class FakeModel:
    """Recognize explicit commands and a small set of Chinese demo phrases."""

    skill_evaluator = "fake:critic-v1"

    async def interpret(self, text: str, trip: LeadView | Trip | None) -> Command:
        if isinstance(trip, Trip):
            trip = LeadView.from_trip(trip)
        value = text.strip()
        if value.startswith("/"):
            return self._terminal_command(value)
        if vehicle_command := interpret_vehicle(value):
            return vehicle_command
        song = re.fullmatch(
            r"(?:请|帮我|我想)?(?:播放|听|放)(?:(?P<artist>[^《》]+?)的)?\s*《(?P<title>[^《》]+)》[。！!]?", value,
        )
        if song:
            artist = song["artist"]
            return Command("media_play_song", song=SongRequest(song["title"].strip(), artist.strip() if artist else None))
        if navigation_command := interpret_direct_navigation(value):
            return navigation_command
        value = value.rstrip("。！？?!").replace("，", ",")
        if re.fullmatch(r"(?:请|帮我)?(?:把)?空调(?:温度)?调(?:一下|一调)", value):
            return Command("clarify", clarification="climate_temperature")
        if value in {"你好", "你好啊", "嗨", "哈喽", "早上好", "晚上好", "谢谢", "有点累", "我累了"} or re.search(
            r"^(?:我)?(?:今天)?加班|^(?:路上)?有点无聊|讲个(?:冷)?笑话$", value,
        ):
            return Command("chat")
        if value in {"状态", "现在去哪", "现在去哪里", "当前行程"}:
            return Command("status")
        if value in {"取消导航", "取消行程", "取消这趟行程", "停止导航"}:
            return Command("cancel")
        if value in {"查天气", "查询天气", "看看天气"} or re.fullmatch(
            r"(?:等会儿|等一下|待会儿|一会儿|现在|今天|这里)?(?:的)?"
            r"(?:天气(?:怎么样|如何)?|(?:会|要)?下雨吗|会不会下雨)(?:呢)?",
            value,
        ):
            return Command("weather")
        if arrival := re.fullmatch(r"(?:我)?(?:到达|到了?)([^,]+?)(?:了)?", value):
            return Command("arrive", stop=arrival[1])
        if replace := re.fullmatch(
            r"(?:帮我)?把([^,]+?)(?:换成|换回|改为|改成)([^,]+)(,最后还是回家)?",
            value,
        ):
            if replace[3] and (trip is None or trip.destination != "家"):
                return Command("unknown")
            return Command("replace_stop", old_stop=replace[1], new_stop=replace[2])
        if "→" in value or "->" in value:
            locations = tuple(self._route_location(item) for item in re.split(r"→|->", value))
            if len(locations) >= 2 and all(locations):
                return Command("start", origin=locations[0], stops=locations[1:])
        if route := re.fullmatch(r"从([^,]+?)(?:出发,?(?:先)?|(?:先)?)[去到](.+)", value):
            stops = re.split(r",?(?:然后|接着|最后|再)(?:去|到)?|,", route[2])
            normalized = tuple(self._route_location(stop) for stop in stops)
            if all(normalized):
                return Command("start", origin=route[1].strip(), stops=normalized)
        return Command("unknown")

    # async def 定义协程函数，异步编程
    async def reply_chat(self, text: str, history: list[dict[str, str]]) -> str:
        if "笑话" in text:
            return "为什么日历总是很受欢迎？因为它每天都有约。"
        if "累" in text and any("加班" in turn["user"] for turn in history):
            return "刚才你说今天加班到很晚，难怪现在有点累。慢慢来，先缓一缓。"
        if "加班" in text or "累" in text:
            return "辛苦了，忙了一天，终于可以缓口气了。"
        if "谢谢" in text:
            return "不客气，我在呢。"
        return "你好，我在。今天过得怎么样？"

    async def answer_knowledge(self, question: str, sources: tuple[KnowledgeSource, ...]) -> KnowledgeAnswer:
        return KnowledgeAnswer(None)

    async def review_knowledge(self, question: str, answer: KnowledgeAnswer, sources: tuple[KnowledgeSource, ...]) -> bool:
        return bool(answer.text and sources and all(source.excerpt for source in sources))

    async def plan(self, trip: LeadView | Trip) -> tuple[str, ...]:
        return ("map", "traffic") if trip.status == "active" else ()

    async def security(self, trip: Trip, candidate: Candidate) -> Approval:
        # await 与 async配对使用，暂停当前协程，等待一个可等待的对象完成后再继续
        return await self.review_security(SecurityReviewView.from_candidate(trip, candidate))

    async def review_security(self, view: SecurityReviewView) -> Approval:
        valid = (
            view.candidate_trip_id == view.trip_id
            and view.candidate_revision == view.revision
            and view.status in {"active", "cancelling"}
        )
        return Approval(
            "security", view.candidate_trip_id, view.candidate_revision, view.candidate_digest, valid,
            "" if valid else "当前行程版本或状态无法提交导航动作",
        )

    async def critique(self, trip: Trip, candidate: Candidate) -> Approval:
        return await self.review_critic(CriticReviewView.from_candidate(trip, candidate))

    async def review_critic(self, view: CriticReviewView) -> Approval:
        if view.status == "cancelling":
            valid = view.candidate_stops == ()
            reason = "" if valid else "取消行程应提交空路线"
            rework = ()
        else:
            evidence = view.map_evidence
            valid = (
                view.candidate_stops == view.remaining
                and evidence is not None
                and evidence.revision == view.revision
                and evidence.stops == view.remaining
            )
            reason = "" if valid else "地图证据与待完成站点或行程版本不一致"
            rework = () if valid else ("map",)
        return Approval(
            "critic", view.candidate_trip_id, view.candidate_revision, view.candidate_digest,
            valid, reason, rework,
        )

    async def review_critic_with_skill(self, view: CriticReviewView, skill: dict) -> Approval:
        result = await self.review_critic(view)
        if result.allowed and navigation_rule_applies(skill, view):
            return Approval(
                "critic", view.candidate_trip_id, view.candidate_revision, view.candidate_digest,
                False, "地图证据缺少可识别的来源", ("map",),
            )
        return result

    @staticmethod
    def _route_location(value: str) -> str:
        value = value.strip()
        return value[1:] if value in {"回家", "回公司"} else value

    @staticmethod
    def _terminal_command(text: str) -> Command:
        try:
            name, *args = shlex.split(text)
        except ValueError:
            return Command("unknown")
        if name == "/start" and len(args) >= 2:
            return Command("start", origin=args[0], stops=tuple(args[1:]))
        if name == "/replace" and len(args) == 2:
            return Command("replace_stop", old_stop=args[0], new_stop=args[1])
        if name == "/weather" and len(args) <= 1:
            return Command("weather", stop=args[0] if args else None)
        if name == "/arrive" and len(args) == 1:
            return Command("arrive", stop=args[0])
        if name in {"/status", "/cancel"} and not args:
            return Command(name.removeprefix("/"))
        if name == "/vehicle":
            if args:
                raise ValueError("用 /vehicle 查看空调和车窗状态")
            return Command("vehicle_status")
        if name == "/climate":
            if len(args) == 1 and args[0].lower() in {"on", "off"}:
                arguments = {"on": args[0].lower() == "on"}
            elif len(args) == 1 and re.fullmatch(r"-?[0-9]{1,4}", args[0]):
                arguments = {"temperature_c": int(args[0])}
            else:
                raise ValueError("用 /climate 22 设置温度，或用 /climate on、/climate off 开关空调")
            return Command("vehicle_control", vehicle_actions=(VehicleAction("vehicle_set_climate", arguments),))
        if name == "/window":
            if len(args) != 2 or not re.fullmatch(r"-?[0-9]{1,4}", args[1]):
                raise ValueError("用 /window front_right 50 调节副驾车窗开度")
            arguments = {"window": args[0].lower(), "opening_pct": int(args[1])}
            return Command("vehicle_control", vehicle_actions=(VehicleAction("vehicle_set_window", arguments),))
        return Command("unknown")
