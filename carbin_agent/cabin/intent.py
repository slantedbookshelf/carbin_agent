"""Business intent contract and validation for structured model candidates."""

from dataclasses import asdict, dataclass, field, replace
import math
import re
from typing import Literal

from .domain import VEHICLE_WINDOW_LABELS
from .vehicle import MAX_TEMPERATURE_C, MIN_TEMPERATURE_C


ResolutionStatus = Literal["resolved", "needs_clarification", "low_confidence", "unsupported", "unresolved"]
_DIALOGUE_ACTS = ("new_request", "answer", "follow_up", "correction", "confirmation", "cancellation", "social", "statement")
_DOMAINS = ("navigation", "vehicle", "media", "weather", "social", "general_qa", "reminder")
_EXECUTION_INTENTS = ("requested", "implicit", "question", "informational", "conditional", "negated", "uncertain")
_MAX_INTENTS = 8


class IntentProtocolError(ValueError):
    """The candidate could not be read according to the model contract."""


@dataclass(frozen=True)
class ActionSpec:
    description: str
    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()
    writes: bool = False
    supported: bool = True


ACTIONS = {
    "navigation.start": ActionSpec("Start an ordered trip. The last stop is the destination.", ("stops",), ("origin",), True),
    "navigation.replace_stop": ActionSpec("Change one existing unvisited stop.", ("old_stop", "new_stop"), writes=True),
    "navigation.cancel": ActionSpec("Explicitly cancel navigation.", writes=True),
    "navigation.get_status": ActionSpec("Read the current trip and its stops."),
    "navigation.confirm_arrival": ActionSpec("Report arrival at the named stop.", ("stop",), writes=True),
    "navigation.continue": ActionSpec("Continue a trip that is waiting for the driver.", writes=True),
    "vehicle.climate.set_temperature": ActionSpec("Set an absolute target temperature.", ("temperature_c",), writes=True),
    "vehicle.climate.set_power": ActionSpec("Switch the climate system on or off.", ("on",), writes=True),
    "vehicle.climate.get_status": ActionSpec("Read the climate settings."),
    "vehicle.climate.adjust_comfort": ActionSpec("Infer cabin comfort needs without authorizing any device write.", ("direction",)),
    "vehicle.climate.adjust_temperature": ActionSpec(
        "Request a relative temperature change. Extract an exact magnitude only when stated.", ("direction", "delta_c"), writes=True,
    ),
    "vehicle.climate.energy_question": ActionSpec("Answer a general question about climate system energy usage."),
    "vehicle.window.set_position": ActionSpec("Set one window to an absolute opening.", ("window", "opening_pct"), writes=True),
    "vehicle.window.get_status": ActionSpec("Read one window or all window settings.", optional=("window",)),
    "vehicle.get_status": ActionSpec("Read all the climate and window settings."),
    "media.play": ActionSpec("Play a specific song.", ("song",), ("artist", "album", "genre"), True),
    "media.next": ActionSpec("Skip the current track. No conversational handler is registered.", writes=True, supported=False),
    "media.pause": ActionSpec("Pause music. No conversational handler is registered.", writes=True, supported=False),
    "weather.get_current": ActionSpec("Read a simulated current weather snapshot.", optional=("region",)),
    "general_qa.search": ActionSpec(
        "Search public factual knowledge on the web, including concepts, factual comparisons and latest public information."
    ),
    "social.reply": ActionSpec("Respond to greetings or casual conversation."),
}

_SLOT_DESCRIPTIONS = {
    "stops": "ordered array of place strings",
    "origin": "explicit starting place",
    "old_stop": "exact existing unvisited stop",
    "new_stop": "replacement place",
    "stop": "arrival place",
    "temperature_c": f"whole degrees Celsius, supported range {MIN_TEMPERATURE_C}–{MAX_TEMPERATURE_C}",
    "on": "JSON boolean",
    "window": " | ".join(VEHICLE_WINDOW_LABELS),
    "opening_pct": "whole percent in 0–100 (closed=0, fully open=100)",
    "song": "song title",
    "artist": "explicit artist name",
    "album": "explicit album title",
    "genre": "explicit style preference for clarification; it does not select a song",
    "region": "explicit geographic area",
    "direction": "cooler or warmer; improve_comfort is allowed for general discomfort",
    "delta_c": f"explicit positive whole degree difference up to {MAX_TEMPERATURE_C - MIN_TEMPERATURE_C}",
}


@dataclass(frozen=True)
class IntentConfidence:
    dialogue_act: float | None
    domain: float | None
    action: float | None
    slots: float | None
    context_resolution: float | None


@dataclass(frozen=True)
class ContextRelation:
    type: str
    target: str | None = None
    target_id: str | None = None


@dataclass(frozen=True)
class ContextTarget:
    action: str
    target_id: str | None
    slots: dict = field(default_factory=dict)
    status: str | None = None
    facts: dict = field(default_factory=dict)


@dataclass(frozen=True)
class IntentContext:
    recent_messages: tuple[dict, ...] = ()
    targets: dict[str, ContextTarget] = field(default_factory=dict)
    task_facts: dict[str, dict] = field(default_factory=dict)

    def model_view(self) -> dict:
        view = {}
        if self.targets:
            view["targets"] = {
                ref: {"action": target.action, "slots": target.slots, "status": target.status}
                | ({"facts": target.facts} if target.facts else {})
                for ref, target in self.targets.items()
            }
        if self.task_facts:
            view["task_facts"] = self.task_facts
        if self.recent_messages:
            view["recent_messages"] = self.recent_messages
        return view


SlotValue = str | int | bool | tuple[str, ...]


@dataclass(frozen=True)
class Intent:
    id: str
    source_span: tuple[int, int]
    dialogue_act: str | None
    domain: str | None
    action: str | None
    execution_intent: str
    slots: dict[str, SlotValue]
    context_relation: ContextRelation
    resolution_status: ResolutionStatus
    reason_code: str | None
    missing_slots: tuple[str, ...]
    invalid_slots: tuple[str, ...]
    requested_operation: str | None
    confidence: IntentConfidence
    depends_on: tuple[str, ...]

    @property
    def speech_act(self) -> str | None:
        if self.execution_intent == "implicit":
            return "implicit_request"
        if self.execution_intent in {"conditional", "negated", "question", "uncertain"}:
            return self.execution_intent
        if self.action and self.action.endswith((".get_status", ".get_current")):
            return "query"
        if self.dialogue_act == "new_request" and self.execution_intent == "requested":
            return "explicit_request"
        return self.dialogue_act

    @property
    def actionability(self) -> str:
        if self.resolution_status in {"unresolved", "low_confidence"}:
            return "ambiguous"
        if self.execution_intent == "negated" or self.resolution_status == "unsupported":
            return "no_action"
        if self.resolution_status == "needs_clarification":
            return "need_clarification"
        return "informational" if self.execution_intent in {"informational", "question"} else "ready"


@dataclass(frozen=True)
class IntentBatch:
    intents: tuple[Intent, ...]
    schema_version: int = 1
    outcome: str = "ok"
    error_code: str | None = None

    def summary(self) -> dict:
        """Return diagnostic fields without slot values, locations or quotes."""
        return {
            "schema_version": self.schema_version, "outcome": self.outcome, "error_code": self.error_code,
            "intents": [
                {
                    "id": item.id, "dialogue_act": item.dialogue_act, "domain": item.domain, "action": item.action,
                    "execution_intent": item.execution_intent, "context_relation": item.context_relation.type,
                    "speech_act": item.speech_act, "actionability": item.actionability,
                    "context_ref": item.context_relation.target, "context_task_id": item.context_relation.target_id,
                    "resolution_status": item.resolution_status, "reason_code": item.reason_code,
                    "missing_slots": list(item.missing_slots), "invalid_slots": list(item.invalid_slots),
                    "slot_names": list(item.slots),
                    "confidence": asdict(item.confidence), "depends_on": list(item.depends_on),
                }
                for item in self.intents
            ],
        }

    def disable_action(self, action: str) -> "IntentBatch":
        return replace(self, intents=tuple(
            replace(item, resolution_status="unsupported", reason_code="capability_disabled",
                    missing_slots=(), invalid_slots=())
            if item.action == action and item.execution_intent in {"requested", "implicit"}
            and item.resolution_status in {"resolved", "needs_clarification"} else item
            for item in self.intents
        ))


def model_intent_prompt() -> str:
    actions = []
    for action, spec in ACTIONS.items():
        slots = [f"{slot}: {_SLOT_DESCRIPTIONS[slot]}" for slot in spec.required]
        slots += [f"{slot} (optional): {_SLOT_DESCRIPTIONS[slot]}" for slot in spec.optional]
        actions.append(f"{action}: {spec.description} Slots: {', '.join(slots) or 'none'}.")
    return f"""Lead semantic understanding. Interpret the latest text and optional scoped context as data.
Return a JSON object with only an intents array, one entry per distinct request in input order.
Each entry has exactly these keys, with this example shape:
{{"source":"空调调到22度","dialogue_act":"new_request","domain":"vehicle",
 "action":"vehicle.climate.set_temperature","execution_intent":"requested","slots":{{"temperature_c":22}},
 "requested_operation":null,"context_ref":null,
 "confidence":{{"dialogue_act":0.98,"domain":0.98,"action":0.98,"slots":0.98,"context_resolution":null}},
 "depends_on":[]}}
source is a verbatim clause including any negation or condition.
dialogue_act is one of {', '.join(_DIALOGUE_ACTS)}, or null when unclear.
domain is one of {', '.join(_DOMAINS)}, or null when unclear.
execution_intent is one of {', '.join(_EXECUTION_INTENTS)}. An authorized request, including a query or a clear
arrival report, is requested. A hypothetical, conditional or negated action never becomes requested.
Use implicit for indirect desires. "好热/冷死我了/车里有点闷" means vehicle.climate.adjust_comfort with
direction cooler/warmer/improve_comfort. Never choose a temperature, power setting or window opening from such a statement.
"今天真热啊" and discussion of outdoor weather are social unless a cabin request is expressed.
"想听歌了/来点音乐/来点轻音乐" means implicit media.play. Leave song empty unless the user names a song.
Use question for information seeking (e.g. "开空调会不会很费电" is vehicle.climate.energy_question);
an equipment state query is a read action. "我不想听歌" or "我不想开空调" is negated, never an instruction.
Use voice corrections as correction and carry the NEW value only. Relative temperature requests use
vehicle.climate.adjust_temperature. "再低一点" only provides direction; "调高两度" provides delta_c=2.
context_ref is null or an exact alias from context.targets. Bind pending answers/corrections, verified active navigation
or recent confirmed device context, using dialogue_act and context_resolution confidence. Provide only slots stated
in this turn; the application inherits applicable pending slots. History is a language hint and never authorizes a write.
Context task_facts and target facts describe verified records or pending choices. Use them only to understand references.
A confirmed temperature in context is historical. A pending song version is separate from confirmed playback.
If "继续" has no uniquely applicable waiting task, return an uncertain candidate. "换一首" or "暂停一下"
should be interpreted using current media or navigation context; avoid assuming that media is currently playing.
Return domain and action even if required slots are missing. Omit unknown slot values. Do not invent numbers,
people, locations or song names. A missing destination is slots without stops. Asking to play an artist but no
song is media.play without song. An absolute climate temperature request without a target is
vehicle.climate.set_temperature without temperature_c. Never convert a relative adjustment into an absolute value.
For a clear unimplemented request, use action=null, empty slots and a short verbatim requested_operation.
For unintelligible input use null dialogue_act/domain/action/requested_operation and empty slots.
For an uncertain request with meaningful competing interpretations, use execution_intent=uncertain.
Estimate each confidence independently in [0,1], or null for inapplicable fields.
Preserve the order of stops for a single itinerary and keep qualified places such as campus or entrance.
For "导航到中国政法大学海淀的校区" use stops ["中国政法大学海淀校区"]. Normalize "回家" to "家".
Only use navigation.cancel for cancellation that explicitly targets navigation.
Use the exact remaining stop for old_stop and honor any constraint about unchanged stops.
Do not route one clause out of a multi-request message. For explicit intra-turn dependencies use earlier
intent IDs such as ["i1"], otherwise use []. There are at most {_MAX_INTENTS} entries. If there are more,
return a single uncertain entry with no action.
weather.get_current can handle casual immediate weather inquiries such as "等会儿下雨吗" as a simulated
current snapshot; a specific future forecast or rain probability is unsupported.
Use general_qa.search for factual questions such as "快充和慢充有什么区别" or "查一下最近发布的纯电车型".
Use execution_intent=question for factual questions or requested for explicit lookups, with empty slots.
For an encyclopedia follow-up such as "那冬天呢" after a charging question, use general_qa.search,
dialogue_act=follow_up, and context_ref=recent_knowledge if that target is present.
Use the existing actions for vehicle status, current weather, navigation, media and social statements.
A request for instructions specific to this vehicle's manual is unsupported by general_qa.search.
Available actions and slot shapes:
{chr(10).join(actions)}"""


def _clean_text(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    value = value.strip()
    if not value or any(not char.isprintable() for char in value):
        return None
    return value


def _normalize_slot(name: str, value: object) -> SlotValue | None:
    if name == "stops":
        if not isinstance(value, (tuple, list)) or not value:
            return None
        normalized = tuple(_clean_text(stop) for stop in value)
        return normalized if all(normalized) else None
    if name == "temperature_c":
        return value if type(value) is int and MIN_TEMPERATURE_C <= value <= MAX_TEMPERATURE_C else None
    if name == "opening_pct":
        return value if type(value) is int and 0 <= value <= 100 else None
    if name == "on":
        return value if type(value) is bool else None
    if name == "window":
        return value if isinstance(value, str) and value in VEHICLE_WINDOW_LABELS else None
    if name == "direction":
        return value if isinstance(value, str) and value in {"cooler", "warmer", "improve_comfort"} else None
    if name == "delta_c":
        return value if type(value) is int and 1 <= value <= MAX_TEMPERATURE_C - MIN_TEMPERATURE_C else None
    text = _clean_text(value)
    if name in {"song", "artist", "album", "genre"} and text and len(text) > 128:
        return None
    return text


def _relation(act: str | None, action: str | None) -> ContextRelation:
    by_act = {
        "answer": "answer", "correction": "modify", "cancellation": "cancel",
        "confirmation": "continue", "follow_up": "query",
    }
    if act in by_act:
        return ContextRelation(by_act[act])
    if action and action.endswith((".get_status", ".get_current")):
        return ContextRelation("query")
    return ContextRelation("new_request" if act == "new_request" else "no_relation")


def resolve_intent(
    *,
    intent_id: str,
    source_span: tuple[int, int],
    dialogue_act: str | None,
    domain: str | None,
    action: str | None,
    execution_intent: str,
    slots: dict,
    confidence: IntentConfidence,
    requested_operation: str | None = None,
    depends_on: tuple[str, ...] = (),
    context_ref: str | None = None,
    context_target: ContextTarget | None = None,
) -> Intent:
    normalized = {}
    invalid = []
    missing = ()
    spec = ACTIONS.get(action)
    if spec is not None:
        if slots.keys() - set(spec.required + spec.optional):
            raise IntentProtocolError("模型返回了未知槽位")
        for name, value in slots.items():
            normalized_value = _normalize_slot(name, value)
            if normalized_value is None or (
                action == "vehicle.climate.adjust_temperature" and name == "direction" and normalized_value == "improve_comfort"
            ):
                invalid.append(name)
            else:
                normalized[name] = normalized_value
        missing = tuple(name for name in spec.required if name not in slots)

    status: ResolutionStatus = "resolved"
    reason = None
    threshold = 0.90 if spec and spec.writes else 0.80
    if action == "social.reply" and execution_intent == "informational":
        threshold = 0.70
    semantic_scores = [confidence.dialogue_act]
    if domain is not None:
        semantic_scores.append(confidence.domain)
    if action or requested_operation:
        semantic_scores.append(confidence.action)

    if not any((dialogue_act, domain, action, requested_operation)):
        status, reason = "unresolved", "no_semantic_signal"
    elif execution_intent == "uncertain" or any(score is None or score < threshold for score in semantic_scores):
        status, reason = "low_confidence", "action_ambiguous"
    elif action is None and requested_operation:
        status, reason = "unsupported", "capability_unimplemented"
    elif spec and not spec.supported and execution_intent not in {"negated", "question", "informational"}:
        status, reason = "unsupported", "capability_unimplemented"
    elif execution_intent == "implicit":
        status, reason = "needs_clarification", "implicit_confirmation"
    elif execution_intent == "conditional":
        status, reason = "needs_clarification", "condition_unconfirmed"
    elif execution_intent == "negated" or (spec and spec.writes and execution_intent != "requested"):
        status, reason = "needs_clarification", "execution_not_requested"
    elif invalid:
        status, reason = "needs_clarification", "invalid_slot_value"
    elif missing:
        status, reason = "needs_clarification", "missing_slots"
    elif normalized and (confidence.slots is None or confidence.slots < threshold):
        status, reason = "low_confidence", "slot_ambiguous"
    elif action is None and execution_intent != "informational":
        status, reason = "low_confidence", "action_ambiguous"

    relation = _relation(dialogue_act, action)
    if context_target is not None:
        relation = replace(relation, target=context_ref, target_id=context_target.target_id)
    return Intent(
        intent_id, source_span, dialogue_act, domain, action, execution_intent, normalized,
        relation, status, reason, missing, tuple(invalid),
        requested_operation, confidence, depends_on,
    )


_CANDIDATE_FIELDS = {
    "source", "dialogue_act", "domain", "action", "execution_intent", "slots",
    "requested_operation", "confidence", "depends_on",
}
_CLIMATE_ACTIONS = {"vehicle.climate.set_temperature", "vehicle.climate.adjust_temperature", "vehicle.climate.adjust_comfort"}
_TRIP_ACTIONS = {"navigation.continue", "navigation.get_status", "navigation.replace_stop",
                 "navigation.cancel", "navigation.confirm_arrival"}
_DIRECT_CONDITION = re.compile(r"如果|假如|要是|倘若|(?:等到|到站后|到了.+?)[^。！？]*(?:再|就)")
_DIRECT_NEGATION = re.compile(
    r"(?:不要|先别|不必|不用|不想|不打算|没让你|别)(?:帮我|把|再|给我|急着|现在|空调|温度|车窗|这首歌|音乐|\s)*"
    r"(?:调|设|开|关|播|放|听|导航|改|取消)"
    r"|(?:空调|车窗)(?:先)?(?:不要|别|不用)"
)
_EXPLICIT_NAVIGATION = re.compile(r"导航|行程|路线|这趟|这条路")
_RELATIVE_TEMPERATURE = re.compile(r"调[高低]|升高|降低|降点|升点|凉快一|暖和一")
_DEGREE_TEXT = r"[+-]?\d+(?:[.．]\d+)?|[一二两三四五六七八九十零]+"
_TARGET_DEGREES = re.compile(rf"(?:到|至|成|为)\s*({_DEGREE_TEXT})\s*(?=摄氏度|℃|°[cC]|度|[吧。！？?!，,\s]|$)")
_DEGREES_WITH_UNIT = re.compile(rf"({_DEGREE_TEXT})\s*(?:摄氏度|℃|°[cC]|度)")
_CHINESE_DIGITS = "零一二三四五六七八九"
_CORRECTED_DEGREES = re.compile(r"(?:不是[^，,。]+[，,]\s*(?:而)?是|不对[，,]\s*(?:应该是|是)?)\s*(.+)$")
_QUESTION = re.compile(
    r"会不会|要不要|费不费电|怎么样|会怎样|为什么|什么影响|(?:开着|关着|开了|关了|开启了|调整过)(?:吗|没有)"
)
_CABIN_TERM = re.compile(r"车里|车内|座舱|驾驶室|空调")
_OUTSIDE_TERM = re.compile(r"今天|天气|外面|室外")
_CONTINUE_EVIDENCE = re.compile(r"继续|接着|走吧")


def _degrees_match(values: list[str], value: int) -> bool:
    tens, units = divmod(value, 10)
    spoken = (("" if tens == 1 else _CHINESE_DIGITS[tens]) + "十" if tens else "")
    if not tens or units:
        spoken += _CHINESE_DIGITS[units]
    return bool(values) and all(
        candidate.replace("两", "二") == spoken
        or re.fullmatch(r"[+-]?\d+(?:[.．]\d+)?", candidate)
        and float(candidate.replace("．", ".")) == value
        for candidate in values
    )


def _temperature_is_grounded(text: str, source: str, value: int, *, scoped: bool) -> bool:
    if (not scoped and not re.search(r"空调|温度|车里", text)) or _RELATIVE_TEMPERATURE.search(source):
        return False
    if corrected := _CORRECTED_DEGREES.search(source):
        source = corrected[1]
    values = _TARGET_DEGREES.findall(source) or _DEGREES_WITH_UNIT.findall(source)
    if scoped and not values and re.fullmatch(_DEGREE_TEXT, source.strip()):
        values = [source.strip()]
    return _degrees_match(values, value)


def _context_target(context: IntentContext | None, ref: object, action: str | None, act: str | None) -> ContextTarget | None:
    if ref is None:
        return None
    if not isinstance(ref, str) or context is None or ref not in context.targets:
        raise IntentProtocolError("模型返回了不在当前会话内的上下文引用")
    target = context.targets[ref]
    if (
        action == target.action
        or (target.action in _CLIMATE_ACTIONS and action in _CLIMATE_ACTIONS)
        or (ref == "active_navigation" and target.action in _TRIP_ACTIONS and action in _TRIP_ACTIONS)
        or (target.action == "media.play" and action in {"media.pause", "media.next"})
    ) and (act in {"answer", "correction", "confirmation", "follow_up", "cancellation"} or ref.startswith("pending_")):
        return target
    raise IntentProtocolError("模型返回了与当前动作不匹配的上下文引用")


def _confidence(data: object) -> IntentConfidence:
    if not isinstance(data, dict) or data.keys() != IntentConfidence.__annotations__.keys():
        raise IntentProtocolError("模型返回了无效的置信度字段")
    for score in data.values():
        if score is not None and (type(score) not in (float, int) or not 0 <= score <= 1 or not math.isfinite(score)):
            raise IntentProtocolError("模型返回了无效的置信度数值")
    return IntentConfidence(**data)


def parse_model_intents(data: dict, text: str, context: IntentContext | None = None) -> IntentBatch:
    raw = data.get("intents")
    if data.keys() != {"intents"} or not isinstance(raw, list) or not 1 <= len(raw) <= _MAX_INTENTS:
        raise IntentProtocolError("模型返回了无效的意图列表")
    items = []
    previous_start = 0
    for candidate in raw:
        if not isinstance(candidate, dict) or candidate.keys() - {"context_ref"} != _CANDIDATE_FIELDS:
            raise IntentProtocolError("模型返回了无效的候选字段")
        source = candidate["source"]
        start = text.find(source, previous_start) if isinstance(source, str) and source.strip() else -1
        if start < 0:
            raise IntentProtocolError("模型返回的意图片段与输入不一致")
        previous_start = start
        act, domain, action = (candidate[key] for key in ("dialogue_act", "domain", "action"))
        if (act is not None and act not in _DIALOGUE_ACTS) or (domain is not None and domain not in _DOMAINS):
            raise IntentProtocolError("模型返回了未知的对话行为或领域")
        if action is not None and (
            not isinstance(action, str) or action not in ACTIONS or domain != action.split(".", 1)[0]
        ):
            raise IntentProtocolError("模型返回了未知或不匹配的业务动作")
        slots, requested = candidate["slots"], candidate["requested_operation"]
        confidence = _confidence(candidate["confidence"])
        ref = candidate.get("context_ref")
        target = _context_target(context, ref, action, act)
        mode = candidate["execution_intent"]
        if not isinstance(slots, dict) or (action is None and slots) or mode not in _EXECUTION_INTENTS:
            raise IntentProtocolError("模型返回了无效的槽位或执行语义")
        if requested is not None and (
            action is not None or _clean_text(requested) != requested or len(requested) > 128 or requested not in source
        ):
            raise IntentProtocolError("模型返回了无法验证的未支持操作")
        depends = candidate["depends_on"]
        if (
            not isinstance(depends, list) or any(not isinstance(edge, str) for edge in depends)
            or len(set(depends)) != len(depends) or any(edge not in {item.id for item in items} for edge in depends)
        ):
            raise IntentProtocolError("模型返回了无效的意图依赖")

        if action and ACTIONS[action].writes and mode == "requested":
            if _DIRECT_NEGATION.search(text):
                mode = "negated"
            elif _QUESTION.search(text):
                mode = "conditional" if _DIRECT_CONDITION.search(text) else "question"
            elif _DIRECT_CONDITION.search(text):
                mode = "conditional"
            elif action == "navigation.cancel" and not _EXPLICIT_NAVIGATION.search(source):
                mode = "uncertain"
        if action == "vehicle.climate.adjust_comfort" and mode in {"requested", "implicit"}:
            if _OUTSIDE_TERM.search(text) and not _CABIN_TERM.search(text):
                act, domain, action, slots, mode = "social", "social", "social.reply", {}, "informational"
                ref = target = None
            else:
                mode = "implicit"
        if target is not None and (confidence.context_resolution is None or confidence.context_resolution < 0.8):
            mode = "uncertain"
        if action == "media.play" and target is not None and ref == "pending_song" and mode != "uncertain":
            if act in {"answer", "correction", "follow_up"}:
                slots = {key: target.slots[key] for key in ("artist", "album", "genre") if key in target.slots} | slots
        item = resolve_intent(
            intent_id=f"i{len(items) + 1}", source_span=(start, start + len(source)), dialogue_act=act,
            domain=domain, action=action, execution_intent=mode, slots=slots, confidence=confidence,
            requested_operation=requested, depends_on=tuple(depends), context_ref=ref, context_target=target,
        )
        if action == "media.play" and mode in {"requested", "implicit"}:
            # Artist, album and style may come from a verified pending dialog. A playable song must be named this turn.
            inherited = target.slots if target and ref == "pending_song" and act in {"answer", "correction", "follow_up"} else {}
            if any(value.casefold() not in text.casefold() and inherited.get(name) != value
                   for name, value in item.slots.items()):
                item = replace(item, resolution_status="low_confidence", reason_code="slot_not_grounded")
        if action == "vehicle.climate.adjust_temperature" and mode == "requested" and (
            target is None and not re.search(r"空调|温度", source)
        ):
            item = replace(item, resolution_status="low_confidence", reason_code="missing_context")
        if item.resolution_status == "resolved" and mode == "requested":
            grounded = True
            evidence = text if len(raw) == 1 else source
            if action == "vehicle.climate.set_temperature":
                grounded = _temperature_is_grounded(text, evidence, item.slots["temperature_c"], scoped=target is not None)
            elif action == "vehicle.climate.set_power":
                verb = r"开|启|启动" if item.slots["on"] else r"关|停"
                grounded = "空调" in evidence and re.search(verb, evidence)
            elif action == "vehicle.climate.adjust_temperature":
                direction = item.slots["direction"]
                direction_evidence = r"低|降|凉" if direction == "cooler" else r"高|升|暖"
                grounded = (
                    direction != "improve_comfort"
                    and (target is not None or re.search(r"空调|温度", evidence))
                    and re.search(direction_evidence, evidence)
                    and _degrees_match(_DEGREES_WITH_UNIT.findall(evidence), item.slots["delta_c"])
                )
            elif action == "media.play":
                song = item.slots["song"]
                grounded = song not in {"歌", "歌曲", "音乐", "一首歌"} or f"《{song}》" in text
            elif action == "navigation.continue":
                competing_media = (
                    context and ("recent_media" in context.targets or "media" in context.task_facts)
                    and not _EXPLICIT_NAVIGATION.search(evidence)
                )
                grounded = (
                    ref == "active_navigation" and target.status == "waiting_user"
                    and not competing_media and _CONTINUE_EVIDENCE.search(evidence)
                )
            if not grounded:
                item = replace(item, resolution_status="low_confidence", reason_code="slot_not_grounded")
        items.append(item)
    return IntentBatch(tuple(items))
