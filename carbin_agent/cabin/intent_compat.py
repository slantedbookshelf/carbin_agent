"""Bridge validated business intents to the existing single-command dispatcher."""

from dataclasses import replace
import re

from .domain import Command, SongRequest, VehicleAction
from .intent import ACTIONS, Intent, IntentBatch, IntentConfidence, IntentContext, resolve_intent
from .vehicle import MIN_TEMPERATURE_C


_SIMPLE_ACTIONS = {
    "start": ("new_request", "navigation.start"),
    "replace_stop": ("correction", "navigation.replace_stop"),
    "arrive": ("statement", "navigation.confirm_arrival"),
    "cancel": ("cancellation", "navigation.cancel"),
    "status": ("follow_up", "navigation.get_status"),
    "weather": ("new_request", "weather.get_current"),
    "chat": ("social", "social.reply"),
    "clarify": ("new_request", "vehicle.climate.set_temperature"),
    "media_play_song": ("new_request", "media.play"),
}
_VEHICLE_WRITES = {
    "vehicle.climate.set_temperature": "vehicle_set_climate",
    "vehicle.climate.set_power": "vehicle_set_climate",
    "vehicle.window.set_position": "vehicle_set_window",
}
_SECOND_REQUEST = re.compile(
    r"(?:[,，、;；]|同时|顺便|然后|并且|接着|再)"
    r"(?:\s|把|请|也|再|然后|接着|帮我|给我)*"
    r"(?:播|放歌|听歌|(?:打开|开启|关掉|关闭|调节?)空调|空调调|"
    r"(?:打开|开启|关掉|关闭)(?:.{0,4})车窗|"
    r"(?:主驾|副驾|左前|右前|左后|右后)(?:的)?车?窗(?:开|关|调)|"
    r"(?:查|问|看看)天气|取消导航|导航(?:到|去))"
)
_FIRST_NAVIGATION = re.compile(r"导航(?:到|去)|带我去|从.{1,30}出发")
_QUOTED = re.compile(r'《[^》]*》|“[^”]*”|「[^」]*」|"[^"]*"')
_JOIN = re.compile(r"(?:[,，、;；]\s*)?(?:设好后再|完成后再|然后|接着|同时|顺便|并且|并|再)|[,，、;；]")
_SEQUENCE = re.compile(r"设好后|完成后|然后|接着|再")
_ARTIST = re.compile(r"(?:请|帮我|我想)?(?:播放|听|放)\s*([^《》，。！？、]{1,30}?)的(?:一首)?歌")
_TRACK_ANSWER = re.compile(r"(?:歌名是\s*([^《》，。！？]{1,128})|《([^《》]{1,128})》)")


def _legacy_candidate(text, action=None, act="new_request", slots=None, *, domain=None, operation=None, index=1,
                      mode=None, ref=None, target=None):
    slots = slots or {}
    domain = action.split(".", 1)[0] if action else domain
    return resolve_intent(
        intent_id=f"i{index}", source_span=(0, len(text)), dialogue_act=act, domain=domain, action=action,
        execution_intent=mode or ("informational" if act == "social" else "requested"), slots=slots,
        confidence=IntentConfidence(1.0 if act else None, 1.0 if domain else None,
                                    1.0 if action or operation else None, 1.0 if slots else None, 1.0 if target else None),
        requested_operation=operation, context_ref=ref, context_target=target,
    )


def _legacy_unknown(text: str) -> Intent:
    value = text.strip().rstrip("。！？?!").strip()
    if re.fullmatch(r"(?:请|帮我)?\s*(?:导航(?:到|去)?|带我去)", value):
        return _legacy_candidate(text, "navigation.start")
    if artist := _ARTIST.fullmatch(value):
        return _legacy_candidate(text, "media.play", slots={"artist": artist[1]})
    if value in {"播放歌曲", "播放一首歌", "放首歌", "我想听歌"}:
        return _legacy_candidate(text, "media.play")
    if re.fullmatch(r"(?:请|帮我)?(?:把)?(?:空调|空调温度)(?:调高|调低|升高|降低|调凉|调暖).+", value):
        return _legacy_candidate(text, "vehicle.climate.set_temperature")
    if re.fullmatch(r"(?:请|帮我)?(?:打开|开启|关闭)(?:.{0,4})座椅加热", value):
        return _legacy_candidate(text, domain="vehicle", operation=value)
    if re.fullmatch(r"(?:请|帮我)?提醒我.{1,100}", value):
        return _legacy_candidate(text, domain="reminder", operation=value)
    return replace(_legacy_candidate(text, act=None), reason_code="legacy_no_match")


def legacy_intents(command: Command, text: str) -> IntentBatch:
    kind = command.kind
    if kind == "vehicle_control":
        candidates = []
        for vehicle_action in command.vehicle_actions:
            slots = vehicle_action.arguments
            if vehicle_action.tool == "vehicle_set_climate":
                for key, suffix in (("on", "set_power"), ("temperature_c", "set_temperature")):
                    if key in slots:
                        candidates.append((f"vehicle.climate.{suffix}", {key: slots[key]}))
            elif vehicle_action.tool == "vehicle_set_window":
                candidates.append(("vehicle.window.set_position", slots))
        if not candidates:
            return IntentBatch((_legacy_candidate(text, "vehicle.climate.set_temperature"),))
        return IntentBatch(tuple(
            _legacy_candidate(text, action, "new_request", slots, index=index)
            for index, (action, slots) in enumerate(candidates, 1)
        ))
    if kind == "vehicle_status":
        field = command.vehicle_field
        if field == "climate":
            item = _legacy_candidate(text, "vehicle.climate.get_status")
        elif field:
            item = _legacy_candidate(text, "vehicle.window.get_status", slots={} if field == "windows" else {"window": field})
        else:
            item = _legacy_candidate(text, "vehicle.get_status")
        return IntentBatch((item,))
    if kind not in _SIMPLE_ACTIONS:
        return IntentBatch((_legacy_unknown(text),))
    act, action = _SIMPLE_ACTIONS[kind]
    slots = {}
    if kind == "start":
        slots = {"stops": command.stops or None, "origin": command.origin}
    elif kind == "replace_stop":
        slots = {"old_stop": command.old_stop, "new_stop": command.new_stop}
    elif kind == "arrive":
        slots = {"stop": command.stop}
    elif kind == "weather":
        slots = {"region": command.stop}
    elif kind == "media_play_song" and command.song is not None:
        slots = {"song": command.song.title, "artist": command.song.artist, "album": command.song.album}
    item = _legacy_candidate(text, action, act, {key: value for key, value in slots.items() if value is not None})
    return IntentBatch((item,))


_THERMAL = re.compile(
    r"(?:我)?(?:还是|仍然|现在)?(?:感觉|觉得)?(?:有点|有些|稍微|好|真|太)?(?P<feeling>热|冷|凉|暖)(?:死我了|了)?"
)
_RELATIVE = re.compile(
    r"(?:再)?(?P<device>空调(?:温度)?|温度)?\s*(?:再)?"
    r"(?P<direction>调低|调高|降低|升高|低|高|降|升)\s*"
    r"(?:(?:[一]?点(?:儿)?|一些)|(?P<degrees>[一二两三四五六七八九十]|[1-9][0-9]?)\s*(?:度|℃))"
)
_CORRECTION = re.compile(
    r"(?:不是\s*\d{1,3}\s*度[，,]\s*(?:而)?是|不对[，,]\s*(?:调到|改到))\s*(\d{1,3})\s*(?:度|℃)(?:吧)?"
)
_RECENT_TARGET = re.compile(r"(?:调(?:到|成|至)|改(?:到|成|为)|设(?:为|成))\s*(\d{1,3})\s*(?:度|℃)(?:吧)?")
_EXPLICIT_TEMPERATURE = re.compile(r"(?:请|帮我)?(?:把)?(?:空调(?:的)?温度|温度)\s*" + _RECENT_TARGET.pattern)
_CLIMATE_PROMPT = re.compile(
    r"(?:请(?:帮我)?|帮我)?(?:把)?(?:空调(?:温度)?(?:调一下|调一调|调整一下)|(?:调|调一下|调整(?:一下)?)空调(?:温度)?)"
)
_NUMBERS = dict(zip("一二三四五六七八九十", range(1, 11))) | {"两": 2}
_TEMPERATURE_ANSWER = re.compile(
    r"(?:(?P<absolute>调(?:到|成|至)|改(?:到|成|为)|设(?:置|定)?(?:到|成|为))\s*)?"
    r"(?P<amount>[+-]?\d{1,3}|[一二两三四五六七八九十])\s*(?:摄氏度|度|℃|°[cC])?(?:吧)?"
)


def pending_temperature_answer(text: str, context: IntentContext | None) -> IntentBatch | None:
    target = context.targets.get("pending_climate") if context else None
    match = _TEMPERATURE_ANSWER.fullmatch(text.strip().rstrip("。！!？?").strip()) if target else None
    if not match:
        return None
    raw = match["amount"]
    amount = _NUMBERS[raw] if raw in _NUMBERS else int(raw)
    direction = target.slots.get("direction")
    if direction and not match["absolute"] and amount < MIN_TEMPERATURE_C:
        action, slots = "vehicle.climate.adjust_temperature", {"direction": direction, "delta_c": amount}
    else:
        action, slots = "vehicle.climate.set_temperature", {"temperature_c": amount}
    return IntentBatch((_legacy_candidate(text, action, "answer", slots, ref="pending_climate", target=target),))


def pending_song_answer(
    text: str, context: IntentContext | None, *, known_titles: tuple[str, ...] = (),
) -> IntentBatch | None:
    target = context.targets.get("pending_song") if context else None
    if target is None:
        return None
    value = text.strip().rstrip("。！!").strip()
    if explicit := _TRACK_ANSWER.fullmatch(value):
        song = explicit[1] or explicit[2]
    elif value in known_titles:
        song = value
    else:
        return None
    return IntentBatch((_legacy_candidate(text, "media.play", "answer", target.slots | {"song": song},
                                          ref="pending_song", target=target),))


def offline_semantics(text: str, context: IntentContext | None) -> IntentBatch | None:
    """Deterministic examples for the offline simulator and its regression tests."""
    value = text.strip().rstrip("。！!？?").strip()
    targets = context.targets if context else {}
    climate = next((key for key in ("pending_climate", "recent_climate") if key in targets), None)
    media = next((key for key in ("pending_song", "recent_media") if key in targets), None)

    candidate = None
    if match := _THERMAL.fullmatch(value):
        direction = "cooler" if match["feeling"] in {"热", "暖"} else "warmer"
        candidate = _legacy_candidate(text, "vehicle.climate.adjust_comfort", "statement",
                                      {"direction": direction}, mode="implicit")
    elif value in {"车里有点闷", "车里太闷了"}:
        candidate = _legacy_candidate(text, "vehicle.climate.adjust_comfort", "statement",
                                      {"direction": "improve_comfort"}, mode="implicit")
    elif value in {"想听歌", "想听歌了", "来点音乐", "来点轻音乐"}:
        slots = {"genre": "轻音乐"} if value == "来点轻音乐" else {}
        candidate = _legacy_candidate(text, "media.play", slots=slots, mode="implicit")
    elif value in {"放首歌", "放一首歌"}:
        candidate = _legacy_candidate(text, "media.play")
    elif "pending_song" in targets and (artist := _ARTIST.fullmatch(value)):
        candidate = _legacy_candidate(text, "media.play", "answer", {"artist": artist[1].strip()},
                                      ref="pending_song", target=targets["pending_song"])
    elif value in {"我不想听歌", "我不想开空调"}:
        domain = "media" if "听歌" in value else "vehicle"
        action = "media.play" if domain == "media" else "vehicle.climate.set_power"
        candidate = _legacy_candidate(text, action, "statement", mode="negated")
    elif "空调" in value and re.search(r"费(?:不费)?电|费不费电|耗电|能耗", value):
        candidate = _legacy_candidate(text, "vehicle.climate.energy_question", mode="question")
    elif value in {"今天真热啊", "今天真热", "你觉得今天热不热"}:
        candidate = _legacy_candidate(text, "social.reply", "social")
    elif value in {"有点不舒服", "我有点不舒服"}:
        candidate = _legacy_candidate(text, mode="uncertain")
    elif temperature := _EXPLICIT_TEMPERATURE.fullmatch(value):
        candidate = _legacy_candidate(text, "vehicle.climate.set_temperature", slots={"temperature_c": int(temperature[1])})
    elif _CLIMATE_PROMPT.fullmatch(value):
        candidate = _legacy_candidate(text, "vehicle.climate.set_temperature")
    elif match := _RELATIVE.fullmatch(value):
        if climate is None and not match["device"]:
            return None
        direction = "cooler" if match["direction"] in {"调低", "降低", "低", "降"} else "warmer"
        slots = {"direction": direction}
        if amount := match["degrees"]:
            slots["delta_c"] = int(amount) if amount.isascii() else _NUMBERS[amount]
        candidate = _legacy_candidate(text, "vehicle.climate.adjust_temperature", "follow_up",
                                      slots, ref=climate, target=targets.get(climate))
    elif (correction := _CORRECTION.fullmatch(value)) or (climate and (correction := _RECENT_TARGET.fullmatch(value))):
        candidate = _legacy_candidate(text, "vehicle.climate.set_temperature", "correction",
                                      {"temperature_c": int(correction[1])}, ref=climate, target=targets.get(climate),
                                      mode="requested" if climate else "uncertain")
    elif value in {"继续", "接着来", "继续导航"} and (route := targets.get("active_navigation")):
        competing_media = "recent_media" in targets or (context is not None and "media" in context.task_facts)
        available = route.status == "waiting_user" and (value == "继续导航" or not competing_media)
        candidate = _legacy_candidate(text, route.action, "confirmation", ref="active_navigation", target=route,
                                      mode="requested" if available else "uncertain")
    elif value in {"换一首", "暂停一下", "暂停音乐"}:
        media_action = "media.next" if value == "换一首" else "media.pause"
        candidate = _legacy_candidate(text, media_action if media or value != "暂停一下" else None, "follow_up",
                                      ref=media, target=targets.get(media),
                                      mode="requested" if media or value == "暂停音乐" else "uncertain")
    return IntentBatch((candidate,)) if candidate is not None else None


def _outside_quotes(text: str) -> str:
    return _QUOTED.sub(lambda match: " " * len(match[0]), text)


def compound_clauses(text: str) -> list[tuple[int, int, bool]]:
    """Return the source spans and ordering of explicit offline clauses."""
    separators = list(_JOIN.finditer(_outside_quotes(text)))
    if not separators:
        return []
    starts = [0, *(match.end() for match in separators)]
    ends = [*(match.start() for match in separators), len(text)]
    ordered = [False, *(bool(_SEQUENCE.search(match[0])) for match in separators)]
    return [(start, end, after) for start, end, after in zip(starts, ends, ordered, strict=True) if text[start:end].strip()]


def guard_batch(batch: IntentBatch, text: str) -> IntentBatch:
    """Block obvious omitted clauses and incompatible writes before dispatch."""
    unquoted = _outside_quotes(text)
    if len(batch.intents) == 1 and not text.lstrip().startswith("/") and (other_request := _SECOND_REQUEST.search(unquoted)):
        item, = batch.intents
        spec = ACTIONS.get(item.action)
        if spec and spec.writes and item.resolution_status == "resolved" and (
            item.action == "navigation.start" or _FIRST_NAVIGATION.search(unquoted[:other_request.start()])
            or other_request.start() > item.source_span[0] and item.source_span[1] <= other_request.end()
        ):
            return replace(batch, intents=(replace(item, resolution_status="low_confidence",
                                                   reason_code="multiple_requests"),))

    items = []
    ancestors: dict[str, set[str]] = {}
    for item in batch.intents:
        if items:
            previous = items[-1]
            start, end = previous.source_span[1], item.source_span[0]
            separator = unquoted[start:end] if start <= end else ""
            if _SEQUENCE.search(separator) or (start <= end and _SEQUENCE.match(unquoted[end:])):
                item = replace(item, depends_on=tuple(dict.fromkeys((*item.depends_on, previous.id))))
        ancestors[item.id] = set(item.depends_on).union(*(ancestors.get(edge, set()) for edge in item.depends_on))
        items.append(item)

    affected: dict[tuple, list[tuple[str, object]]] = {}
    conflicts: dict[str, str] = {}
    for item in items:
        if item.resolution_status != "resolved":
            continue
        if item.action in _VEHICLE_WRITES:
            field = "opening_pct" if item.action == "vehicle.window.set_position" else next(iter(item.slots))
            key, value = (item.action, item.slots.get("window")), item.slots[field]
            reason = "conflicting_slots"
        elif item.domain in {"media", "navigation"} and item.action in ACTIONS and ACTIONS[item.action].writes:
            key, value = (item.domain,), item.id
            reason = "conflicting_media" if item.domain == "media" else "conflicting_navigation"
        else:
            continue
        previous_values = affected.setdefault(key, [])
        for previous_id, previous in previous_values:
            if previous != value and previous_id not in ancestors[item.id]:
                conflicts[previous_id] = conflicts[item.id] = reason
        previous_values.append((item.id, value))
    return replace(batch, intents=tuple(
        replace(item, resolution_status="needs_clarification", reason_code=conflicts[item.id])
        if item.id in conflicts else item for item in items
    ))


def to_command(batch: IntentBatch, legacy: Command | None = None) -> Command | None:
    items = batch.intents
    if batch.outcome != "ok" or not items:
        return None
    if len(items) == 1 and items[0].action == "vehicle.climate.set_temperature":
        item = items[0]
        if item.reason_code == "missing_slots" and item.execution_intent == "requested":
            return Command("clarify", clarification="climate_temperature")
    if any(
        item.resolution_status != "resolved" or item.action is None
        or (ACTIONS[item.action].writes and item.execution_intent != "requested") for item in items
    ):
        return None

    if all(item.action in _VEHICLE_WRITES for item in items):
        if legacy is not None and legacy.kind == "vehicle_control":
            # One existing climate write may atomically set both power and temperature.
            return legacy
        return Command("vehicle_control", vehicle_actions=tuple(
            VehicleAction(_VEHICLE_WRITES[item.action], item.slots) for item in items
        ))
    if len(items) != 1:
        return None

    item, = items
    slots = item.slots
    match item.action:
        case "navigation.start":
            return Command("start", origin=slots.get("origin"), stops=slots["stops"])
        case "navigation.replace_stop":
            return Command("replace_stop", old_stop=slots["old_stop"], new_stop=slots["new_stop"])
        case "navigation.confirm_arrival":
            return Command("arrive", stop=slots["stop"])
        case "navigation.cancel":
            return Command("cancel")
        case "navigation.get_status":
            return Command("status")
        case "vehicle.climate.get_status":
            return Command("vehicle_status", vehicle_field="climate")
        case "vehicle.window.get_status":
            return Command("vehicle_status", vehicle_field=slots.get("window", "windows"))
        case "vehicle.get_status":
            return Command("vehicle_status")
        case "media.play":
            return Command("media_play_song", song=SongRequest(slots["song"], slots.get("artist"), slots.get("album")))
        case "weather.get_current":
            return Command("weather", stop=slots.get("region"))
        case "general_qa.search" if item.execution_intent in {"question", "requested"}:
            return Command("knowledge_search", knowledge_follow_up=item.context_relation.target == "recent_knowledge")
        case "social.reply":
            return Command("chat")
    return None
