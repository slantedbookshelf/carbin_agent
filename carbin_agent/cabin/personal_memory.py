"""Resolve personal-memory requests before the usual cockpit intent parser."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import shlex

from ..adapters.memory_store import MemoryStore, Session
from ..adapters.personal_memory import place_label
from .domain import Command, SongRequest, VehicleAction
from .vehicle import validate_vehicle_action


_HOME_SETTING = re.compile(r"(?:记住[，,]?\s*)?(?:我的家|我家|家)(?:现在)?(?:在|搬到|改到)(.+)")
_HOME_REQUESTS = frozenset({"回家", "我要回家", "导航回家", "导航到家", "带我回家"})
_SONG_SETTING = re.compile(r"(?:记住[，,]?\s*)?我(?:最喜欢的歌是|最喜欢听?|喜欢听?)(?:歌手)?(?:([^《》]+?)的)?《([^《》]+)》")
_FAVORITE = re.compile(r"(?:请|帮我|我想)?(?:播放|听|放)\s*我(?:最)?喜欢的(?:那首)?歌(?:曲)?")
_RECENT_PLACE = re.compile(r"(?:导航(?:到|去)|带我去|去)(?:上次|最近一次)(?:(?:去过|到过|去|到)的)?(?:那个|那家)?(.+)")
_TEMPERATURE_SETTING = re.compile(r"(?:记住[，,]?\s*)?我(夏天|冬天)?(?:喜欢|习惯)(?:把)?空调(?:调到|设为|设在|设成)?\s*([0-9]{1,3})\s*(?:度|℃|°C)")
_CONTEXT_TEMPERATURE = re.compile(r"(夏天|冬天)(?:我喜欢空调多少度|我喜欢的空调温度)")
_TEMPERATURE_QUERY = {"我喜欢空调多少度", "我喜欢的空调温度", "我平常空调调几度"}
_TEMPERATURE_APPLY = {"空调调到我喜欢的温度", "把空调调到我喜欢的温度"}
_CHOICE = re.compile(r"(?:/memory select\s+|选记忆第)([1-4])(?:个)?")
_CATEGORIES = {"all", "episode", "entity", "preference"}
_MEMORY_FRAME = "personal_choice"


def _label_song(song: dict) -> str:
    artist = f"{song['artist']}的" if song.get("artist") else ""
    album = f"（{song['album']}）" if song.get("album") else ""
    return f"{artist}《{song['title']}》{album}"


@dataclass(frozen=True)
class PersonalResult:
    message: str = ""
    command: Command | None = None
    component: str | None = None
    fields: dict = field(default_factory=dict)
    export: dict | None = None


class PersonalMemoryCommands:
    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.memory = store.personal

    @staticmethod
    def is_private(text: str) -> bool:
        value = text.strip().rstrip("。！!?？").strip()
        return (value == "/memory" or value.startswith("/memory ") or value in _HOME_REQUESTS
                or value in _TEMPERATURE_QUERY or value in _TEMPERATURE_APPLY
                or any(pattern.fullmatch(value) for pattern in
                       (_HOME_SETTING, _SONG_SETTING, _FAVORITE, _RECENT_PLACE, _TEMPERATURE_SETTING, _CONTEXT_TEMPERATURE, _CHOICE)))

    def resolve(self, session: Session, value: str, frames: dict) -> PersonalResult | None:
        if not self.is_private(value):
            return None
        if not session.scope.startswith("driver:"):
            if value in _HOME_REQUESTS:
                return PersonalResult(command=Command("start", stops=("家",)))
            return PersonalResult("请先登录司机档案再使用个人记忆。")
        if value in _HOME_REQUESTS:
            return self._home(session)
        if match := _CHOICE.fullmatch(value):
            return self._select(session, frames, int(match[1]))
        if value == "/memory" or value.startswith("/memory "):
            return self._manage(session, value)
        if match := _HOME_SETTING.fullmatch(value):
            return self._remember_home(session, match[1])
        if match := _SONG_SETTING.fullmatch(value):
            artist = match[1].strip() if match[1] else None
            return self._remember_song(session, SongRequest(match[2].strip(), artist), favorite="最喜欢" in value)
        if _FAVORITE.fullmatch(value):
            return self._favorite(session)
        if match := _RECENT_PLACE.fullmatch(value):
            return self._recent_place(session, match[1])
        if match := _TEMPERATURE_SETTING.fullmatch(value):
            return self._remember_temperature(session, match[2], context=match[1] or "default")
        if match := _CONTEXT_TEMPERATURE.fullmatch(value):
            return self._temperature(session, apply=False, context=match[1])
        return self._temperature(session, apply=value in _TEMPERATURE_APPLY)

    def resolve_home_stops(self, session: Session, command: Command) -> tuple[str, ...]:
        if "家" not in command.stops or not session.scope.startswith("driver:"):
            return command.stops
        destination = self.memory.home(session)
        if destination is None:
            return command.stops
        self.store.record_trace(session, "read", "entity", "解析个人地点别名", {"别名": "家", "依据": "司机明确设置"})
        return tuple(destination if stop == "家" else stop for stop in command.stops)

    def _home(self, session: Session) -> PersonalResult:
        destination = self.memory.home(session)
        if destination is None:
            return PersonalResult(command=Command("start", stops=("家",)))
        return PersonalResult(command=Command("start", stops=(destination,)), component="entity",
                              fields={"别名": "家", "依据": "司机明确设置"})

    def _remember_home(self, session: Session, destination: str) -> PersonalResult:
        self.memory.remember_home(session, destination)
        self.store.record_trace(session, "write", "entity", "保存个人地点别名", {"别名": "家", "来源": "司机明确设置"})
        return PersonalResult("已保存你的家的位置。说「回家」时会使用这个地点。")

    def _remember_song(self, session: Session, song: SongRequest, *, favorite: bool) -> PersonalResult:
        self.memory.remember_song(session, song, favorite=favorite)
        label = _label_song({"title": song.title, "artist": song.artist, "album": song.album})
        self.store.record_trace(session, "write", "preference", "保存明确表达的歌曲偏好", {"歌曲": label})
        return PersonalResult(f"已记住你{'最' if favorite else ''}喜欢{label}。")

    def _remember_temperature(self, session: Session, value: str, *, context: str = "default") -> PersonalResult:
        if not re.fullmatch(r"[0-9]{1,3}", value):
            raise ValueError("请输入整数温度，例如 23")
        temperature = int(value)
        validate_vehicle_action("vehicle_set_climate", {"temperature_c": temperature})
        self.memory.remember_temperature(session, temperature, context)
        self.store.record_trace(session, "write", "preference", "保存明确表达的温度偏好", {"温度": f"{temperature}°C"})
        return PersonalResult(f"已记住你的空调偏好是 {temperature}°C。")

    def _temperature(self, session: Session, *, apply: bool, context: str = "default") -> PersonalResult:
        preference = self.memory.preferred_temperature(session, context)
        if preference is None:
            return PersonalResult("暂时没有明确的空调温度偏好。可以说：我喜欢空调23度。")
        source, temperature = preference
        fields = {"温度": f"{temperature}°C", "依据": "司机明确设置" if source == "explicit" else "多次已确认的车控证据"}
        if apply and source == "explicit":
            action = VehicleAction("vehicle_set_climate", {"temperature_c": temperature})
            return PersonalResult(command=Command("vehicle_control", vehicle_actions=(action,)), component="preference", fields=fields)
        self.store.record_trace(session, "read", "preference", "找到空调温度偏好", fields)
        if source == "inferred":
            return PersonalResult(f"根据近期操作，你可能偏好 {temperature}°C。可以说「空调调到{temperature}度」确认调整。")
        return PersonalResult(f"你明确保存的空调偏好是 {temperature}°C。")

    def _favorite(self, session: Session) -> PersonalResult:
        source, options = self.memory.preferred_songs(session)
        if not options:
            return PersonalResult("还没有保存你喜欢的歌。可以说：我最喜欢孙燕姿的《遇见》。")
        if len(options) == 1 and source == "explicit":
            return self._song_command(options[0], source)
        prompt = "有多首你明确喜欢的歌" if source == "explicit" else "根据多次已确认的播放，有这些候选"
        return self._offer(session, "song", [(item["id"], _label_song(item["attributes"])) for item in options[:4]], prompt)

    def _recent_place(self, session: Session, query: str) -> PersonalResult:
        choices = self.memory.latest_places(session, query.strip())
        if not choices:
            return PersonalResult("暂时找不到匹配的已确认到访。请告诉我地点名称。")
        approximate = choices[0].get("approximate", False)
        if len(choices) == 1 and not approximate:
            return self._visit_command(session, choices[0])
        labels = []
        for item in choices:
            label = self.memory.visible_place(session, item["label"], item["destination"])
            alias = place_label(item["destination"])
            if label not in {alias, "家"} and alias != item["label"] and alias == item["destination"]:
                label += f" · {alias}"
            labels.append((item["id"], f"{label}（{_date(item['occurred_at'])} 到访）"))
        prompt = "找到名称相近的到访记录" if approximate else "找到多个同名地点"
        return self._offer(session, "place", labels, prompt)

    def _offer(self, session: Session, kind: str, choices: list[tuple[str, str]], prompt: str) -> PersonalResult:
        self.store.set_frame(session, _MEMORY_FRAME, {"kind": kind, "ids": [item[0] for item in choices]})
        lines = [f"{prompt}，你要选哪一个？"]
        lines.extend(f"{index}. {label}" for index, (_, label) in enumerate(choices, 1))
        lines.append("请说「选记忆第1个」或对应编号。")
        return PersonalResult("\n".join(lines))

    def _select(self, session: Session, frames: dict, number: int) -> PersonalResult:
        frame = frames.get(_MEMORY_FRAME)
        if frame is None:
            return PersonalResult("个人记忆候选已过期，请重新查询。")
        if number > len(frame["ids"]):
            return PersonalResult("该编号不在候选范围内。")
        item_id = frame["ids"][number - 1]
        if frame["kind"] == "place":
            item = self.memory.visit(session, item_id)
            result = self._visit_command(session, item) if item else None
        else:
            source, options = self.memory.preferred_songs(session)
            item = next((candidate for candidate in options if candidate["id"] == item_id), None)
            result = self._song_command(item, source) if item else None
        self.store.consume_frame(session, _MEMORY_FRAME, frame)
        return result or PersonalResult("这条记忆已变化，请重新查询。")

    def _visit_command(self, session: Session, visit: dict) -> PersonalResult:
        label = self.memory.visible_place(session, visit["label"], visit["destination"])
        return PersonalResult(command=Command("start", stops=(visit["destination"],)), component="episode",
                              fields={"地点": label, "到访日期": _date(visit["occurred_at"]),
                                      "依据": "导航已确认到访"})

    @staticmethod
    def _song_command(item: dict, source: str) -> PersonalResult:
        song = item["attributes"]
        return PersonalResult(command=Command("media_play_song", song=SongRequest(**song)), component="preference",
                              fields={"歌曲": _label_song(song), "依据": "司机明确设置" if source == "explicit" else "司机选中播放候选"})

    def _manage(self, session: Session, text: str) -> PersonalResult:
        try:
            _, *parts = shlex.split(text)
        except ValueError as error:
            raise ValueError("请检查记忆命令的引号是否闭合") from error
        if not parts:
            return PersonalResult(self._format_entries(self.memory.entries(session)[:12]))
        name, *params = parts
        if name == "list" and len(params) <= 1 and (not params or params[0] in _CATEGORIES):
            return PersonalResult(self._format_entries(self.memory.entries(session, params[0] if params else "all")[:12]))
        if name == "search":
            query, since, until = self._search_args(params)
            return PersonalResult(self._format_entries(self.memory.search(session, query, since=since, until=until)))
        if name == "export" and not params:
            return PersonalResult("已生成你的个人记忆导出。", export=self.memory.export(session))
        if name == "forget" and len(params) == 1:
            if category := self.memory.forget(session, params[0]):
                self.store.record_trace(session, "write", category, "删除个人记忆记录", {})
                return PersonalResult("已删除这条个人记忆及其关联检索数据。")
            return PersonalResult("找不到这条个人记忆，请核对编号。")
        if name == "home" and params:
            return self._remember_home(session, " ".join(params))
        if name == "favorite" and 1 <= len(params) <= 3:
            return self._remember_song(session, SongRequest(*params), favorite=True)
        if name == "alias" and len(params) >= 2:
            self.memory.remember_alias(session, params[0], " ".join(params[1:]))
            self.store.record_trace(session, "write", "entity", "保存实体别名", {})
            return PersonalResult("已保存别名。")
        if name == "temperature" and len(params) == 1:
            return self._remember_temperature(session, params[0])
        raise ValueError("可用记忆命令：/memory list|search|home|alias|favorite|temperature|forget|export")

    @staticmethod
    def _search_args(params: list[str]) -> tuple[str, float | None, float | None]:
        words = []
        dates = {}
        for item in params:
            if item.startswith(("from=", "before=")):
                name, value = item.split("=", 1)
                if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                    raise ValueError("日期请使用 YYYY-MM-DD 格式")
                dates[name] = datetime.fromisoformat(value).replace(tzinfo=timezone.utc).timestamp()
            else:
                words.append(item)
        since, until = dates.get("from"), dates.get("before")
        if since is not None and until is not None and since >= until:
            raise ValueError("起始日期需要早于结束日期")
        return " ".join(words), since, until

    @staticmethod
    def _format_entries(items: list[dict]) -> str:
        lines = []
        for item in items:
            if item["category"] == "episode":
                description = f"情景 · {_date(item['occurred_at'])} · {item['summary']}"
            elif item["category"] == "entity":
                description = f"实体 · {item['label']}"
                aliases = [alias for alias in item["aliases"] if alias != item["label"]]
                if aliases:
                    description += f" · 别名 {'、'.join(aliases)}"
            else:
                label = _label_song(item["song"]) if "song" in item else f"空调 {item['value']}°C"
                if item["slot"] in {"夏天", "冬天"}:
                    label = f"{item['slot']} · {label}"
                if item["source"] == "inferred":
                    label = f"推断 · {label}（{item['observations']} 次确认）"
                description = f"偏好 · {label}"
            lines.append(f"{description} [{item['id']}]")
        return "\n".join(lines) or "没有符合条件的个人记忆。"


def _date(timestamp: float) -> str:
    return datetime.fromtimestamp(timestamp, timezone.utc).date().isoformat()
