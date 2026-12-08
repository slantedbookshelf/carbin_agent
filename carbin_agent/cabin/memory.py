"""Working-memory entry point for the offline cabin prototype."""

import asyncio
from contextlib import asynccontextmanager
import re

from ..adapters.memory_store import MemoryStore, RunLeaseLost, Session
from ..adapters.sqlite_store import StoreConflict
from ..agents.views import LeadView
from .conversation import ConversationTurn
from .domain import Command, SongRequest, VehicleAction
from .media import MediaCommands
from .personal_memory import PersonalMemoryCommands, PersonalResult
from .vehicle import validate_vehicle_action
from .workflow import CabinCommands, Submission, TripWorkflow, format_trip


_ARTIST = re.compile(r"(?:请|帮我|我想)?(?:播放|听|放)\s*([^《》，。！？、]{1,30}?)的(?:一首)?歌")
_TEMPERATURE = re.compile(r"(?:调(?:到|成)\s*)?([+-]?\d{1,3})\s*(?:度|℃|°C)?(?:吧)?")
_THERMAL_FEEDBACK = r"(?:我)?(?:还是|仍然|现在)?(?:感觉|觉得)?(?:有点|有些|稍微|太)?(?:冷|凉|热|暖)(?:了)?"
_ADJUSTMENT_PREFIX = rf"(?:{_THERMAL_FEEDBACK}\s*[，,。；;]\s*)?(?:请(?:帮我)?|帮我)?\s*(?:再\s*)?"
_ADJUSTMENT_UNIT = r"\s*(?:摄氏度|度|℃|°[cC]?)\s*(?:吧)?"
_TEMPERATURE_ADJUSTMENT = re.compile(
    _ADJUSTMENT_PREFIX
    + r"(?:调(?:到|成|至)|改(?:到|成|为)|设(?:置|定)?(?:到|成|为))\s*([+-]?\d{1,3})"
    + _ADJUSTMENT_UNIT
)
_RELATIVE_TEMPERATURE = re.compile(
    _ADJUSTMENT_PREFIX
    + r"(?:(?P<target>空调(?:目标温度|温度)?)\s*)?"
    r"(?P<direction>调高|调低|升高|降低|升|降)\s*(?P<amount>[1-9][0-9]?|[一二两三四五六七八九十])"
    + _ADJUSTMENT_UNIT
)
_CHINESE_DEGREES = dict(zip("一二三四五六七八九十", range(1, 11))) | {"两": 2}
_LOWER_TEMPERATURE = {"调低", "降低", "降"}
_TEMPERATURE_FRAME = "climate_temperature"
_DISTANCE = re.compile(r"(?:现在)?(?:还)?(?:距离|离)(?:当前)?(?:目的地|下一站)(?:还)?(?:有)?多远")
_CONTINUE = {"/continue", "继续导航", "继续行程", "购物完成，继续导航", "继续回家", "买完了，继续"}


class SimulatedMusic:
    """Small synthetic song catalog with the same call contract as MediaCommands."""

    songs = {"1": ("遇见", "孙燕姿", "The Moment"), "2": ("遇见", "孙燕姿", "现场版"),
             "3": ("天黑黑", "孙燕姿", "孙燕姿")}

    def __init__(self) -> None:
        self.playing = None

    @asynccontextmanager
    async def connect(self):
        async def call(tool: str, args: dict) -> dict:
            if tool == "media_get_state":
                if self.playing is None:
                    return {"status": "idle"}
                title, artist, album = self.songs[self.playing]
                return {"status": "playing", "title": title, "artist": artist, "album": album}
            reference = args.get("reference")
            candidates = [key for key, (title, artist, album) in self.songs.items()
                          if title == args.get("title") and args.get("artist", artist) == artist
                          and args.get("album", album) == album]
            if reference is None and len(candidates) > 1:
                return {"status": "ambiguous", "candidates": [
                    {"id": key, "album": self.songs[key][2], "artists": [self.songs[key][1]]} for key in candidates
                ]}
            reference = reference or (candidates[0] if candidates else None)
            if reference not in self.songs:
                return {"status": "song_not_found"}
            self.playing = reference
            return {"status": "submitted"}

        yield call


class MemoryManager:
    def __init__(self, store: MemoryStore, commands: CabinCommands, workflow: TripWorkflow, media=None) -> None:
        self.store = store
        self.commands = commands
        self.workflow = workflow
        self.media = media or MediaCommands(SimulatedMusic().connect, store)
        self.personal = PersonalMemoryCommands(store)
        self.turns: set[str] = set()

    def session(self, token: str | None) -> Session:
        session = self.store.session(token) if token else None
        if session is None:
            raise PermissionError("记忆会话无效或已过期，请重新建立会话")
        return session

    async def drive(self, session: Session, task_id: str, run_id: str, turn_id: str | None = None) -> None:
        token = self.store.claim_run(session, task_id, run_id)
        if token is None:
            return
        run = None
        reuse = self.store.navigation_receipt(f"{run_id}:navigation") is not None
        try:
            with self.store.navigation_claim(task_id, run_id, token):
                run = await self.workflow.execute(run_id)
        except RunLeaseLost:
            return
        finally:
            with self.store.trace_turn(session, turn_id):
                self.store.finish_run_claim(session, task_id, token, run, reused_receipt=reuse)

    async def submit(self, session: Session, text: str, request_id: str | None = None,
                     *, expected_run_id: str | None = None) -> dict:
        self.store.require_session(session)
        if request_id:
            digest_input = f"{expected_run_id or ''}\n{text}"
            created, reply = self.store.begin_request(session, request_id, digest_input)
            if not created:
                if reply and reply.get("error_type"):
                    error_type = StoreConflict if reply["error_type"] == "conflict" else ValueError
                    raise error_type(reply["message"])
                if reply and reply.get("turn_id"):
                    with self.store.trace_turn(session, reply["turn_id"]):
                        self.store.record_trace(session, "reuse", "request", "沿用原话轮处理结果",
                                                {"依据": "相同请求标识与输入内容"}, task_id=reply.get("memory_task_id"))
                return (reply or {"message": "该指令已登记，请查看当前任务状态", "task_id": None}) | {"replayed": True}
        private = self.personal.is_private(text)
        turn = ConversationTurn(self.store, session.session_id, text, stored_text="个人记忆请求" if private else None)
        turn.start()
        self.turns.add(turn.turn_id)
        try:
            with self.store.trace_turn(session, turn.turn_id):
                response = await self._dispatch(session, turn, expected_run_id)
                if not response.get("dialogue_failed"):
                    turn.finish("已处理个人记忆请求。" if private else response["message"])
            response["turn_id"] = turn.turn_id
            if private:
                response["personal_memory"] = True
            if request_id:
                cached = response
                if private:
                    cached = {key: response.get(key) for key in ("task_id", "memory_task_id", "turn_id", "personal_memory")}
                    cached["message"] = "已处理个人记忆请求。"
                self.store.finish_request(session, request_id, cached)
            return response
        except (ValueError, StoreConflict) as error:
            if request_id:
                self.store.finish_request(session, request_id, {"error_type": "conflict" if isinstance(error, StoreConflict)
                                                               else "input", "message": str(error)})
            raise
        finally:
            self.turns.discard(turn.turn_id)

    async def _dispatch(self, session: Session, turn: ConversationTurn, expected_run_id: str | None) -> dict:
        text = turn.text
        value = text.strip().rstrip("。！!?？").strip()
        frames = self.store.frames(session)
        personal = self.personal.resolve(session, value, frames)
        if personal and personal.command is None:
            response = self._reply(personal.message)
            if personal.export is not None:
                response["memory_export"] = personal.export
            return response
        navigation = self.store.tasks(session, active_only=True, domain="navigation")
        current = navigation[0] if navigation else None
        trip = self.store.trip_for(session)
        with turn.step("识别意图") as node:
            command = personal.command if personal else await asyncio.wait_for(
                self.commands.lead.interpret(text, LeadView.from_trip(trip)), timeout=self.commands.model_timeout,
            )
            node["output"] = {"intent": command.kind}
        self.store.require_session(session)

        if value == "/tasks":
            tasks = self.store.tasks(session, active_only=True)
            for task in tasks:
                self.store.record_trace(session, "read", "task", "列出活跃任务",
                                        {"任务领域": "导航" if task["domain"] == "navigation" else "音乐",
                                         "任务版本": task["version"]}, task_id=task["task_id"])
            return self._reply(self._task_message(tasks))
        if value == "/cancel-dialogue" or value == "取消询问":
            self._clear_music_frames(session, frames)
            for kind in frames:
                if kind not in {"song_title", "song_version"}:
                    self.store.drop_frame(session, kind)
            return self._reply("已取消当前待回复事项")
        if value == "/pause" or value == "暂停导航":
            self.store.pause_navigation(session, self._navigation_id(current))
            self.store.record_navigation_match(session, current, "本轮请求暂停导航")
            return self._reply("已暂停任务，当前生效路线保持有效。输入 /resume 恢复任务。")
        if value == "/resume" or value == "恢复任务":
            task_id = self._navigation_id(current)
            run_id = self.store.resume_navigation(session, task_id)
            self.store.record_navigation_match(session, current, "本轮请求恢复导航任务")
            return self._reply("已核对导航任务，请查看当前路段状态", task_id, run_id)
        if value in _CONTINUE:
            task_id = self._navigation_id(current)
            run = self.store.continue_navigation(session, task_id, expected_run_id)
            self.store.record_navigation_match(session, current, "本轮确认了等待中的续程步骤")
            return self._reply("已确认继续，正在规划下一段路线", task_id, run.task_id)
        if progress := re.fullmatch(r"/progress\s+([0-9]{1,7})", value):
            self.store.set_simulated_distance(session, self._navigation_id(current), int(progress[1]), expected_run_id)
            return self._reply(f"已录入模拟导航进度，剩余 {progress[1]} 米。")
        if value == "/distance" or _DISTANCE.fullmatch(value):
            if current:
                self.store.record_navigation_match(session, current, "距离查询指向当前导航路段")
            if current and current["reason"] == "continue":
                return self._reply("已到达当前站点，下一段尚未开始。", current["task_id"])
            distance = self.store.distance(session, current["task_id"]) if current else None
            if distance is not None:
                self.store.record_trace(session, "live", "navigation", "读取模拟导航进度", {"剩余距离": f"{distance} 米"},
                                        task_id=current["task_id"])
            return self._reply(f"模拟导航当前剩余 {distance} 米。" if distance is not None else "当前无法核实剩余距离。",
                               current["task_id"] if current else None)

        if command.kind == "start" or re.fullmatch(r"先去[^，,]+[，,]再(?:去|回)[^，,]+", value):
            if command.kind != "start":
                parts = re.split(r"[，,]再", value, maxsplit=1)
                command = Command("start", stops=(parts[0][2:], parts[1][1:]))
            origin = command.origin or (trip.completed[-1] if trip and trip.completed else self.commands.default_origin)
            stops = command.stops if personal else self.personal.resolve_home_stops(session, command)
            task_id, run = self.store.start_navigation(session, origin, stops)
            self._trace_personal_use(session, personal, task_id)
            return self._reply("正在规划第一段路线，每次到站后需确认是否续程。", task_id, run.task_id)
        if command.kind == "arrive":
            task_id = self._navigation_id(current)
            next_step = self.store.arrive(session, task_id, command.stop or "", expected_run_id or current["run_id"])
            self.store.record_navigation_match(session, current, "到站事件匹配已确认的路段")
            return self._reply("已到站。准备好后说“继续导航”。" if next_step else "已到达终点，导航任务已完成。", task_id)
        if command.kind == "cancel":
            task_id = self._navigation_id(current)
            run = self.store.stop_navigation(session, task_id)
            self.store.record_navigation_match(session, current, "本轮请求取消当前导航")
            return self._reply("正在取消导航" if run else "已取消导航任务", task_id, run.task_id if run else None)
        if command.kind == "status":
            if current:
                self.store.record_navigation_match(session, current, "本轮查询导航任务状态")
            return self._reply(self._task_message(navigation) if current else format_trip(trip))
        if command.kind == "replace_stop":
            task_id = self._navigation_id(current)
            run = self.store.replace_stop(session, task_id, command.old_stop or "", command.new_stop or "")
            self.store.record_navigation_match(session, current, "旧站点唯一匹配任务中的待完成站点")
            return self._reply("已更新站点" if run is None else "已更新站点，正在重新规划当前路段",
                               task_id, run.task_id if run else None)
        if command.kind == "weather":
            return self._submission(await self.commands.weather(command.stop, trip))
        if command.kind == "chat":
            return self._submission(await self.commands._reply_chat(text, turn))
        if command.kind == "vehicle_status":
            return self._submission(await self.commands._get_vehicle(command.vehicle_field))
        if command.kind == "clarify" and command.clarification == _TEMPERATURE_FRAME:
            self.store.set_frame(session, _TEMPERATURE_FRAME, {})
            return self._reply("想把空调调到多少度？")
        expected_vehicle_revision = None
        if command.kind == "unknown":
            pending_temperature = frames.get(_TEMPERATURE_FRAME)
            temperature = _TEMPERATURE_ADJUSTMENT.fullmatch(value)
            relative = _RELATIVE_TEMPERATURE.fullmatch(value)
            if temperature is None and pending_temperature is not None:
                temperature = _TEMPERATURE.fullmatch(value)
            if temperature or relative:
                explicit_target = relative is not None and relative["target"] is not None
                needs_focus = not explicit_target and pending_temperature is None
                if needs_focus and not self.store.use_vehicle_focus(session, "climate.temperature_c"):
                    return self._reply("你想调整哪个设备的温度？")
                if relative:
                    direction, amount = relative["direction"], relative["amount"]
                    degrees = int(amount) if amount.isascii() else _CHINESE_DEGREES[amount]
                    change = -degrees if direction in _LOWER_TEMPERATURE else degrees
                    state = await self.commands._read_tool("vehicle_get_state", {})
                    current_temperature = state["climate"]["temperature_c"]
                    target_temperature = current_temperature + change
                    expected_vehicle_revision = state["revision"]
                    self.store.record_trace(session, "live", "vehicle", "读取当前空调目标温度", {
                        "当前目标温度": f"{current_temperature}°C", "本轮目标温度": f"{target_temperature}°C",
                    })
                else:
                    target_temperature = int(temperature[1])
                action = VehicleAction("vehicle_set_climate", {"temperature_c": target_temperature})
                if pending_temperature is not None:
                    validate_vehicle_action(action.tool, action.arguments)
                    self.store.consume_frame(session, _TEMPERATURE_FRAME, pending_temperature)
                command = Command("vehicle_control", vehicle_actions=(action,))
            elif re.fullmatch(_THERMAL_FEEDBACK, value):
                return self._reply("如果想调空调，可以告诉我目标温度。")
        if command.kind == "vehicle_control":
            self._trace_personal_use(session, personal)
            response = await self.commands._apply_vehicle(command, expected_revision=expected_vehicle_revision)
            receipts = (response.vehicle_result or {}).get("receipts", [])
            if receipts:
                self.store.save_vehicle_focus(session, turn.turn_id, receipts)
                if any("temperature_c" in receipt["arguments"] for receipt in receipts):
                    self.store.drop_frame(session, _TEMPERATURE_FRAME)
            return self._submission(response)
        if command.kind == "media_play_song" and command.song:
            return await self._play(session, song=command.song, frames=frames, personal=personal)
        if artist := _ARTIST.fullmatch(value):
            self._clear_music_frames(session, frames)
            self.store.set_frame(session, "song_title", {"artist": artist[1].strip()})
            return self._reply(f"你想听{artist[1].strip()}的哪一首？")
        if command.kind == "unknown" and "song_title" in frames:
            title = value.removeprefix("歌名是").strip(" 《》")
            artist = frames["song_title"]["artist"]
            known_title = any((song, singer) == (title, artist) for song, singer, _ in SimulatedMusic.songs.values())
            if known_title or (title and value.startswith(("歌名是", "《"))):
                return await self._play(session, song=SongRequest(title, artist), frames=frames, from_frame=True)
        if command.kind == "unknown" and "song_version" in frames:
            token = frames["song_version"]["token"]
            pending = self.store.get_media_choice(token)
            if pending and (re.fullmatch(r"(?:选|播放|就播)?\s*第\s*[1-9一二三四][0-9]*\s*(?:个|首|版)", value)
                            or any(item["album"].casefold() == value.strip("《》").casefold() for item in pending["versions"])):
                return await self._play(session, choice=text, frames=frames)
        return self._reply("可以告诉我想去哪、听哪首歌或怎么调整空调。输入 /tasks 可查看待办任务。")

    def _clear_music_frames(self, session: Session, frames: dict) -> None:
        if "song_version" in frames:
            self.media.discard(frames["song_version"]["token"])
            self.store.cancel_music_choice(session, frames["song_version"]["task_id"])
        self.store.drop_frame(session, "song_title")

    async def _play(self, session: Session, *, song: SongRequest | None = None,
                    choice: str | None = None, frames: dict, from_frame: bool = False,
                    personal: PersonalResult | None = None) -> dict:
        version = frames.get("song_version", {})
        token = version.get("token")
        if song and version:
            self.store.cancel_music_choice(session, version["task_id"])
        if song and not from_frame:
            self.store.drop_frame(session, "song_title")
        frame = ("song_title" if from_frame else None) if song else "song_version"
        task_id = self.store.begin_music(session, song.title if song else "歌曲版本选择",
                                         frame=frame, expected=frames.get(frame))
        self._trace_personal_use(session, personal, task_id)
        try:
            if song:
                result = await self.media.play(song, token)
            else:
                result = await self.media.select(token, choice)
        except BaseException:
            self.store.finish_music(session, task_id, "WAITING_EVENT", "receipt")
            raise
        if result is None:
            self.store.finish_music(session, task_id, "FAILED", "choice_invalid")
            return self._reply("歌曲候选已变化，请重新说一下歌名。", task_id)
        if result.selected_album is not None:
            self.store.record_trace(session, "read", "dialogue", "采用已选歌曲版本", {
                "版本": result.selected_album[:80], "匹配依据": "本轮选择唯一匹配了已保存的候选",
            }, task_id=task_id)
        status = {"playing": "COMPLETED", "submitted": "WAITING_EVENT", "choice": "WAITING_USER"}.get(result.outcome, "FAILED")
        self.store.finish_music(session, task_id, status, result.outcome, choice=result.choice, played_song=result.played_song)
        return self._reply(result.message.replace("网易云", "模拟音乐服务"), task_id)

    def _trace_personal_use(self, session: Session, result: PersonalResult | None, task_id: str | None = None) -> None:
        if result and result.component:
            self.store.record_trace(session, "read", result.component, "采用个人记忆", result.fields, task_id=task_id)

    @staticmethod
    def _navigation_id(task: dict | None) -> str:
        if task is None:
            raise ValueError("当前会话没有活跃导航任务")
        return task["task_id"]

    @staticmethod
    def _task_message(tasks: list[dict]) -> str:
        labels = {"RUNNING": "执行中", "WAITING_EVENT": "等待外部结果", "WAITING_USER": "等待确认", "PAUSED": "已暂停"}
        return "\n".join(f"{task['goal']} · {labels.get(task['status'], task['status'])}"
                         + (" · 输入 /continue 续程" if task["reason"] == "continue" else "")
                         for task in tasks) or "当前没有活跃任务。"

    @staticmethod
    def _reply(message: str, task_id: str | None = None, run_id: str | None = None) -> dict:
        return {"message": message, "task_id": run_id, "memory_task_id": task_id}

    @staticmethod
    def _submission(result: Submission) -> dict:
        reply = MemoryManager._reply(result.message)
        if result.vehicle_result is not None:
            reply["vehicle_result"] = result.vehicle_result
        if result.summary is not None:
            reply["summary"] = result.summary.to_dict()
        if result.dialogue_failed:
            reply["dialogue_failed"] = True
        return reply
