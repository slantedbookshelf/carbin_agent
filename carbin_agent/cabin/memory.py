"""Working-memory entry point for the offline cabin prototype."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import asdict
import re

from ..adapters.model_api import ModelAPIError
from ..adapters.memory_store import MemoryStore, RunLeaseLost, Session
from ..adapters.sqlite_store import StoreConflict
from ..agents.views import LeadView
from .conversation import ConversationTurn
from .domain import Command, SongRequest, VehicleAction
from .intent import ContextTarget, Intent, IntentBatch, IntentContext
from .intent_compat import guard_batch, pending_song_answer, pending_temperature_answer, to_command
from .media import MediaCommands
from .personal_memory import PersonalMemoryCommands, PersonalResult
from .vehicle import MAX_TEMPERATURE_C, MIN_TEMPERATURE_C, validate_vehicle_action
from .workflow import CabinCommands, Submission, TripWorkflow, _intent_reply, format_trip, intent_failure, media_action_status


_THERMAL_FEEDBACK = r"(?:我)?(?:还是|仍然|现在)?(?:感觉|觉得)?(?:有点|有些|稍微|太)?(?:冷|凉|热|暖)(?:了)?"
_NAVIGATION_COMMANDS = {"start", "arrive", "cancel", "status", "replace_stop"}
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
            if tool == "media_search_song":
                return {"status": "found" if candidates else "song_not_found", "candidates": [
                    {"id": key, "title": self.songs[key][0], "album": self.songs[key][2],
                     "artists": [self.songs[key][1]]} for key in candidates
                ]}
            if reference not in self.songs:
                return {"status": "song_not_found"}
            self.playing = reference
            return {"status": "submitted"}

        yield call


class MemoryManager:
    def __init__(self, store: MemoryStore, commands: CabinCommands, workflow: TripWorkflow) -> None:
        self.store = store
        self.commands = commands
        self.workflow = workflow
        self._simulated_music = None
        if commands.media is None:
            self._simulated_music = SimulatedMusic()
            self.media = MediaCommands(self._simulated_music.connect, store, simulated=True)
        else:
            self.media = commands.media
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
                if turn.intent_result is not None:
                    response["intent_result"] = turn.intent_result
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
        if personal is None and (version := frames.get("song_version")):
            pending = self.store.get_media_choice(version["token"])
            if pending and (re.fullmatch(r"(?:选|播放|就播)?\s*第\s*[1-9一二三四][0-9]*\s*(?:个|首|版)", value)
                            or any(item["album"].casefold() == value.strip("《》").casefold() for item in pending["versions"])):
                return await self._play(session, turn=turn, choice=text, frames=frames)
        pending_temperature = frames.get(_TEMPERATURE_FRAME)
        batch = None
        legacy = None
        item = None
        semantic_route = False
        expected_vehicle_revision = None
        with turn.step("识别意图") as node:
            context = self._intent_context(session, frames, current, turn) if personal is None else None
            temperature_answer = pending_temperature_answer(text, context)
            song_answer = pending_song_answer(text, context)
            if personal:
                command = personal.command
            elif temperature_answer is not None:
                batch = temperature_answer
                answer, = batch.intents
                if "temperature_c" in answer.invalid_slots:
                    raise ValueError(f"空调温度需要是 {MIN_TEMPERATURE_C}–{MAX_TEMPERATURE_C}°C 的整数")
                command = to_command(batch) or Command("unknown")
            elif song_answer is not None:
                batch = song_answer
                command = to_command(batch) or Command("unknown")
            elif value in _CONTINUE or value in {"暂停导航", "恢复任务", "取消询问"} or _DISTANCE.fullmatch(value):
                command = Command("unknown")
            else:
                try:
                    batch, legacy = await asyncio.wait_for(
                        self.commands.lead.understand(text, LeadView.from_trip(trip), context),
                        timeout=self.commands.model_timeout,
                    )
                except (ModelAPIError, TimeoutError, ConnectionError) as error:
                    failure = intent_failure(error).summary()
                    node["intent_result"] = turn.intent_result = failure
                    node.update(status="failed", error=failure["error_code"])
                    return self._reply("暂时没能理解这条请求，请再说一次。") | {"dialogue_failed": True}
                batch = guard_batch(batch, text)
                semantic_route = legacy is None
                if (
                    self._simulated_music is not None and legacy is not None and legacy.kind == "unknown"
                    and (song := frames.get("song_title")) is not None
                ):
                    artist = song.get("artist")
                    titles = tuple(title for title, singer, _ in self._simulated_music.songs.values()
                                   if not artist or singer == artist)
                    batch = pending_song_answer(text, context, known_titles=titles) or batch
                command = to_command(batch, legacy) or Command("unknown")
            node["output"] = {"intent": command.kind}
            if batch is not None:
                node["intent_result"] = turn.intent_result = batch.summary()
                if len(batch.intents) == 1:
                    item, = batch.intents
            if temperature_answer is not None:
                node["output"].update(dialogue_act="answer", domain="vehicle", action=answer.action)
        self.store.require_session(session)

        if batch is not None and self.commands.is_worker_batch(batch, command if command.kind != "unknown" else None):
            return await self._execute_batch(session, turn, batch, expected_run_id)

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
        if value in _CONTINUE or (
            item and item.action == "navigation.continue" and item.actionability == "ready"
            and item.context_relation.target == "active_navigation"
        ):
            return self._continue_navigation(session, current, expected_run_id)
        if progress := re.fullmatch(r"/progress\s+([0-9]{1,7})", value):
            self.store.set_simulated_distance(session, self._navigation_id(current), int(progress[1]), expected_run_id)
            return self._reply(f"已录入模拟导航进度，剩余 {progress[1]} 米。")
        if value == "/distance" or _DISTANCE.fullmatch(value):
            if current:
                self.store.record_navigation_match(session, current, "距离查询指向当前导航路段")
            if current and current["reason"] == "continue":
                return self._reply("已到达当前站点，下一段尚未开始。", current["task_id"])
            async def read_scope(arguments: dict) -> dict:
                task_id = arguments["task_id"]
                return {"distance_m": self.store.distance(session, task_id) if task_id else None}

            result = await self.commands.execution.invoke(
                "navigation_get_distance", {"task_id": current["task_id"] if current else None}, read_scope,
                turn=turn, label="读取导航进度",
                check=lambda result: result.get("distance_m") is None
                or (type(result["distance_m"]) is int and result["distance_m"] >= 0),
            )
            distance = result["distance_m"]
            if distance is not None:
                self.store.record_trace(session, "live", "navigation", "读取模拟导航进度", {"剩余距离": f"{distance} 米"},
                                        task_id=current["task_id"])
            return self._reply(f"模拟导航当前剩余 {distance} 米。" if distance is not None else "当前无法核实剩余距离。",
                               current["task_id"] if current else None)

        if command.kind != "start" and not semantic_route and re.fullmatch(r"先去[^，,]+[，,]再(?:去|回)[^，,]+", value):
            parts = re.split(r"[，,]再", value, maxsplit=1)
            command = Command("start", stops=(parts[0][2:], parts[1][1:]))
        if command.kind in _NAVIGATION_COMMANDS:
            return await self._navigation_command(session, turn, command, trip, current, navigation, expected_run_id, personal)
        if command.kind == "weather":
            return self._submission(await self.commands.weather(command.stop, trip, turn))
        if command.kind == "chat":
            return self._submission(await self.commands._reply_chat(text, turn))
        if command.kind == "knowledge_search":
            result = await self.commands.answer_knowledge(text, turn, follow_up=command.knowledge_follow_up)
            return self._submission(result)
        if command.kind == "vehicle_status":
            return self._submission(await self.commands._get_vehicle(command.vehicle_field, turn))
        if item and item.execution_intent == "negated":
            if item.domain == "media":
                self._clear_music_frames(session, frames)
            elif item.domain == "vehicle" and pending_temperature is not None:
                self.store.drop_frame(session, _TEMPERATURE_FRAME, expected=pending_temperature)
            return self._reply(_intent_reply(batch))
        if command.kind == "clarify" and command.clarification == _TEMPERATURE_FRAME:
            self.store.set_frame(session, _TEMPERATURE_FRAME, {"source_turn_id": turn.turn_id, "from_feedback": False},
                                 expected=pending_temperature)
            return self._reply("想把空调调到多少度？")
        if item and item.action in {"vehicle.climate.adjust_comfort", "vehicle.climate.adjust_temperature"}:
            if item.actionability == "need_clarification" and item.reason_code in {"implicit_confirmation", "missing_slots"}:
                if pending_temperature is None or pending_temperature.get("from_feedback") or item.action.endswith(".adjust_temperature"):
                    direction = item.slots.get("direction") if item.action.endswith(".adjust_temperature") else None
                    self.store.set_frame(session, _TEMPERATURE_FRAME, {
                        "source_turn_id": turn.turn_id, "from_feedback": True,
                        **({"direction": direction} if direction else {}),
                    }, expected=pending_temperature)
                return self._reply(_intent_reply(batch))
            if item.action == "vehicle.climate.adjust_temperature" and item.actionability == "ready":
                delta = item.slots["delta_c"] * (-1 if item.slots["direction"] == "cooler" else 1)
                action, state = await self.commands._relative_temperature(delta, turn)
                expected_vehicle_revision = state["revision"]
                self.store.record_trace(session, "live", "vehicle", "读取当前空调目标温度", {
                    "当前目标温度": f"{state['climate']['temperature_c']}°C",
                    "本轮目标温度": f"{action.arguments['temperature_c']}°C",
                })
                command = Command("vehicle_control", vehicle_actions=(action,))
        if command.kind == "unknown" and not semantic_route and (not item or item.resolution_status == "unresolved"):
            temperature = _TEMPERATURE_ADJUSTMENT.fullmatch(value)
            relative = _RELATIVE_TEMPERATURE.fullmatch(value)
            if temperature or relative:
                explicit_target = relative is not None and relative["target"] is not None
                needs_focus = not explicit_target and pending_temperature is None
                if needs_focus and not self.store.use_vehicle_focus(session, "climate.temperature_c"):
                    return self._reply("你想调整哪个设备的温度？")
                if relative:
                    direction, amount = relative["direction"], relative["amount"]
                    degrees = int(amount) if amount.isascii() else _CHINESE_DEGREES[amount]
                    change = -degrees if direction in _LOWER_TEMPERATURE else degrees
                    relative_action, state = await self.commands._relative_temperature(change, turn)
                    current_temperature = state["climate"]["temperature_c"]
                    target_temperature = relative_action.arguments["temperature_c"]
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
        if command.kind == "vehicle_control":
            if item and item.context_relation.target == "recent_climate" and not self.store.use_vehicle_focus(
                session, "climate.temperature_c", expected_turn_id=item.context_relation.target_id,
            ):
                return self._reply("空调上下文已变化，请明确说出要调整的设备。")
            if item and item.context_relation.target == "pending_climate":
                for action in command.vehicle_actions:
                    validate_vehicle_action(action.tool, action.arguments)
                self.store.consume_frame(session, _TEMPERATURE_FRAME, pending_temperature)
            self._trace_personal_use(session, personal)
            response = await self.commands._apply_vehicle(command, expected_revision=expected_vehicle_revision, turn=turn)
            self._remember_vehicle(session, turn, response, pending_temperature)
            return self._submission(response)
        if command.kind == "media_play_song" and command.song:
            return await self._play(session, turn=turn, song=command.song, frames=frames, personal=personal,
                                    from_frame=bool(item and item.context_relation.target == "pending_song"))
        if item and item.action == "media.play" and item.actionability == "need_clarification" and item.reason_code in {
            "implicit_confirmation", "missing_slots",
        }:
            self._remember_song_question(session, turn, item, frames)
            return self._reply(_intent_reply(batch))
        if batch is not None and (semantic_route or item and item.resolution_status != "unresolved"):
            return self._reply(_intent_reply(batch))
        return self._reply("可以告诉我想去哪、听哪首歌或怎么调整空调。输入 /tasks 可查看待办任务。")

    async def _execute_batch(
        self, session: Session, turn: ConversationTurn, batch: IntentBatch, expected_run_id: str | None,
    ) -> dict:
        async def execute(intent: Intent, command: Command | None, text: str) -> Submission:
            self.store.require_session(session)
            if intent.action == "navigation.continue" and intent.actionability == "ready":
                navigation = self.store.tasks(session, active_only=True, domain="navigation")
                current = navigation[0] if navigation else None
                if not current or current["task_id"] != intent.context_relation.target_id:
                    return Submission("导航任务已变化，请重新确认是否继续。", action_status="waiting_user")
                result = self._continue_navigation(session, current, expected_run_id)
                return Submission(result["message"], result["task_id"], memory_task_id=result["memory_task_id"])
            if command is not None and command.kind in _NAVIGATION_COMMANDS:
                navigation = self.store.tasks(session, active_only=True, domain="navigation")
                result = await self._navigation_command(session, turn, command, self.store.trip_for(session),
                                                        navigation[0] if navigation else None, navigation, expected_run_id)
                return Submission(result["message"], result["task_id"], memory_task_id=result["memory_task_id"])
            if command is not None and command.kind == "weather":
                return await self.commands.weather(command.stop, self.store.trip_for(session), turn)
            if command is not None and command.kind == "media_play_song":
                result = await self._play(session, turn=turn, song=command.song, frames=self.store.frames(session),
                                          from_frame=intent.context_relation.target == "pending_song", worker=True)
                return Submission(result["message"], action_status=result["worker_status"],
                                  memory_task_id=result["memory_task_id"])
            if intent.context_relation.target == "recent_climate" and not self.store.use_vehicle_focus(
                session, "climate.temperature_c", expected_turn_id=intent.context_relation.target_id,
            ):
                return Submission("空调上下文已变化，请明确说出要调整的设备。", action_status="waiting_user")
            if intent.reason_code in {"missing_slots", "implicit_confirmation"}:
                frames = self.store.frames(session)
                if intent.action == "media.play":
                    self._remember_song_question(session, turn, intent, frames)
                elif intent.action in {"vehicle.climate.set_temperature", "vehicle.climate.adjust_temperature",
                                        "vehicle.climate.adjust_comfort"}:
                    self.store.set_frame(session, _TEMPERATURE_FRAME, {
                        "source_turn_id": turn.turn_id,
                        "from_feedback": intent.action != "vehicle.climate.set_temperature",
                        **({"direction": intent.slots["direction"]} if "direction" in intent.slots else {}),
                    }, expected=frames.get(_TEMPERATURE_FRAME))
                return Submission(_intent_reply(IntentBatch((intent,))), action_status="waiting_user")
            if intent.context_relation.target == "pending_climate" and intent.actionability == "ready":
                expected = self.store.frames(session).get(_TEMPERATURE_FRAME)
                if not expected or expected.get("source_turn_id") != intent.context_relation.target_id:
                    return Submission("空调上下文已变化，请明确说出要调整的设备。", action_status="waiting_user")
                self.store.consume_frame(session, _TEMPERATURE_FRAME, expected)
            return await self.commands.execute_worker_intent(intent, command, text, turn)

        pending_temperature = self.store.frames(session).get(_TEMPERATURE_FRAME)
        result = await self.commands.execute_batch(batch, turn.text, turn, execute)
        self._remember_vehicle(session, turn, result, pending_temperature)
        return self._submission(result)

    def _remember_vehicle(self, session: Session, turn: ConversationTurn, result: Submission, pending: dict | None) -> None:
        receipts = (result.vehicle_result or {}).get("receipts", [])
        if receipts:
            self.store.save_vehicle_focus(session, turn.turn_id, receipts)
            if pending is not None and any(
                "temperature_c" in receipt["arguments"]
                or (pending.get("from_feedback") and receipt["tool"] == "vehicle_set_window")
                for receipt in receipts
            ):
                self.store.drop_frame(session, _TEMPERATURE_FRAME, expected=pending)

    def _remember_song_question(self, session: Session, turn: ConversationTurn, item: Intent, frames: dict) -> None:
        if "song_version" in frames and (item.slots or item.execution_intent == "requested"):
            self._clear_music_frames(session, {"song_version": frames["song_version"]})
        pending_song = frames.get("song_title")
        source = (pending_song or {}).get("source_turn_id", turn.turn_id)
        self.store.set_frame(session, "song_title", {
            "source_turn_id": source,
            **{key: val for key, val in item.slots.items() if key in {"artist", "album", "genre"}},
        }, expected=pending_song)

    def _continue_navigation(self, session: Session, current: dict | None, expected_run_id: str | None) -> dict:
        task_id = self._navigation_id(current)
        run = self.store.continue_navigation(
            session, task_id, expected_run_id or current["run_id"], timeout_seconds=self.commands.run_timeout,
        )
        self.store.record_navigation_match(session, current, "本轮确认了等待中的续程步骤")
        return self._reply("已确认继续，正在规划下一段路线", task_id, run.task_id)

    async def _navigation_command(
        self, session: Session, turn: ConversationTurn, command: Command, trip, current, navigation,
        expected_run_id: str | None, personal: PersonalResult | None = None,
    ) -> dict:
        if command.kind == "start":
            origin = command.origin or (trip.completed[-1] if trip and trip.completed else self.commands.default_origin)
            stops = command.stops if personal else self.personal.resolve_home_stops(session, command)
            task_id, run = self.store.start_navigation(
                session, origin, stops, timeout_seconds=self.commands.run_timeout,
                experiment=self.commands.navigation_experiment(),
            )
            self._trace_personal_use(session, personal, task_id)
            return self._reply("正在规划第一段路线，每次到站后需确认是否续程。", task_id, run.task_id)
        if command.kind == "arrive":
            task_id = self._navigation_id(current)
            next_step = self.store.arrive(session, task_id, command.stop or "", expected_run_id or current["run_id"])
            self.store.record_navigation_match(session, current, "到站事件匹配已确认的路段")
            return self._reply("已到站。准备好后说“继续导航”。" if next_step else "已到达终点，导航任务已完成。", task_id)
        if command.kind == "cancel":
            task_id = self._navigation_id(current)
            run = self.store.stop_navigation(session, task_id, timeout_seconds=self.commands.run_timeout)
            self.store.record_navigation_match(session, current, "本轮请求取消当前导航")
            return self._reply("正在取消导航" if run else "已取消导航任务", task_id, run.task_id if run else None)
        if command.kind == "status":
            if current:
                self.store.record_navigation_match(session, current, "本轮查询导航任务状态")
            return self._submission(await self.commands.navigation_status(
                turn=turn, read_status=lambda: self._task_message(navigation) if current else format_trip(trip),
            ))
        if command.kind == "replace_stop":
            task_id = self._navigation_id(current)
            run = self.store.replace_stop(
                session, task_id, command.old_stop or "", command.new_stop or "", timeout_seconds=self.commands.run_timeout,
            )
            self.store.record_navigation_match(session, current, "旧站点唯一匹配任务中的待完成站点")
            return self._reply("已更新站点" if run is None else "已更新站点，正在重新规划当前路段",
                               task_id, run.task_id if run else None)
        raise ValueError(f"未知导航指令 {command.kind}")

    def _intent_context(
        self, session: Session, frames: dict, navigation: dict | None, turn: ConversationTurn,
    ) -> IntentContext:
        targets = {}
        task_facts = {}
        if knowledge := turn.intent_targets.get("recent_knowledge"):
            targets["recent_knowledge"] = ContextTarget(knowledge["action"], knowledge["target_id"], knowledge["slots"])
        if (climate := frames.get(_TEMPERATURE_FRAME)) is not None:
            slots = {"direction": climate["direction"]} if climate.get("direction") else {}
            targets["pending_climate"] = ContextTarget("vehicle.climate.set_temperature", climate.get("source_turn_id"),
                                                       slots, status="waiting_user")
        if focus := self.store.vehicle_focus(session, "climate.temperature_c"):
            receipt = self.store.vehicle_receipt(focus[1])
            if receipt is not None:
                targets["recent_climate"] = ContextTarget("vehicle.climate.set_temperature", focus[0], status="confirmed",
                                                          facts={"last_confirmed_temperature_c": receipt["arguments"]["temperature_c"]})
        if (song := frames.get("song_title")) is not None:
            targets["pending_song"] = ContextTarget("media.play", song.get("source_turn_id"), {
                key: song[key] for key in ("artist", "album", "genre") if key in song
            }, status="waiting_user")
        if navigation is not None:
            status = "waiting_user" if navigation["reason"] == "continue" else navigation["status"].lower()
            targets["active_navigation"] = ContextTarget("navigation.continue", navigation["task_id"], status=status)
            remaining = [step["goal"] for step in navigation["steps"][navigation["current_step"]:]]
            if remaining:
                task_facts["navigation"] = {"status": status, "destination": remaining[-1], "remaining": remaining}
        completed = self.store.tasks(session, domain="music", status="COMPLETED", created_session_id=session.session_id)
        if completed and self.store.clock() - completed[0]["updated_at"] <= 300:
            targets["recent_media"] = ContextTarget("media.play", completed[0]["task_id"], status="confirmed",
                                                    facts={"last_played_title": completed[0]["goal"][:128]})
        choice = self.media.choice_facts(frames.get("song_version", {}).get("token"))
        if choice:
            task_facts["media"] = choice
        return IntentContext(tuple(self.store.intent_history(session)), targets, task_facts)

    def _clear_music_frames(self, session: Session, frames: dict) -> None:
        if (version := frames.get("song_version")) and self.store.frames(session).get("song_version") == version:
            self.media.discard(version["token"])
            self.store.cancel_music_choice(session, version["task_id"])
        if (song := frames.get("song_title")) is not None:
            self.store.drop_frame(session, "song_title", expected=song)

    async def _play(self, session: Session, *, turn: ConversationTurn, song: SongRequest | None = None,
                    choice: str | None = None, frames: dict, from_frame: bool = False,
                    personal: PersonalResult | None = None, worker: bool = False) -> dict:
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
                result = await self.media.play(song, token, execution=self.commands.execution, turn=turn)
            else:
                result = await self.media.select(token, choice, execution=self.commands.execution, turn=turn)
        except BaseException:
            self.store.finish_music(session, task_id, "WAITING_EVENT", "receipt")
            raise
        if result is None:
            self.store.finish_music(session, task_id, "FAILED", "choice_invalid")
            reply = self._reply("歌曲候选已变化，请重新说一下歌名。", task_id)
            return reply | {"worker_status": "failed"} if worker else reply
        if result.selected_album is not None:
            self.store.record_trace(session, "read", "dialogue", "采用已选歌曲版本", {
                "版本": result.selected_album[:80], "匹配依据": "本轮选择唯一匹配了已保存的候选",
            }, task_id=task_id)
        status = {"playing": "COMPLETED", "submitted": "WAITING_EVENT", "choice": "WAITING_USER"}.get(result.outcome, "FAILED")
        self.store.finish_music(session, task_id, status, result.outcome, choice=result.choice, played_song=result.played_song)
        message = result.message
        if self._simulated_music is not None:
            message = message.replace("网易云", "模拟音乐服务")
        reply = self._reply(message, task_id)
        return reply | {"worker_status": media_action_status(result.outcome)} if worker else reply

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
        reply = MemoryManager._reply(result.message, result.memory_task_id, result.task_id)
        if result.worker_results:
            reply["worker_results"] = list(result.worker_results)
        if result.vehicle_result is not None:
            reply["vehicle_result"] = result.vehicle_result
        if result.summary is not None:
            reply["summary"] = result.summary.to_dict()
        if result.knowledge_sources:
            reply["knowledge_sources"] = [asdict(source) for source in result.knowledge_sources]
        if result.dialogue_failed:
            reply["dialogue_failed"] = True
        return reply
