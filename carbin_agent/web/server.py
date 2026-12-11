"""Loopback web interface for the cabin workflow."""

import asyncio
from collections.abc import Awaitable, Callable
from concurrent.futures import CancelledError
from dataclasses import asdict
from hmac import compare_digest
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import socket
from typing import Any
from urllib.parse import parse_qs
from uuid import uuid4

from ..adapters.model_api import ModelAPIError
from ..adapters.memory_store import MemoryStore, Session
from ..adapters.sqlite_store import Run, SqliteStore, StoreConflict, TERMINAL_RUN_STATUSES
from ..agents.experiment import ExperimentConfig
from ..agents.roles import ModelPort
from ..agents.tools import MapProvider
from ..bootstrap import build, build_memory
from ..cabin.conversation import ConversationTurn
from ..cabin.knowledge import KnowledgeSearch
from ..cabin.media import MediaCommands
from ..cabin.navigation_summary import summarize_navigation
from ..cabin.task_trace import build_task_nodes
from ..cabin.tool_trace import conversation_tool_calls
from ..mcp.media_client import connect_media
from ..skills.evolution import SkillStore


_FRONTEND = Path(__file__).with_name("frontend")
_ASSETS = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/favicon.png": ("favicon.png", "image/png"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/map.js": ("map.js", "text/javascript; charset=utf-8"),
}
_MAX_BODY_BYTES = 16_384
_MAX_COMMAND_LENGTH = 1_000
_EVENT_LIMIT = 80
_CONVERSATION_ID = re.compile(r"[0-9a-f]{32}")
_CONTENT_SECURITY_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self'; "
    "object-src 'none'; base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
)


class _WebUnavailable(RuntimeError):
    pass


class _CabinApplication:
    """Own workflow tasks and their SQLite connection on the CLI event loop."""

    def __init__(
        self,
        store: SqliteStore,
        model: ModelPort,
        *,
        backend: str,
        model_timeout: float,
        run_timeout: float,
        map_provider: MapProvider | None = None,
        default_origin: str = "公司",
        demo_mode: bool = False,
        skills: SkillStore | None = None,
        media: MediaCommands | None = None,
        memory_driver: str | None = None,
        memory_key: str | None = None,
        experiment: ExperimentConfig | None = None,
        knowledge: KnowledgeSearch | None = None,
    ) -> None:
        self.store = store
        self.backend = backend
        self.navigation_provider = "amap" if map_provider is not None else "simulated"
        self.navigation_origin = default_origin
        self.memory = None
        if isinstance(store, MemoryStore):
            self.memory = build_memory(
                store, model, model_timeout=model_timeout, run_timeout=run_timeout,
                map_provider=map_provider, default_origin=default_origin, skills=skills, media=media, experiment=experiment,
                knowledge=knowledge,
            )
            self.commands, self.workflow = self.memory.commands, self.memory.workflow
        else:
            self.commands, self.workflow = build(
                store, model, model_timeout=model_timeout, run_timeout=run_timeout,
                map_provider=map_provider, default_origin=default_origin, skills=skills, media=media, experiment=experiment,
                knowledge=knowledge,
            )
        self._requests: set[asyncio.Task] = set()
        self._runs: dict[str, asyncio.Task] = {}
        self._turns: set[str] = set()
        self.demo_generation = uuid4().hex if demo_mode else None
        self._reset_task: asyncio.Task | None = None
        self._closing = False
        self.memory_driver = memory_driver
        self.memory_key = memory_key

    async def invoke(
        self, action: Callable[..., Awaitable[dict]], *arguments: Any, demo_generation: object = None,
    ) -> dict:
        if self._closing:
            raise _WebUnavailable
        if self._reset_task is not None:
            raise StoreConflict("正在重置演示场景，请稍后重试")
        if self.demo_generation is not None and action != self.state and demo_generation != self.demo_generation:
            raise StoreConflict("演示场景已更新，请刷新状态后重试")
        request = asyncio.current_task()
        self._requests.add(request)
        try:
            return await action(*arguments)
        finally:
            self._requests.discard(request)

    async def state(self, conversation_id: str | None = None, token: str | None = None) -> dict:
        session = None
        new_token = None
        if self.memory:
            if token:
                session = self.memory.session(token)
            else:
                session, new_token = self.memory.store.open_session()
            conversation_id = session.session_id
            for expired, task_id in self.memory.store.expire_tasks():
                run = self.memory.store.stop_navigation(
                    expired, task_id, expired=True, timeout_seconds=self.commands.run_timeout,
                )
                if run:
                    self._schedule_memory(expired, task_id, run.task_id)
        with self.store.read_snapshot():
            trip = self.memory.store.trip_for(session) if self.memory else self.store.get_trip()
            run = self.store.latest_run(trip.trip_id) if trip else None
            summary = summarize_navigation(self.store, run) if run else None
            events = self.store.get_events(run.task_id) if run else []
            nodes = build_task_nodes(
                self.store, run, summary, events=events, active=run.task_id in self._runs,
            ) if run else []
            conversation_nodes = self.store.conversation_nodes(conversation_id) if conversation_id else []
            for node in conversation_nodes:
                if node["status"] == "running" and node["turn_id"] not in (self.memory.turns if self.memory else self._turns):
                    node.update(status="interrupted", message="话轮未记录结果")
            tool_calls = conversation_tool_calls(conversation_nodes)
            if not self.memory:
                tool_calls.extend(self.store.recent_tool_calls())
            tool_calls.sort(key=lambda call: call["at"], reverse=True)
            snapshot = {
                "trip": trip.to_dict() if trip else None,
                "run": asdict(run) if run else None,
                "run_summary": summary.to_dict() if summary is not None else None,
                "task_nodes": nodes,
                "conversation_nodes": conversation_nodes,
                "events": events[-_EVENT_LIMIT:],
                "tool_calls": tool_calls[:15],
                "vehicle_actions": [] if self.memory else self.store.recent_vehicle_actions(),
                "vehicle": self.store.get_vehicle_state(),
                "navigation_provider": self.navigation_provider,
                "navigation_origin": self.navigation_origin,
                "navigation_route": self.store.applied_navigation_route(trip) if trip else None,
                "backend": self.backend,
                "can_resume": bool(run and self._can_resume(run)),
                "demo_generation": self.demo_generation,
                "conversation_id": conversation_id or uuid4().hex,
            }
            if self.memory:
                snapshot.update(memory_tasks=self.memory.store.tasks(session, active_only=True), memory_enabled=True,
                                memory_audit=self.memory.store.memory_audit(session),
                                memory_driver_available=bool(self.memory_driver),
                                memory_driver=session.scope.removeprefix("driver:") if session.scope.startswith("driver:") else None)
                if new_token:
                    snapshot["memory_token"] = new_token
            return snapshot

    async def submit(self, text: str, media_choice: str | None = None, conversation_id: str | None = None,
                     token: str | None = None, request_id: str | None = None, expected_run_id: str | None = None) -> dict:
        if self.memory:
            session = self.memory.session(token)
            response = await self.memory.submit(session, text, request_id, expected_run_id=expected_run_id)
            if response["task_id"] and not response.get("replayed"):
                self._schedule_memory(session, response["memory_task_id"], response["task_id"], response["turn_id"])
            return response | {"conversation_id": session.session_id}
        turn = ConversationTurn(self.store, conversation_id or uuid4().hex, text)
        self._turns.add(turn.turn_id)
        try:
            submission = await self.commands.submit(text, media_choice if conversation_id is None else None, turn=turn)
        finally:
            self._turns.discard(turn.turn_id)
        if submission.task_id:
            self._schedule(submission.task_id)
        response = {"message": submission.message, "task_id": submission.task_id,
                    "conversation_id": turn.conversation_id, "turn_id": turn.turn_id}
        if submission.vehicle_result is not None:
            response["vehicle_result"] = submission.vehicle_result
        if submission.knowledge_sources:
            response["knowledge_sources"] = [asdict(source) for source in submission.knowledge_sources]
        if submission.summary is not None:
            response["summary"] = submission.summary.to_dict()
        if submission.intent_batch is not None:
            response["intent_result"] = submission.intent_batch.summary()
        if submission.worker_results:
            response["worker_results"] = list(submission.worker_results)
        if turn.media_choice is not None:
            response["media_choice"] = turn.media_choice
        if submission.dialogue_failed:
            response["dialogue_failed"] = True
        return response

    async def resume(self, task_id: str | None, token: str | None = None) -> dict:
        if self.memory:
            session = self.memory.session(token)
            active = self.memory.store.tasks(session, active_only=True, domain="navigation")
            if not active or (task_id and active[0]["run_id"] != task_id):
                raise StoreConflict("当前会话没有可恢复的导航")
            return await self.submit("/resume", token=token)
        trip = self.store.get_trip()
        current_run = self.store.latest_run(trip.trip_id) if trip else None
        if (
            current_run is None
            or not self._can_resume(current_run)
            or (task_id is not None and task_id != current_run.task_id)
        ):
            raise StoreConflict("当前没有可恢复的运行")
        self._schedule(current_run.task_id)
        return {"message": "正在恢复行程任务", "task_id": current_run.task_id}

    async def memory_session(self, key: str | None, token: str | None) -> dict:
        if key is not None and (self.memory_key is None or not compare_digest(key.encode(), self.memory_key.encode())):
            raise PermissionError("司机凭据无效")
        if token:
            self.memory.store.revoke_session(self.memory.session(token))
        session, new_token = self.memory.store.open_session(self.memory_driver if key is not None else None)
        return {"memory_token": new_token, "conversation_id": session.session_id}

    def _schedule_memory(self, session: Session, task_id: str, run_id: str, turn_id: str | None = None) -> None:
        if run_id in self._runs:
            return

        async def drive() -> None:
            try:
                await self.memory.drive(session, task_id, run_id, turn_id)
            finally:
                self._runs.pop(run_id, None)

        self._runs[run_id] = asyncio.create_task(drive(), name=f"cabin-memory-{run_id}")

    def _can_resume(self, run: Run) -> bool:
        return run.status not in TERMINAL_RUN_STATUSES and run.task_id not in self._runs

    def _schedule(self, task_id: str) -> None:
        if self._reset_task is not None:
            raise StoreConflict("正在重置演示场景，请稍后重试")
        if self._closing:
            raise _WebUnavailable

        async def drive() -> None:
            try:
                await self.workflow.execute(task_id)
            finally:
                self._runs.pop(task_id, None)

        self._runs[task_id] = asyncio.create_task(drive(), name=f"cabin-run-{task_id}")

    async def reset_demo(self) -> dict:
        if self.demo_generation is None:
            raise StoreConflict("当前座舱未启用演示模式")
        request = asyncio.current_task()

        async def restore() -> dict:
            try:
                tasks = (self._requests - {request}) | set(self._runs.values())
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                self._runs.clear()
                self.store.reset_simulation()
                self.demo_generation = uuid4().hex
                return await self.state()
            finally:
                self._reset_task = None

        self._reset_task = asyncio.create_task(restore(), name="cabin-demo-reset")
        return await asyncio.shield(self._reset_task)

    async def close(self) -> None:
        self._closing = True
        tasks = [*self._requests, *self._runs.values()]
        for task in tasks:
            task.cancel()
        if self._reset_task is not None:
            tasks.append(self._reset_task)
        await asyncio.gather(*tasks, return_exceptions=True)


class _CabinServer(ThreadingHTTPServer):
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def __init__(
        self,
        port: int,
        application: _CabinApplication,
        loop: asyncio.AbstractEventLoop,
        request_timeout: float,
    ) -> None:
        super().__init__(("127.0.0.1", port), _CabinHandler)
        self.application = application
        self.loop = loop
        self.request_timeout = request_timeout
        bound_port = self.server_port
        self.allowed_hosts = {f"127.0.0.1:{bound_port}", f"localhost:{bound_port}"}
        if bound_port == 80:
            self.allowed_hosts.update(("127.0.0.1", "localhost"))
        self.allowed_origins = {f"http://{host}" for host in self.allowed_hosts}

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            # On Windows SO_REUSEADDR allows other servers to bind this address too.
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class _CabinHandler(BaseHTTPRequestHandler):
    server: _CabinServer
    timeout = 10

    def do_GET(self) -> None:
        if not self._check_origin():
            return
        path, _, query = self.path.partition("?")
        if path == "/api/state":
            identifiers = parse_qs(query, keep_blank_values=True).get("conversation_id")
            if identifiers is not None and (len(identifiers) != 1 or not _CONVERSATION_ID.fullmatch(identifiers[0])):
                self._error(HTTPStatus.BAD_REQUEST, "会话标识无效")
                return
            self._call(self.server.application.state, identifiers[0] if identifiers else None, self._memory_token())
            return
        asset = _ASSETS.get(path)
        if asset is None:
            self._error(HTTPStatus.NOT_FOUND, "未找到资源")
            return
        filename, content_type = asset
        try:
            data = (_FRONTEND / filename).read_bytes()
        except OSError:
            self._error(HTTPStatus.NOT_FOUND, "页面资源不可用")
            return
        self._write(HTTPStatus.OK, data, content_type)

    def do_POST(self) -> None:
        if not self._check_origin():
            return
        path = self.path.partition("?")[0]
        app = self.server.application
        if path not in {"/api/commands", "/api/resume"} and not (path == "/api/memory/session" and app.memory) and (
            path != "/api/demo/reset" or app.demo_generation is None
        ):
            self._error(HTTPStatus.NOT_FOUND, "未找到接口")
            return
        data = self._read_json()
        if data is None:
            return
        generation = data.get("demo_generation")
        if path == "/api/commands":
            text = data.get("text")
            if not isinstance(text, str) or not 1 <= len(text.strip()) <= _MAX_COMMAND_LENGTH:
                self._error(HTTPStatus.BAD_REQUEST, "请输入 1 到 1000 个字符的指令")
                return
            media_choice = data.get("media_choice")
            if media_choice is not None and (not isinstance(media_choice, str) or len(media_choice) != 32):
                self._error(HTTPStatus.BAD_REQUEST, "音乐候选标识无效")
                return
            conversation_id = data.get("conversation_id")
            if conversation_id is not None and (
                not isinstance(conversation_id, str) or not _CONVERSATION_ID.fullmatch(conversation_id)
            ):
                self._error(HTTPStatus.BAD_REQUEST, "会话标识无效")
                return
            request_id, expected_run_id = data.get("request_id"), data.get("expected_run_id")
            if any(value is not None and (not isinstance(value, str) or not _CONVERSATION_ID.fullmatch(value))
                   for value in (request_id, expected_run_id)):
                self._error(HTTPStatus.BAD_REQUEST, "请求或路线标识无效")
                return
            self._call(app.submit, text.strip(), media_choice, conversation_id, self._memory_token(),
                       request_id, expected_run_id, demo_generation=generation)
        elif path == "/api/resume":
            task_id = data.get("task_id")
            if task_id is not None and (not isinstance(task_id, str) or not task_id.strip()):
                self._error(HTTPStatus.BAD_REQUEST, "运行标识无效")
                return
            self._call(app.resume, task_id, self._memory_token(), demo_generation=generation)
        elif path == "/api/memory/session":
            key = data.get("key")
            if key is not None and (not isinstance(key, str) or not 1 <= len(key) <= 512):
                self._error(HTTPStatus.BAD_REQUEST, "司机凭据格式无效")
                return
            self._call(app.memory_session, key, self._memory_token())
        else:
            self._call(app.reset_demo, demo_generation=generation)

    def _memory_token(self) -> str | None:
        return self.headers.get("X-Carbin-Session")

    def _check_origin(self) -> bool:
        host = self.headers.get("Host", "").lower()
        origin = self.headers.get("Origin")
        if host not in self.server.allowed_hosts or (
            origin is not None and origin not in self.server.allowed_origins
        ):
            self._error(HTTPStatus.FORBIDDEN, "请从本机页面访问")
            return False
        return True

    def _read_json(self) -> dict | None:
        if self.headers.get_content_type() != "application/json":
            self._error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "请求需要使用 JSON")
            return None
        try:
            length = int(self.headers["Content-Length"])
            if length <= 0:
                raise ValueError
            if length > _MAX_BODY_BYTES:
                self._error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "请求内容过长")
                return None
            body = self.rfile.read(length)
            if len(body) != length:
                raise ValueError
            data = json.loads(body.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, TypeError, RecursionError):
            self._error(HTTPStatus.BAD_REQUEST, "请求内容需要是 JSON 对象")
            return None
        except TimeoutError:
            self._error(HTTPStatus.REQUEST_TIMEOUT, "读取请求超时")
            return None
        return data

    def _call(
        self, action: Callable[..., Awaitable[dict]], *arguments: Any, demo_generation: object = None,
    ) -> None:
        request = self.server.application.invoke(action, *arguments, demo_generation=demo_generation)
        try:
            future = asyncio.run_coroutine_threadsafe(request, self.server.loop)
        except RuntimeError:
            request.close()
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "座舱服务正在关闭")
            return
        try:
            data = future.result(timeout=self.server.request_timeout)
        except TimeoutError:
            future.cancel()
            self._error(HTTPStatus.GATEWAY_TIMEOUT, "请求超时，请重试")
        except _WebUnavailable:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "座舱服务正在关闭")
        except CancelledError:
            self._error(HTTPStatus.CONFLICT, "请求已中断，请刷新座舱状态")
        except StoreConflict as error:
            self._error(HTTPStatus.CONFLICT, str(error))
        except PermissionError as error:
            self._error(HTTPStatus.FORBIDDEN, str(error))
        except (ModelAPIError, ConnectionError) as error:
            self._error(HTTPStatus.BAD_GATEWAY, str(error))
        except ValueError as error:
            self._error(HTTPStatus.BAD_REQUEST, str(error))
        except Exception:
            self._error(HTTPStatus.INTERNAL_SERVER_ERROR, "座舱服务处理失败")
        else:
            self._json(HTTPStatus.OK, data)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json(status, {"error": message})

    def _json(self, status: HTTPStatus, data: dict) -> None:
        self._write(status, json.dumps(data, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _write(self, status: HTTPStatus, data: bytes, content_type: str) -> None:
        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", _CONTENT_SECURITY_POLICY)
            self.end_headers()
            self.wfile.write(data)
        except (ConnectionError, TimeoutError):
            pass

    def log_message(self, format: str, *args: Any) -> None:
        pass


async def run_web(
    db: Path,
    model: ModelPort,
    *,
    backend: str,
    model_timeout: float,
    run_timeout: float,
    port: int,
    map_provider: MapProvider | None = None,
    default_origin: str = "公司",
    demo_mode: bool = False,
    skills: SkillStore | None = None,
    memory_mode: bool = False,
    memory_driver: str | None = None,
    memory_key: str | None = None,
    experiment: ExperimentConfig | None = None,
    knowledge: KnowledgeSearch | None = None,
) -> None:
    store = MemoryStore(db) if memory_mode else SqliteStore(db)
    try:
        media = None if demo_mode else MediaCommands(
            lambda: connect_media(db, memory_mode=memory_mode), store,
            catalog="netease" if memory_mode else None,
        )
        application = _CabinApplication(
            store, model, backend=backend, model_timeout=model_timeout, run_timeout=run_timeout,
            map_provider=map_provider, default_origin=default_origin, demo_mode=demo_mode, skills=skills,
            media=media, knowledge=knowledge,
            memory_driver=memory_driver, memory_key=memory_key, experiment=experiment,
        )
        loop = asyncio.get_running_loop()
        try:
            search_timeout = knowledge.timeout if knowledge is not None else 0
            server = _CabinServer(port, application, loop, 5 * model_timeout + 2 * search_timeout + 35)
        except OSError as error:
            raise RuntimeError(
                f"无法监听 127.0.0.1:{port}。请检查端口占用，或用 --port 指定其他端口。"
            ) from error
        with server:
            server_task = asyncio.create_task(asyncio.to_thread(server.serve_forever, 0.1))
            print(f"座舱界面 http://127.0.0.1:{server.server_port}", flush=True)
            try:
                await asyncio.shield(server_task)
            finally:
                await asyncio.to_thread(server.shutdown)
                await application.close()
                await server_task
    finally:
        store.close()
