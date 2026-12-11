"""Run independent intents on a bounded pool and keep cabin I/O on its owner loop."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from contextvars import copy_context
from dataclasses import dataclass
from threading import current_thread
from typing import Generic, TypeVar

from ..adapters.sqlite_store import StoreConflict
from .conversation import ConversationTurn
from .domain import Command
from .intent import ACTIONS, Intent, IntentBatch
from .intent_compat import to_command


_LOG = logging.getLogger(__name__)
_SERIAL_DOMAINS = {"vehicle", "media", "navigation", "general_qa"}
T = TypeVar("T")


@dataclass(frozen=True)
class IntentOutcome(Generic[T]):
    status: str
    value: T | None = None
    message: str = ""


async def run_intent_workers(
    intents: tuple[Intent, ...], execute: Callable[[Intent, Command | None], Awaitable[IntentOutcome[T]]],
    turn: ConversationTurn | None,
) -> tuple[IntentOutcome[T], ...]:
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=min(4, len(intents)), thread_name_prefix="cabin-worker")
    tasks: dict[str, asyncio.Task[IntentOutcome[T]]] = {}
    active: set[asyncio.Task] = set()
    last_writer: dict[str, str] = {}
    readers: dict[str, list[str]] = {}
    closing = False

    async def invoke(intent: Intent, command: Command | None) -> IntentOutcome[T]:
        if closing:
            raise asyncio.CancelledError
        task = asyncio.current_task()
        assert task is not None
        active.add(task)
        try:
            return await execute(intent, command)
        finally:
            active.discard(task)

    def worker(intent: Intent) -> tuple[str, IntentOutcome[T]]:
        # The worker owns this dispatch. SQLite, dialogue state and async MCP stay on the app loop.
        command = to_command(IntentBatch((intent,)))
        outcome = asyncio.run_coroutine_threadsafe(invoke(intent, command), loop).result()
        return current_thread().name, outcome

    async def run(intent: Intent, predecessors: tuple[str, ...]) -> IntentOutcome[T]:
        label = f"执行子任务 {intent.id}"
        with turn.step(label, role="Worker") if turn else nullcontext({}) as node:
            node["output"] = {"intent_id": intent.id, "action": intent.action, "depends_on": list(intent.depends_on)}
            for previous in predecessors:
                await tasks[previous]
            dependencies = [await tasks[key] for key in intent.depends_on]
            if any(result.status != "completed" for result in dependencies):
                outcome = IntentOutcome("blocked", message="前置操作尚未确认完成，这项操作暂未执行。")
            else:
                try:
                    worker_name, outcome = await loop.run_in_executor(pool, copy_context().run, worker, intent)
                    node["output"]["worker"] = worker_name
                except (TimeoutError, ConnectionError):
                    writes = intent.action in ACTIONS and ACTIONS[intent.action].writes
                    outcome = IntentOutcome("unconfirmed" if writes else "failed", message="暂时无法核实操作结果。")
                except (ValueError, StoreConflict, PermissionError) as error:
                    outcome = IntentOutcome("failed", message=str(error))
                except Exception:
                    _LOG.exception("Cabin worker failed for %s", intent.action)
                    outcome = IntentOutcome("failed", message="执行这项操作时发生错误。")
            node["status"] = outcome.status
            node["output"]["outcome"] = outcome.status
            return outcome

    try:
        for intent in intents:
            domain = intent.domain
            predecessors = []
            if domain in _SERIAL_DOMAINS:
                if domain in last_writer:
                    predecessors.append(last_writer[domain])
                # Knowledge answers also update the shared conversational topic.
                if domain == "general_qa" or (intent.action in ACTIONS and ACTIONS[intent.action].writes):
                    predecessors.extend(readers.pop(domain, []))
                    last_writer[domain] = intent.id
                else:
                    readers.setdefault(domain, []).append(intent.id)
            tasks[intent.id] = asyncio.create_task(run(intent, tuple(predecessors)))
        return tuple(await asyncio.gather(*tasks.values()))
    finally:
        closing = True
        running = tuple(active)
        for task in running:
            task.cancel()
        if running:
            await asyncio.gather(*running, return_exceptions=True)
        await asyncio.to_thread(pool.shutdown, cancel_futures=True)
