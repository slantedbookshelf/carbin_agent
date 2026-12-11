"""Execution of individual durable model and tool calls."""

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

from ..adapters.sqlite_store import BudgetExceeded, Run, StepRecord


# Protocol 定义了一个操作存储的接口，要求实现 get_step、begin_step、complete_step 和 fail_step 方法。
class OperationStore(Protocol):
    def get_step(self, task_id: str, step_id: str) -> StepRecord | None: ...

    def begin_step(self, task_id: str, step_id: str, kind: str, *, skill: dict | None = None) -> int: ...

    def complete_step(
        self, task_id: str, step_id: str, attempt: int, result: dict[str, Any], *, recovered: bool = False,
    ) -> None: ...

    def fail_step(
        self, task_id: str, step_id: str, attempt: int, error: str
    ) -> None: ...


class StepFailed(RuntimeError):
    """A step exhausted its retry allowance."""


class OperationRunner:
    def __init__(self, store: OperationStore, *, call_timeout: float = 5) -> None:
        self.store = store
        self.call_timeout = call_timeout

    async def run(
        self,
        run: Run,
        step_id: str,
        kind: str,
        action: Callable[[], Awaitable[dict[str, Any]]],
        *,
        max_attempts: int = 2,
        retry_transient: bool = True,
        call_timeout: float | None = None,
        skill: dict | None = None,
    ) -> dict[str, Any]:
        previous = self.store.get_step(run.task_id, step_id)
        if previous is not None and previous.status == "completed":
            assert previous.result is not None
            return previous.result

        used_attempts = previous.attempt if previous else 0
        for _ in range(used_attempts, max_attempts):
            remaining_time = run.deadline_at - time.time()
            if remaining_time <= 0:
                raise BudgetExceeded("运行期限已到")
            attempt = self.store.begin_step(run.task_id, step_id, kind, skill=skill)
            try:
                timeout = self.call_timeout if call_timeout is None else call_timeout
                async with asyncio.timeout(min(remaining_time, timeout)):
                    result = await action()
            except (TimeoutError, ConnectionError) as error:
                self.store.fail_step(run.task_id, step_id, attempt, str(error) or type(error).__name__)
                if not retry_transient or attempt >= max_attempts:
                    raise
            except Exception as error:
                self.store.fail_step(run.task_id, step_id, attempt, str(error) or type(error).__name__)
                raise
            else:
                self.store.complete_step(run.task_id, step_id, attempt, result)
                return result
        raise StepFailed(f"{step_id} 已用完重试次数")
