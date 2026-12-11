"""Dispatch authorized business tools without giving the Lead tool access."""

import asyncio
from collections.abc import Callable
from contextlib import nullcontext
from time import monotonic
from uuid import uuid4

from ..agents.experiment import ExperimentConfig
from ..agents.roles import CriticAgent, ModelPort, SecurityAgent, WorkerAgent
from ..agents.task_access import ToolTask
from ..agents.tools import ToolGateway, ToolReader, authorize_cabin_tool
from .conversation import ConversationTurn


class ToolExecution:
    def __init__(self, model: ModelPort, gateway: ToolGateway, config: ExperimentConfig | None = None) -> None:
        self.gateway = gateway
        self.config = config or ExperimentConfig()
        self.worker = WorkerAgent()
        self.security = SecurityAgent(model)
        self.critic = CriticAgent(model)

    async def invoke(
        self, tool: str, arguments: dict, handler: ToolReader, *,
        turn: ConversationTurn | None = None, config: ExperimentConfig | None = None,
        scope: str | None = None,
        writes: bool = False, check: Callable[[dict], bool] | None = None,
        timeout: float = 5, label: str | None = None, source: str = "local", service: str | None = None,
        trace_result: Callable[[dict], dict] | None = None,
    ) -> dict:
        profile = config or self.config
        task = ToolTask.create(scope or (turn.turn_id if turn else uuid4().hex), uuid4().hex,
                               tool, arguments, writes=writes)
        deadline = monotonic() + timeout
        if writes:
            if check is None:
                raise ValueError("写操作需要绑定候选校验")
            if not self.review(f"审核{label or tool}操作", lambda: check(task.arguments), turn, config=profile):
                raise PermissionError(f"候选动作未通过：{label or tool}")

        role = "Security" if profile.security else "工作流"
        with turn.step(f"授权{label or tool}", role=role) if turn else nullcontext({}) as node:
            authorize = self.security.authorize_tool if profile.security else authorize_cabin_tool
            authorization = authorize(task)
            node["output"] = {"tool": tool, "allowed": authorization.allowed, "writes": writes}
            if not profile.security:
                node["message"] = "已跳过 Security，由固定权限规则授权"
            if not authorization.allowed:
                raise PermissionError(authorization.reason)

        role = "Worker" if profile.worker else "工作流"
        with turn.step(label or tool, role=role) if turn else nullcontext({}) as node:
            node["tool"] = {"source": source, "service": service, "name": tool}
            if not profile.worker:
                node["message"] = "已跳过 Worker，由运行时执行授权调用"
            try:
                with self.gateway.cabin_access(task, authorization, deadline, handler) as execute:
                    operation = self.worker.execute(task, execute) if profile.worker else execute(task)
                    result = await asyncio.wait_for(operation, timeout=timeout)
            except TimeoutError:
                node["error"] = "search_timeout" if tool == "bocha_web_search" else "tool_timeout"
                raise
            except Exception as error:
                node["error"] = getattr(error, "code", type(error).__name__)
                raise
            node["output"] = trace_result(result) if trace_result else result

        if not writes and check is not None:
            if not self.review(f"核对{label or tool}结果", lambda: check(result), turn, config=profile):
                raise ValueError(f"工具返回未通过核对：{label or tool}")
        return result

    def review(
        self, label: str, check: Callable[[], bool], turn: ConversationTurn | None,
        *, config: ExperimentConfig | None = None,
    ) -> bool:
        profile = config or self.config
        with turn.step(label, role="Critic") if turn else nullcontext({}) as node:
            if not profile.critic:
                node.update(status="skipped", message="已跳过 Critic")
                # Deterministic shape and state checks remain mandatory.
                return check()
            accepted = self.critic.review_tool(check)
            node.update(status="completed" if accepted else "denied", output={"allowed": accepted})
            return accepted
