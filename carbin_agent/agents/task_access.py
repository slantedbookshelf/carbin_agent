"""Immutable inputs and authorization for one Worker tool call."""

from dataclasses import asdict, dataclass
import hashlib
import json
from typing import Any


@dataclass(frozen=True)
class ToolTask:
    """A scoped, single tool invocation delegated by the cabin runtime."""

    scope: str
    step_id: str
    tool: str
    payload: str
    writes: bool

    @classmethod
    def create(cls, scope: str, step_id: str, tool: str, arguments: dict, *, writes: bool) -> "ToolTask":
        return cls(scope, step_id, tool, json.dumps(arguments, sort_keys=True, ensure_ascii=False, allow_nan=False), writes)

    @property
    def arguments(self) -> dict:
        return json.loads(self.payload)

    @property
    def digest(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class WorkerTask:
    task_id: str
    step_id: str
    agent_id: str
    trip_id: str
    revision: int
    tool: str
    origin: str
    stops: tuple[str, ...]
    round_index: int

    def __post_init__(self) -> None:
        if type(self.stops) is not tuple or not self.stops:
            raise ValueError("Worker task requires an immutable sequence of stops")
        names = (self.task_id, self.step_id, self.agent_id, self.trip_id, self.tool, self.origin, *self.stops)
        if any(type(value) is not str or not value.strip() for value in names):
            raise ValueError("Worker task identifiers and places must be non-empty strings")
        if type(self.revision) is not int or self.revision < 1:
            raise ValueError("Worker task requires a positive trip revision")
        if type(self.round_index) is not int or self.round_index < 0:
            raise ValueError("Worker task requires a non-negative round index")

    @property
    def digest(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def arguments(self) -> dict[str, Any]:
        return {
            "origin": self.origin,
            "stops": list(self.stops),
            "revision": self.revision,
            "rework": self.round_index,
        }


@dataclass(frozen=True)
class WorkerAuthorizationRequest:
    task_id: str
    step_id: str
    agent_id: str
    trip_id: str
    revision: int
    tool: str
    task_digest: str
    stop_count: int

    @classmethod
    def from_task(cls, task: WorkerTask) -> "WorkerAuthorizationRequest":
        return cls(
            task.task_id, task.step_id, task.agent_id, task.trip_id, task.revision,
            task.tool, task.digest, len(task.stops),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskAuthorization:
    task_digest: str
    allowed: bool
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "TaskAuthorization":
        if not isinstance(value, dict) or set(value) != {"task_digest", "allowed", "reason"}:
            raise ValueError("Invalid worker authorization record")
        digest = value["task_digest"]
        if (
            type(digest) is not str or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            or type(value["allowed"]) is not bool or type(value["reason"]) is not str
        ):
            raise ValueError("Invalid worker authorization record")
        return cls(digest, value["allowed"], value["reason"])


def authorize_navigation_read(request: WorkerAuthorizationRequest) -> TaskAuthorization:
    allowed = request.tool in {"map", "traffic"} and request.revision > 0 and request.stop_count > 0
    return TaskAuthorization(request.task_digest, allowed, "" if allowed else "子任务超出导航取证授权范围")
