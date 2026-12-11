"""Authorized tool access and offline tool adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import math
import time
from typing import Any, Protocol

from ..cabin.domain import Approval, Candidate, Trip
from ..cabin.vehicle import VehicleControls, validate_vehicle_action
from .task_access import TaskAuthorization, ToolTask, WorkerTask

ToolReader = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
WorkerReader = Callable[[WorkerTask], Awaitable[dict[str, Any]]]

_DEFAULT_READ_PERMISSIONS = {
    "worker": ("map", "traffic"),
}
_CABIN_READ_TOOLS = frozenset({
    "weather", "vehicle_get_state", "bocha_web_search", "media_search_song", "media_get_state",
    "navigation_get_status", "navigation_get_distance", "navigation_get_receipt",
})
_CABIN_WRITE_TOOLS = frozenset({"vehicle_set_climate", "vehicle_set_window", "media_play_song", "navigation_submit"})
_REVIEW_ROLES = frozenset({"security", "critic"})


def authorize_cabin_tool(task: ToolTask) -> TaskAuthorization:
    allowed = task.tool in (_CABIN_WRITE_TOOLS if task.writes else _CABIN_READ_TOOLS)
    if allowed and task.writes:
        payload = task.arguments
        if task.tool.startswith("vehicle_"):
            try:
                validate_vehicle_action(task.tool, payload["arguments"])
                allowed = type(payload["revision"]) is int and payload["revision"] >= 0 and bool(payload["operation_id"])
            except (KeyError, TypeError, ValueError):
                allowed = False
        elif task.tool == "media_play_song":
            reference = payload.get("reference")
            allowed = (payload.keys() == {"reference"} and isinstance(reference, str)
                       and reference.isascii() and reference.isdecimal())
        else:
            allowed = (payload.get("kind") in {"route", "cancel"} and bool(payload.get("operation_id"))
                       and type(payload.get("revision")) is int and payload["revision"] > 0
                       and isinstance(payload.get("candidate_digest"), str) and len(payload["candidate_digest"]) == 64)
    return TaskAuthorization(task.digest, allowed, "" if allowed else "工具或调用类型不在授权范围内")


class NavigationPort(Protocol):
    """Apply with compare-and-set on the trip version and dedupe by operation ID."""

    async def apply_navigation(
        self, trip_id: str, revision: int, operation_id: str, kind: str,
        stops: tuple[str, ...],
    ) -> dict[str, Any]: ...

    async def lookup_navigation(self, operation_id: str) -> dict[str, Any] | None: ...


class MapProvider(Protocol):
    timeout: float

    async def plan_route(self, origin: str, stops: Sequence[str]) -> dict[str, Any]: ...


# 工具安全网关
class ToolGateway:
    def __init__(
        self,
        readers: Mapping[str, ToolReader],
        navigation: NavigationPort,
        *,
        permissions: Mapping[str, Collection[str]] | None = None,
        vehicle: VehicleControls | None = None,
    ) -> None:
        self._readers = dict(readers)
        self._navigation = navigation
        self._vehicle = vehicle
        policy = _DEFAULT_READ_PERMISSIONS if permissions is None else permissions
        self._permissions = {role: frozenset(tools) for role, tools in policy.items()}
        self._active_cabin_tool: ContextVar[tuple[ToolTask, Callable[[], bool]] | None] = ContextVar(
            "active_cabin_tool", default=None,
        )

    def has_reader(self, name: str) -> bool:
        return name in self._readers

    async def read(
        self, role: str, tool: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if role in {"lead", "worker", "security", "critic"}:
            raise PermissionError(f"{role} cannot invoke {tool} without a scoped task")
        if tool not in self._permissions.get(role, ()):
            raise PermissionError(f"{role} cannot invoke {tool}")
        if tool == "vehicle_get_state" and self._vehicle is not None:
            if arguments != {}:
                raise ValueError("车辆状态查询无需参数")
            return self._vehicle.get_state()
        if tool not in self._readers:  # 检查工具是否注册
            raise ValueError(f"unregistered tool: {tool}")
        return await self._read(tool, arguments)

    @contextmanager
    def cabin_access(
        self, task: ToolTask, authorization: TaskAuthorization, deadline: float, reader: ToolReader,
    ) -> Iterator[Callable[[ToolTask], Awaitable[dict]]]:
        if (authorization.task_digest != task.digest or authorization.allowed is not True
                or not authorize_cabin_tool(task).allowed):
            raise PermissionError("工具任务缺少匹配的授权")
        if not math.isfinite(deadline) or time.monotonic() >= deadline:
            raise PermissionError("工具任务授权已过期")
        active = True
        used = False

        async def invoke(request: ToolTask) -> dict:
            nonlocal used
            if not active or used or request != task or time.monotonic() >= deadline:
                raise PermissionError("工具任务授权已过期、已使用或与请求不匹配")
            used = True
            token = self._active_cabin_tool.set((task, lambda: active and time.monotonic() < deadline))
            try:
                result = await reader(request.arguments)
            finally:
                self._active_cabin_tool.reset(token)
            if not isinstance(result, dict):
                raise TypeError(f"tool {task.tool} must return an object")
            return result

        try:
            yield invoke
        finally:
            active = False

    async def read_cabin_state(self, tool: str, arguments: dict) -> dict:
        self._require_cabin_tool(tool, arguments)
        if tool == "vehicle_get_state" and self._vehicle is not None and arguments == {}:
            return self._vehicle.get_state()
        return await self._read(tool, arguments)

    def _require_cabin_tool(self, tool: str, arguments: dict) -> None:
        scope = self._active_cabin_tool.get()
        if scope is None:
            raise PermissionError("调用业务工具需要本次任务授权")
        task, valid = scope
        if not valid() or task.tool != tool or task.arguments != arguments:
            raise PermissionError("工具调用超出任务授权范围")

    async def _read(self, tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
        result = await self._readers[tool](arguments)
        if not isinstance(result, dict):
            raise TypeError(f"tool {tool} must return an object")
        return result

    @contextmanager
    def worker_access(
        self, task: WorkerTask, authorization: TaskAuthorization, *,
        current_trip: Callable[[], Trip | None], deadline_at: float,
    ) -> Iterator[WorkerReader]:
        if (
            type(task) is not WorkerTask or type(authorization) is not TaskAuthorization
            or authorization.allowed is not True or authorization.task_digest != task.digest
        ):
            raise PermissionError("Worker 任务授权与请求不匹配")
        if task.tool not in self._permissions.get("worker", ()) or task.tool not in self._readers:
            raise PermissionError(f"Worker 无权查询工具 {task.tool}")
        active = True

        def check_scope() -> None:
            if not active:
                raise PermissionError("Worker 任务授权已撤销")
            if not math.isfinite(deadline_at) or time.time() >= deadline_at:
                raise PermissionError("Worker 任务授权已过期")
            trip = current_trip()
            if (
                trip is None or trip.status != "active" or trip.trip_id != task.trip_id
                or trip.revision != task.revision or trip.remaining != task.stops
                or (trip.completed[-1] if trip.completed else trip.origin) != task.origin
            ):
                raise PermissionError("Worker 查询范围与当前行程不匹配")

        async def read_worker(request: WorkerTask) -> dict[str, Any]:
            if type(request) is not WorkerTask or request != task:
                raise PermissionError("Worker 请求超出任务授权范围")
            check_scope()
            result = await self._read(task.tool, task.arguments)
            check_scope()
            return result

        check_scope()
        try:
            yield read_worker
        finally:
            active = False

    async def write_vehicle(
        self, role: str, tool: str, arguments: dict[str, Any], operation_id: str,
        *, expected_revision: int | None = None,
    ) -> dict[str, Any]:
        if role != "runtime":
            raise PermissionError(f"{role} cannot write vehicle state")
        self._require_cabin_tool(tool, {"arguments": arguments, "operation_id": operation_id, "revision": expected_revision})
        if self._vehicle is None:
            raise ValueError("车辆控制工具未配置")
        return self._vehicle.execute(tool, arguments, operation_id, expected_revision=expected_revision)

    async def commit(
        self,
        role: str,
        trip: Trip,
        candidate: Candidate,
        approvals: tuple[Approval, ...],
        operation_id: str,
        kind: str,
        *,
        review_roles: frozenset[str] = _REVIEW_ROLES,
    ) -> dict[str, Any]:
        if role != "runtime":
            raise PermissionError(f"{role} cannot write navigation")
        if not isinstance(operation_id, str) or not operation_id.strip():
            raise ValueError("navigation operation ID must be non-empty")
        if kind == "route":
            expected_status, expected_stops = "active", trip.remaining
        elif kind == "cancel":
            expected_status, expected_stops = "cancelling", ()
        else:
            raise ValueError(f"unsupported navigation operation: {kind}")
        if (
            trip.status != expected_status
            or candidate.trip_id != trip.trip_id
            or candidate.revision != trip.revision
            or candidate.stops != expected_stops
            or (kind == "route" and not expected_stops)
        ):
            raise PermissionError("navigation candidate does not match the trip")

        route = candidate.evidence.get("map")
        if kind == "route" and (
            not isinstance(route, dict)
            or route.get("revision") != trip.revision
            or route.get("stops") != list(expected_stops)
        ):
            raise PermissionError("导航候选缺少与行程版本匹配的地图证据")

        digest = candidate.digest
        if not review_roles <= _REVIEW_ROLES or len(approvals) != len(review_roles) or {
            item.role for item in approvals
        } != review_roles:
            raise PermissionError("navigation is missing required review approvals")
        if any(
            item.allowed is not True
            or item.trip_id != trip.trip_id
            or item.revision != trip.revision
            or item.candidate_digest != digest
            for item in approvals
        ):
            raise PermissionError("navigation approval does not match the candidate")
        self._require_cabin_tool("navigation_submit", {
            "operation_id": operation_id, "kind": kind, "candidate_digest": digest, "revision": trip.revision,
        })
        return await self._navigation.apply_navigation(
            trip.trip_id, trip.revision, operation_id, kind, candidate.stops
        )

    async def lookup_navigation(self, operation_id: str) -> dict[str, Any] | None:
        self._require_cabin_tool("navigation_get_receipt", {"operation_id": operation_id})
        return await self._navigation.lookup_navigation(operation_id)


class _SimulatedNavigationStore(Protocol):
    def apply_navigation(
        self, trip_id: str, revision: int, operation_id: str, kind: str,
        stops: tuple[str, ...],
    ) -> dict[str, Any]: ...

    def navigation_receipt(self, operation_id: str) -> dict[str, Any] | None: ...


class SimulatedNavigation:
    """Use the SQLite adapter's short, independent navigation transaction."""

    def __init__(self, store: _SimulatedNavigationStore) -> None:
        self._store = store

    async def apply_navigation(
        self, trip_id: str, revision: int, operation_id: str, kind: str,
        stops: tuple[str, ...],
    ) -> dict[str, Any]:
        return self._store.apply_navigation(
            trip_id, revision, operation_id, kind, stops
        )

    async def lookup_navigation(self, operation_id: str) -> dict[str, Any] | None:
        return self._store.navigation_receipt(operation_id)


def simulated_readers() -> dict[str, ToolReader]:
    return {"map": _map, "traffic": _traffic, "weather": _weather}


def navigation_readers(provider: MapProvider | None) -> dict[str, ToolReader]:
    if provider is None:
        return simulated_readers()

    async def plan(arguments: dict[str, Any]) -> dict[str, Any]:
        origin, stops, revision = _route_query(arguments)
        route = await provider.plan_route(origin, stops)
        return route | {"origin": origin, "stops": stops, "revision": revision}

    return {"map": plan, "weather": _weather}


def _route_query(arguments: dict[str, Any]) -> tuple[str, list[str], int]:
    origin = arguments.get("origin")
    stops = arguments.get("stops")
    revision = arguments.get("revision")
    if not isinstance(origin, str) or not origin.strip():
        raise ValueError("route origin must be a non-empty string")
    if not isinstance(stops, (list, tuple)) or not stops or any(
        not isinstance(stop, str) or not stop.strip() for stop in stops
    ):
        raise ValueError("route stops must be a non-empty sequence of locations")
    if type(revision) is not int or revision < 1:
        raise ValueError("route revision must be a positive integer")
    return origin, list(stops), revision


def _collected_at() -> str:
    return datetime.now(timezone.utc).isoformat()


async def _map(arguments: dict[str, Any]) -> dict[str, Any]:
    origin, stops, revision = _route_query(arguments)
    await asyncio.sleep(0)
    return {
        "origin": origin,
        "stops": stops,
        "revision": revision,
        "eta_minutes": 8 + 6 * len(stops),
        "source": "simulated_map",
        "collected_at": _collected_at(),
    }


async def _traffic(arguments: dict[str, Any]) -> dict[str, Any]:
    _, stops, revision = _route_query(arguments)
    await asyncio.sleep(0)
    return {
        "stops": stops,
        "revision": revision,
        "delay_minutes": len(stops),
        "source": "simulated_traffic",
        "collected_at": _collected_at(),
    }


async def _weather(arguments: dict[str, Any]) -> dict[str, Any]:
    region = arguments.get("region", "当前位置")
    if not isinstance(region, str) or not region.strip():
        raise ValueError("weather region must be a non-empty string")
    await asyncio.sleep(0)
    return {
        "region": region,
        "summary": "多云",
        "temperature_c": 22,
        "source": "simulated_weather",
        "collected_at": _collected_at(),
    }
