"""Authorized tool access and offline tool adapters."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import math
import time
from typing import Any, Protocol

from ..cabin.domain import Approval, Candidate, Trip
from ..cabin.vehicle import VehicleControls
from .task_access import TaskAuthorization, WorkerTask

ToolReader = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
WorkerReader = Callable[[WorkerTask], Awaitable[dict[str, Any]]]

_DEFAULT_READ_PERMISSIONS = {
    "lead": ("weather", "vehicle_get_state"),
    "worker": ("map", "traffic"),
}
_REVIEW_ROLES = {"security", "critic"}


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

    def has_reader(self, name: str) -> bool:
        return name in self._readers

    async def read(
        self, role: str, tool: str, arguments: dict[str, Any]
    ) -> dict[str, Any]:
        if role == "worker":
            raise PermissionError("Worker 查询需要任务授权")
        if tool not in self._permissions.get(role, ()):
            raise PermissionError(f"{role} cannot invoke {tool}")
        if tool == "vehicle_get_state" and self._vehicle is not None:
            if arguments != {}:
                raise ValueError("车辆状态查询无需参数")
            return self._vehicle.get_state()
        if tool not in self._readers:
            raise ValueError(f"unregistered tool: {tool}")
        return await self._read(tool, arguments)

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

        digest = candidate.digest
        if len(approvals) != len(_REVIEW_ROLES) or {
            item.role for item in approvals
        } != _REVIEW_ROLES:
            raise PermissionError("navigation requires Security and Critic approval")
        if any(
            item.allowed is not True
            or item.trip_id != trip.trip_id
            or item.revision != trip.revision
            or item.candidate_digest != digest
            for item in approvals
        ):
            raise PermissionError("navigation approval does not match the candidate")
        return await self._navigation.apply_navigation(
            trip.trip_id, trip.revision, operation_id, kind, candidate.stops
        )

    async def lookup_navigation(self, operation_id: str) -> dict[str, Any] | None:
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
