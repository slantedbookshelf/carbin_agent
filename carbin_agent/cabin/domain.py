"""Typed commands and state shared by the workflow, storage, and adapters."""

from dataclasses import dataclass, replace
import hashlib
import json
from typing import Any, Literal


TripStatus = Literal["active", "cancelling", "cancelled", "completed"]
VEHICLE_WINDOW_LABELS = {
    "front_left": "主驾车窗",
    "front_right": "副驾车窗",
    "rear_left": "左后车窗",
    "rear_right": "右后车窗",
}


def _place(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("地点不能为空")
    return value.strip()


@dataclass(frozen=True)
class VehicleAction:
    tool: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class SongRequest:
    title: str
    artist: str | None = None
    album: str | None = None


@dataclass(frozen=True)
class Command:
    kind: str
    origin: str | None = None
    stops: tuple[str, ...] = ()
    old_stop: str | None = None
    new_stop: str | None = None
    stop: str | None = None
    vehicle_actions: tuple[VehicleAction, ...] = ()
    vehicle_field: str | None = None
    song: SongRequest | None = None
    clarification: Literal["climate_temperature"] | None = None
    knowledge_follow_up: bool = False


@dataclass(frozen=True)
class Trip:
    trip_id: str
    revision: int
    origin: str
    stops: tuple[str, ...]
    completed: tuple[str, ...] = ()
    status: TripStatus = "active"
    applied_revision: int | None = None
    applied_stops: tuple[str, ...] = ()

    @classmethod
    def start(cls, trip_id: str, origin: str, stops: tuple[str, ...]) -> "Trip":
        if isinstance(stops, str) or not stops:
            raise ValueError("行程至少需要一个终点")
        return cls(trip_id, 1, _place(origin), tuple(_place(stop) for stop in stops))

    @property
    def remaining(self) -> tuple[str, ...]:
        return self.stops[len(self.completed):]

    def replace_stop(self, old_stop: str, new_stop: str) -> "Trip":
        self._require_active()
        old_stop = _place(old_stop)
        new_stop = _place(new_stop)
        matches = [index for index, stop in enumerate(self.remaining) if stop == old_stop]
        if len(matches) != 1:
            raise ValueError(f"“{old_stop}”必须唯一匹配一个未完成站点")
        if old_stop == new_stop:
            raise ValueError("新站点和原站点相同")
        index = len(self.completed) + matches[0]
        stops = self.stops[:index] + (new_stop,) + self.stops[index + 1:]
        return replace(self, stops=stops, revision=self.revision + 1)

    def request_cancel(self) -> "Trip":
        self._require_active()
        return replace(self, status="cancelling", revision=self.revision + 1)

    def confirm_navigation(self, revision: int, stops: tuple[str, ...]) -> "Trip":
        if self.revision != revision:
            raise ValueError("导航回执对应的行程版本已过期")
        if self.applied_revision == revision and self.applied_stops == stops:
            return self
        if self.status == "cancelling" and not stops:
            return replace(self, status="cancelled", applied_revision=revision, applied_stops=())
        self._require_active()
        if stops != self.remaining:
            raise ValueError("导航回执与当前剩余站点不一致")
        return replace(self, applied_revision=revision, applied_stops=stops)

    def arrive(self, stop: str) -> "Trip":
        self._require_active()
        if self.applied_revision != self.revision:
            raise ValueError("当前行程版本尚未确认生效")
        stop = _place(stop)
        if not self.remaining or stop != self.remaining[0]:
            raise ValueError("到站事件与当前下一站不一致")
        status = "completed" if len(self.remaining) == 1 else "active"
        return replace(self, completed=self.completed + (stop,), status=status)

    def _require_active(self) -> None:
        if self.status != "active":
            raise ValueError(f"行程状态 {self.status} 无法执行该操作")

    def to_dict(self) -> dict[str, Any]:
        return {
            "trip_id": self.trip_id,
            "revision": self.revision,
            "origin": self.origin,
            "stops": list(self.stops),
            "completed": list(self.completed),
            "status": self.status,
            "applied_revision": self.applied_revision,
            "applied_stops": list(self.applied_stops),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Trip":
        return cls(
            trip_id=value["trip_id"],
            revision=value["revision"],
            origin=value["origin"],
            stops=tuple(value["stops"]),
            completed=tuple(value.get("completed", ())),
            status=value.get("status", "active"),
            applied_revision=value.get("applied_revision"),
            applied_stops=tuple(value.get("applied_stops", ())),
        )


@dataclass(frozen=True)
class Candidate:
    trip_id: str
    revision: int
    stops: tuple[str, ...]
    evidence: dict[str, Any]

    @property
    def digest(self) -> str:
        canonical = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "trip_id": self.trip_id,
            "revision": self.revision,
            "stops": list(self.stops),
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        return cls(value["trip_id"], value["revision"], tuple(value["stops"]), value["evidence"])


@dataclass(frozen=True)
class Approval:
    role: str
    trip_id: str
    revision: int
    candidate_digest: str
    allowed: bool
    reason: str = ""
    rework: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "trip_id": self.trip_id,
            "revision": self.revision,
            "candidate_digest": self.candidate_digest,
            "allowed": self.allowed,
            "reason": self.reason,
            "rework": list(self.rework),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Approval":
        return cls(
            role=value["role"],
            trip_id=value["trip_id"],
            revision=value["revision"],
            candidate_digest=value["candidate_digest"],
            allowed=value["allowed"],
            reason=value.get("reason", ""),
            rework=tuple(value.get("rework", ())),
        )
