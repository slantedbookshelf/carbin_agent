"""Role-specific snapshots built at the workflow boundary."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..cabin.domain import Candidate, Trip, TripStatus


@dataclass(frozen=True, slots=True)
class LeadView:
    status: TripStatus
    current_location: str
    destination: str | None
    remaining: tuple[str, ...]

    @classmethod
    def from_trip(cls, trip: Trip | None) -> LeadView | None:
        if trip is None:
            return None
        return cls(
            trip.status,
            trip.completed[-1] if trip.completed else trip.origin,
            trip.stops[-1] if trip.stops else None,
            trip.remaining,
        )


@dataclass(frozen=True, slots=True)
class SecurityReviewView:
    trip_id: str
    revision: int
    status: TripStatus
    action: str
    candidate_trip_id: str
    candidate_revision: int
    candidate_digest: str
    stop_count: int

    @classmethod
    def from_candidate(cls, trip: Trip, candidate: Candidate) -> SecurityReviewView:
        return cls(
            trip.trip_id, trip.revision, trip.status,
            "cancel" if trip.status == "cancelling" else "route",
            candidate.trip_id, candidate.revision, candidate.digest, len(candidate.stops),
        )


def _nonnegative_int(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _stops(value: Any, allowed: tuple[str, ...]) -> tuple[str, ...] | None:
    if isinstance(value, (list, tuple)) and all(isinstance(stop, str) and stop in allowed for stop in value):
        return tuple(value)
    return None


def _timestamp(value: Any) -> str | None:
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value).isoformat()
        except ValueError:
            pass
    return None


@dataclass(frozen=True, slots=True)
class MapEvidenceView:
    revision: int | None
    stops: tuple[str, ...] | None
    source: str | None
    collected_at: str | None
    eta_minutes: int | None
    distance_m: int | None
    duration_s: int | None

    @classmethod
    def from_result(cls, result: Any, remaining: tuple[str, ...]) -> MapEvidenceView | None:
        if not isinstance(result, dict):
            return None
        source = result.get("source")
        return cls(
            _nonnegative_int(result.get("revision")), _stops(result.get("stops"), remaining),
            source if isinstance(source, str) and source in {"amap", "simulated_map"} else None,
            _timestamp(result.get("collected_at")), _nonnegative_int(result.get("eta_minutes")),
            _nonnegative_int(result.get("distance_m")), _nonnegative_int(result.get("duration_s")),
        )


@dataclass(frozen=True, slots=True)
class TrafficEvidenceView:
    revision: int | None
    stops: tuple[str, ...] | None
    source: str | None
    collected_at: str | None
    delay_minutes: int | None

    @classmethod
    def from_result(cls, result: Any, remaining: tuple[str, ...]) -> TrafficEvidenceView | None:
        if not isinstance(result, dict):
            return None
        source = result.get("source")
        return cls(
            _nonnegative_int(result.get("revision")), _stops(result.get("stops"), remaining),
            source if isinstance(source, str) and source == "simulated_traffic" else None,
            _timestamp(result.get("collected_at")), _nonnegative_int(result.get("delay_minutes")),
        )

# 把当前行程和待审核的导航方案整理成一个只读的数据对象，交给 Critic Agent 进行审核。
@dataclass(frozen=True, slots=True)
class CriticReviewView:
    revision: int
    status: TripStatus
    remaining: tuple[str, ...]
    candidate_trip_id: str
    candidate_revision: int
    candidate_digest: str
    candidate_stops: tuple[str, ...] | None
    map_evidence: MapEvidenceView | None
    traffic_evidence: TrafficEvidenceView | None

    @classmethod
    def from_candidate(cls, trip: Trip, candidate: Candidate) -> CriticReviewView:
        remaining = trip.remaining
        return cls(
            trip.revision, trip.status, remaining,
            candidate.trip_id, candidate.revision, candidate.digest, _stops(candidate.stops, remaining),
            MapEvidenceView.from_result(candidate.evidence.get("map"), remaining),
            TrafficEvidenceView.from_result(candidate.evidence.get("traffic"), remaining),
        )
