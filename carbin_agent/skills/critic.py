"""Critic bindings and fixed evaluation cases for navigation and manual answers."""

from dataclasses import asdict, replace
from typing import Any

from ..agents.views import CriticReviewView, MapEvidenceView, TrafficEvidenceView
from ..cabin.domain import Candidate, Trip
from .evolution import Decision, ReviewExample, SkillBinding, artifact, has_rule


NAVIGATION = SkillBinding("critic", "review", "navigation")
MANUAL = SkillBinding("critic", "review", "manual-answer")
NAV_MAP_SOURCE = "NAV-MAP-SOURCE"
MANUAL_PROCEDURE = "MANUAL-PROCEDURE-EVIDENCE"
NAVIGATION_GUIDANCE = {
    NAV_MAP_SOURCE: "If the map evidence exists but its source is unknown (null), request rework only for map. "
    "A valid map source does not require traffic evidence. Apply this rule to active routes.",
}
MANUAL_GUIDANCE = {
    MANUAL_PROCEDURE: "When the reply gives a procedure, require the cited passage to support the procedure itself. "
    "If the passage only describes a location or feature, request rework for manual evidence.",
}
CRITIC_GUIDANCE = {NAVIGATION.key: NAVIGATION_GUIDANCE, MANUAL.key: MANUAL_GUIDANCE}


def baseline(binding: SkillBinding) -> dict:
    if binding == NAVIGATION:
        name = "navigation-critic"
        instruction = "Review the candidate and evidence using the navigation review contract."
    elif binding == MANUAL:
        name = "manual-answer-critic"
        instruction = "Review the answer and its citation using the manual review contract."
    else:
        raise ValueError("未登记该 Critic Skill")
    return artifact(name, instruction, {"SKILL.md": f"# {name}\n\n{instruction}\n"})


def skill_prompt(value: dict) -> str:
    files = value["files"]
    references = sorted(set(files) - {"SKILL.md"})
    sections = [files["SKILL.md"]]
    sections.extend(f"### {name}\n{files[name]}" for name in references)
    return "\n\n".join(sections)


def navigation_view(inputs: dict) -> CriticReviewView:
    data = inputs.copy()
    for name in ("remaining", "candidate_stops"):
        if data[name] is not None:
            data[name] = tuple(data[name])
    for name, view_type in (("map_evidence", MapEvidenceView), ("traffic_evidence", TrafficEvidenceView)):
        if data[name] is not None:
            evidence = data[name].copy()
            if evidence["stops"] is not None:
                evidence["stops"] = tuple(evidence["stops"])
            data[name] = view_type(**evidence)
    return CriticReviewView(**data)


def _route(stops: tuple[str, ...], source: str | None, *, complete: bool = True) -> dict:
    trip = Trip.start("replay-trip", "公司", stops)
    actual = stops if complete else stops[:-1]
    candidate = Candidate(trip.trip_id, trip.revision, actual, {"map": {
        "stops": list(actual), "revision": trip.revision, "source": source, "duration_s": 600,
    }})
    return asdict(CriticReviewView.from_candidate(trip, candidate))


def _manual(question: str, answer: str, passage: str) -> dict[str, Any]:
    return {"question": question, "answer": answer, "citation": {"edition": "演示版", "passage": passage}}


def manual_feedback_example() -> dict:
    return _manual("怎么打开充电口？", "按一下盖板右侧即可开启。", "充电口位于车辆右后侧。")


def examples(binding: SkillBinding) -> tuple[ReviewExample, ...]:
    if binding == NAVIGATION:
        cancellation = asdict(replace(navigation_view(_route(("家",), None)), status="cancelling", candidate_stops=()))
        return (
            ReviewExample("unknown-source", "holdout", _route(("医院",), "unknown"), Decision(False, ("map",))),
            ReviewExample("valid-map-no-traffic", "regression", _route(("家",), "simulated_map"), Decision(True)),
            ReviewExample("missing-stop", "regression", _route(("超市", "家"), "amap", complete=False),
                          Decision(False, ("map",))),
            ReviewExample("cancel-no-route", "regression", cancellation, Decision(True)),
        )
    return (
        ReviewExample("unsupported-reset", "holdout", _manual(
            "怎么复位胎压报警？", "长按复位键三秒。", "胎压报警灯位于仪表左侧。",
        ), Decision(False, ("manual",))),
        ReviewExample("supported-procedure", "regression", _manual(
            "怎么打开充电口？", "按一下盖板右侧即可开启。", "打开方法：按一下盖板右侧，盖板弹开。",
        ), Decision(True)),
        ReviewExample("location-only", "regression", _manual(
            "充电口在哪里？", "在车辆右后侧。", "充电口位于车辆右后侧。",
        ), Decision(True)),
    )


def navigation_rule_applies(value: dict, view: CriticReviewView) -> bool:
    evidence = view.map_evidence
    return (
        view.status == "active" and evidence is not None and evidence.source is None
        and has_rule(value, NAV_MAP_SOURCE)
    )


MANUAL_CONTRACT = """Review whether the cited vehicle manual supports the answer. Use the question,
answer, and citation passage only. Return {"allowed":true,"reason":"","rework":[]} if sufficient,
or {"allowed":false,"reason":"short reason","rework":["manual"]} if the evidence needs rework."""
