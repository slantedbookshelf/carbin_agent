"""Read the recorded navigation steps for the cockpit's task view."""

from ..adapters.sqlite_store import Run, SqliteStore, StepRecord
from ..agents.task_summary import TaskSummary


_TOOL_NAMES = {"map": "地图", "traffic": "路况"}
_RECEIPT_FIELDS = ("operation_id", "revision", "kind", "stops", "applied_at")
_STEP_OUTPUT_FIELDS = {
    "plan": ("tools",),
    "authorization": ("allowed", "reason", "task_digest"),
    "map": ("origin", "stops", "revision", "source", "eta_minutes", "duration_s", "distance_m", "collected_at"),
    "traffic": ("stops", "revision", "source", "delay_minutes", "collected_at"),
    "security": ("allowed", "reason", "revision", "candidate_digest"),
    "critic": ("allowed", "reason", "revision", "candidate_digest", "rework", "skill"),
    "navigation": _RECEIPT_FIELDS,
}


def _fields(data: dict, names: tuple[str, ...]) -> dict:
    return {name: data[name] for name in names if name in data}


def _tool_list(names: list[str]) -> str:
    return "、".join(_TOOL_NAMES.get(name, name) for name in names)


def _node(
    event: dict, node_id: str, role: str, label: str, status: str, message: str, *,
    output: dict | None = None, error: str | None = None, round_number: int | None = None,
    step_id: str | None = None, attempt: int | None = None, duration_ms: int | None = None,
) -> dict:
    return {
        "id": node_id,
        "role": role,
        "label": label,
        "status": status,
        "message": message,
        "round": round_number,
        "attempt": attempt,
        "at": event["created_at"],
        "duration_ms": duration_ms,
        "output": output,
        "error": error,
        "step_id": step_id,
    }


def _step_label(step_id: str) -> tuple[str, str, str, int | None]:
    if step_id == "lead:plan":
        return "Lead", "编制计划", "plan", None
    if step_id == "navigation":
        return "导航", "提交并获取回执", "navigation", None
    parts = step_id.split(":")
    role, tool = parts[0], parts[-1]
    if len(parts) == 4 and role in {"security", "runtime"} and parts[1] == "authorize" and parts[2].isdigit():
        actor = "Security" if role == "security" else "工作流"
        return actor, f"授权{_TOOL_NAMES.get(tool, tool)}查询", "authorization", int(parts[2]) + 1
    if len(parts) == 3 and role in {"worker", "runtime"} and parts[1].isdigit():
        actor = "Worker" if role == "worker" else "工作流"
        return actor, f"{_TOOL_NAMES.get(tool, tool)}查询", tool, int(parts[1]) + 1
    if len(parts) == 2 and role in {"security", "critic"} and parts[1].isdigit():
        label = "提交前检查" if role == "security" else "评估候选路线"
        return role.title(), label, role, int(parts[1]) + 1
    return "工作流", step_id, "unknown", None


def _completed_result(kind: str, output: dict) -> tuple[str, str]:
    if kind == "plan":
        tools = _tool_list(output.get("tools", []))
        return "completed", f"计划查询{tools}" if tools else "计划已生成"
    if kind in {"authorization", "security", "critic"}:
        if output.get("allowed") is True:
            return "completed", "已授权" if kind == "authorization" else "检查通过"
        if output.get("allowed") is False:
            if kind == "critic" and output.get("rework"):
                request = f"要求返工（{_tool_list(output['rework'])}）"
                return "rework", " · ".join(filter(None, (request, output.get("reason"))))
            return "denied", output.get("reason") or "未通过"
        return "completed", "已返回决定"
    if kind == "map":
        stops = " → ".join(output.get("stops", []))
        eta = output.get("eta_minutes")
        if eta is None and type(output.get("duration_s")) in {int, float}:
            eta = round(output["duration_s"] / 60)
        message = "，".join(part for part in (stops, f"预计 {eta} 分钟" if eta is not None else "") if part)
        return "completed", message or "已取得地图结果"
    if kind == "traffic" and output.get("delay_minutes") is not None:
        return "completed", f"预计延误 {output['delay_minutes']} 分钟"
    if kind == "navigation":
        return "completed", "已取得提交回执"
    return "completed", "已返回结果"


def _step_node(
    event: dict, start: dict | None, record: StepRecord | None, *, running: bool = False,
    previous_result: bool = False, navigation_actor: str | None = None,
) -> dict:
    detail = event["detail"]
    step_id, attempt = detail["step_id"], detail["attempt"]
    role, label, kind, round_number = _step_label(step_id)
    if kind == "navigation" and navigation_actor is not None:
        role = navigation_actor
    node_id = f"step:{step_id}:{attempt}"
    recovered = (
        kind == "navigation" and event["kind"] == "step_completed"
        and (previous_result or detail.get("recovered") is True)
    )
    output = error = duration = None
    if event["kind"] == "step_started":
        status, message = ("running", "执行中") if running else ("interrupted", "已启动，尚无完成记录")
    elif event["kind"] == "step_failed":
        error = detail.get("error")
        status, message = "failed", error or "调用失败"
    else:
        if record is not None and record.result is not None:
            output = _fields(record.result, _STEP_OUTPUT_FIELDS.get(kind, ())) or None
        status, message = _completed_result(kind, output or {})
        if recovered:
            if previous_result:
                node_id += ":recovered"
            label, message = "查回导航回执", "已找到原动作的回执"
    if start is not None and event["kind"] != "step_started" and not recovered:
        duration = max(0, round((event["created_at"] - start["created_at"]) * 1000))
    node = _node(
        event, node_id, role, label, status, message, output=output, error=error,
        round_number=round_number, step_id=step_id, attempt=attempt, duration_ms=duration,
    )
    if kind in {"map", "traffic", "navigation"}:
        tool = kind if kind != "navigation" else ("lookup_navigation" if recovered else "apply_navigation")
        node["tool"] = {"source": "local", "name": tool}
    skill = (output or {}).get("skill") or (start or event)["detail"].get("skill")
    if skill:
        node["skill"] = skill
    return node


def _registered_nodes(event: dict) -> list[dict]:
    detail = event["detail"]
    nodes = []
    if isinstance(detail.get("intent"), dict):
        intent = _fields(detail["intent"], ("kind", "origin", "stops", "old_stop", "new_stop"))
        kind = intent.get("kind")
        message = "已解析导航意图"
        if kind == "start":
            message = " → ".join(place for place in (intent.get("origin"), *intent.get("stops", [])) if place)
        elif kind == "replace_stop":
            message = f"将 {intent.get('old_stop')} 改为 {intent.get('new_stop')}"
        elif kind == "cancel":
            message = "取消当前导航"
        nodes.append(_node(event, f"intent:{event['seq']}", "Lead", "解析意图", "completed", message, output=intent))
    nodes.append(_node(
        event, f"registered:{event['seq']}", "工作流", "登记任务", "completed", f"行程版本 v{detail['revision']}",
        output=_fields(detail, ("kind", "revision", "experiment")),
    ))
    return nodes


def build_task_nodes(
    store: SqliteStore, run: Run, summary: TaskSummary | None, *, events: list[dict], active: bool,
) -> list[dict]:
    """Combine event history and attempt outputs from the same read snapshot."""
    attempts = store.get_step_attempts(run.task_id)
    starts: dict[tuple[str, int], dict] = {}
    navigation_actors: dict[tuple[str, int], str] = {}
    finished: set[tuple[str, int]] = set()
    latest_attempt: dict[str, int] = {}
    nodes: list[tuple[int, dict]] = []
    latest_stage_seq = 0
    navigation_actor = None
    for event in events:
        seq, kind, detail = event["seq"], event["kind"], event["detail"]
        if kind == "run_created":
            nodes.extend((seq, node) for node in _registered_nodes(event))
        elif kind == "step_started":
            step_id, attempt = detail["step_id"], detail["attempt"]
            starts[(step_id, attempt)] = event
            if step_id == "navigation" and navigation_actor:
                navigation_actors[(step_id, attempt)] = navigation_actor
            latest_attempt[step_id] = attempt
        elif kind in {"step_failed", "step_completed"}:
            key = detail["step_id"], detail["attempt"]
            nodes.append((seq, _step_node(
                event, starts.get(key), attempts.get(key), previous_result=key in finished,
                navigation_actor=navigation_actors.get(key),
            )))
            finished.add(key)
        elif kind == "stage_checkpoint":
            latest_stage_seq = seq
            if event["node"] == "submitting":
                navigation_actor = {"worker": "Worker", "runtime": "工作流"}.get(detail.get("executor"))
            if event["node"] == "executing" and detail.get("round", 0) > 0:
                nodes.append((seq, _node(
                    event, f"rework:{seq}", "工作流", "派发局部返工", "rework",
                    f"重新执行{_tool_list(detail['workers'])}查询", output=_fields(detail, ("revision", "round", "workers")),
                    round_number=detail["round"] + 1,
                )))
        elif kind == "navigation_confirmed":
            message = "模拟导航已取消" if detail["kind"] == "cancel" else "路线已生效"
            nodes.append((seq, _node(
                event, f"confirmed:{seq}", "工作流", "核对导航回执", "completed", message,
                output=_fields(detail, _RECEIPT_FIELDS),
            )))
        elif kind == "run_status" and detail.get("status") == "needs_reconciliation":
            nodes.append((seq, _node(
                event, f"run-status:{seq}", "工作流", "等待回执核对", "pending", "导航提交结果待核对",
                output=_fields(detail, ("status",)), error=detail.get("error"),
            )))

    for (step_id, attempt), event in starts.items():
        key = step_id, attempt
        if key in finished:
            continue
        running = (
            active and run.status == "running" and latest_attempt[step_id] == attempt
            and event["seq"] > latest_stage_seq
        )
        nodes.append((event["seq"], _step_node(
            event, None, attempts.get(key), running=running, navigation_actor=navigation_actors.get(key),
        )))

    result = [node for _, node in sorted(nodes, key=lambda pair: pair[0])]
    if summary is not None and events:
        status = "completed" if summary.outcome == "success" else summary.outcome
        result.append(_node(
            events[-1], "lead:summary", "Lead", "汇总结果", status, summary.message, output=summary.to_dict(),
        ))
    return result
