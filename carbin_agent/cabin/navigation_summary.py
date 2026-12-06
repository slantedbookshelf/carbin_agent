"""Project durable navigation decisions into the facts Lead can report."""

from ..adapters.sqlite_store import Run, SqliteStore
from ..agents.roles import LeadAgent
from ..agents.task_summary import TaskOutcomeView, TaskSummary


def confirmed_navigation_receipt(store: SqliteStore, run: Run) -> dict | None:
    if run.status != "completed":
        return None
    receipt = store.latest_event_detail(run.task_id, "navigation_confirmed")
    if receipt is None or (
        receipt.get("operation_id"), receipt.get("trip_id"), receipt.get("revision"), receipt.get("kind")
    ) != (f"{run.task_id}:navigation", run.trip_id, run.revision, run.kind):
        return None
    return receipt


def describe_run(run: Run, store: SqliteStore) -> str:
    summary = summarize_navigation(store, run)
    return summary.message if summary else f"运行 {run.task_id[:8]} · {run.status}"


def _traffic_gap(store: SqliteStore, task_id: str) -> tuple[str, str] | None:
    for round_index in (1, 0):
        authorized = store.get_step(task_id, f"security:authorize:{round_index}:traffic")
        traffic = store.get_step(task_id, f"worker:{round_index}:traffic")
        if authorized is None and traffic is None:
            continue
        if authorized and authorized.result and not authorized.result["allowed"]:
            return "traffic_not_authorized", "本次路况查询未获授权"
        if traffic is None or traffic.status != "completed":
            return "traffic_unavailable", "本次路况查询未返回结果"
        break
    return None


def summarize_navigation(store: SqliteStore, run: Run) -> TaskSummary | None:
    subject = "取消导航" if run.kind == "cancel" else "模拟导航"
    if run.status == "completed":
        receipt = confirmed_navigation_receipt(store, run)
        if receipt is None:
            view = TaskOutcomeView(
                "pending", subject, pending=("导航生效回执",),
                reason="缺少已核对的导航回执", reason_code="receipt_missing",
            )
        elif run.kind == "cancel":
            view = TaskOutcomeView("success", subject, completed=("模拟导航已取消",))
        else:
            stops = " → ".join(receipt["stops"])
            completed = (f"模拟导航已确认，站点顺序为 {stops}",)
            gap = _traffic_gap(store, run.task_id)
            if gap is None:
                view = TaskOutcomeView("success", subject, completed=completed)
            else:
                code, reason = gap
                view = TaskOutcomeView("partial", subject, completed, ("路况信息",), reason, code)
    elif run.status == "needs_reconciliation":
        view = TaskOutcomeView(
            "pending", subject, pending=("导航生效回执",),
            reason="请恢复该任务以核对提交结果", reason_code="receipt_unconfirmed",
        )
    elif run.status == "failed":
        details = store.latest_event_detail(run.task_id, "run_status") or {}
        code = details.get("reason_code")
        if code == "place_confirmation_required":
            view = TaskOutcomeView("pending", subject, pending=("具体地点",), reason=run.error, reason_code=code)
        else:
            reason = run.error
            if code == "rework_limit":
                reason = "已达到返工轮次上限，路线仍未通过评估"
                if run.error:
                    reason += f"（{run.error}）"
            view = TaskOutcomeView("failed", subject, reason=reason, reason_code=code)
    elif run.status == "superseded":
        view = TaskOutcomeView("superseded", subject, reason=run.error)
    elif run.status == "cancelled":
        view = TaskOutcomeView("cancelled", subject, reason=run.error)
    else:
        return None
    return LeadAgent.summarize(view)
