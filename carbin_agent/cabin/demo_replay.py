"""Replay cabin commands and navigation recovery against temporary databases."""

from contextlib import closing
from pathlib import Path

from ..adapters.sqlite_store import SqliteStore
from ..bootstrap import build
from .domain import Trip
from .navigation_summary import confirmed_navigation_receipt, describe_run
from .workflow import CabinCommands, TripWorkflow


class DemoInterruption(BaseException):
    """Simulate a process stopping after navigation commits."""


class DemoStore(SqliteStore):
    lose_next_receipt = False

    def apply_navigation(
        self, trip_id: str, revision: int, operation_id: str, kind: str, stops: tuple[str, ...]
    ) -> dict:
        receipt = super().apply_navigation(trip_id, revision, operation_id, kind, stops)
        if self.lose_next_receipt:
            self.lose_next_receipt = False
            raise DemoInterruption()
        return receipt


async def run_demo(path: Path) -> None:
    with closing(DemoStore(path)) as store:
        if store.get_trip() is not None:
            raise ValueError("演示需要空数据库，请选择新路径")
        commands, workflow = build(store)
        start = await commands.submit("/start 公司 超市 家")
        assert start.task_id is not None
        initial = await workflow.execute(start.task_id)
        print(describe_run(initial, store))
        if initial.status != "completed":
            raise RuntimeError("初始导航未确认")
        print((await commands.submit("等会儿下雨吗？")).message)

        change = await commands.submit("把超市换成商场，最后还是回家")
        assert change.task_id is not None
        print(change.message)
        store.lose_next_receipt = True
        try:
            await workflow.execute(change.task_id)
        except DemoInterruption:
            print("模拟中断：导航已写入，运行时尚未保存回执")

    with closing(SqliteStore(path)) as store:
        commands, workflow = build(store)
        recovered = await workflow.execute(change.task_id)
        print(describe_run(recovered, store))
        if recovered.status != "completed":
            raise RuntimeError("导航恢复失败")
        print((await commands.submit("/arrive 商场")).message)
        print((await commands.submit("/arrive 家")).message)


def _verify(condition: bool, failure: str) -> None:
    if not condition:
        raise RuntimeError(f"组合回放验证失败：{failure}")


async def replay_home_trip(store: SqliteStore, commands: CabinCommands, workflow: TripWorkflow) -> None:
    async def navigate(text: str, stops: tuple[str, ...], revision: int) -> Trip:
        submission = await commands.submit(text)
        if submission.task_id is None:
            raise RuntimeError(f"组合回放未登记导航：{submission.message}")
        run = await workflow.execute(submission.task_id)
        receipt = confirmed_navigation_receipt(store, run)
        trip = store.get_trip()
        expected = (revision, stops)
        if receipt is None or trip is None or (
            receipt["revision"], tuple(receipt["stops"])
        ) != expected or (trip.applied_revision, trip.applied_stops) != expected:
            raise RuntimeError(f"组合回放未确认导航：{run.error or submission.message}")
        print(f"导航 v{revision} 已确认，{' → '.join(stops)}")
        return trip

    _verify(store.get_trip() is None and not store.recent_vehicle_actions(), "场景仍有上次行程或车控回执")
    initial = store.get_vehicle_state()
    _verify(initial["climate"] == {"on": True, "temperature_c": 26}
            and all(value == 0 for value in initial["windows"].values()), "车辆未恢复预设")

    trip = await navigate("从公司出发，先去超市再回家", ("超市", "家"), 1)
    _verify(trip.origin == "公司" and trip.remaining == ("超市", "家"), "起点或下一站不符")
    control = await commands.submit("空调调到 22 度，副驾车窗开一半")
    result = control.vehicle_result or {}
    vehicle = store.get_vehicle_state()
    _verify(control.summary is not None and control.summary.outcome == "success"
            and [receipt["tool"] for receipt in result.get("receipts", [])] == [
                "vehicle_set_climate", "vehicle_set_window",
            ] and result.get("state") == vehicle
            and vehicle["climate"]["temperature_c"] == 22 and vehicle["windows"]["front_right"] == 50,
            "车控回执和车辆状态不符")
    print(control.message)

    weather = await commands.submit("等会儿下雨吗？")
    _verify("公司天气：多云" in weather.message and store.get_trip() == trip, "天气插话后行程发生变化")
    print(weather.message)

    trip = await navigate("把超市换成商场，最后还是回家", ("商场", "家"), 2)
    for stop, remaining, status in (("商场", ("家",), "active"), ("家", (), "completed")):
        arrived = await commands.submit(f"/arrive {stop}")
        current = store.get_trip()
        _verify(current is not None and current.trip_id == trip.trip_id and current.completed[-1:] == (stop,)
                and current.remaining == remaining and current.status == status, f"到达{stop}后状态不符")
        print(arrived.message)
