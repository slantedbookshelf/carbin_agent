"""Expose explicit cabin navigation to MCP clients over stdio."""

import argparse
import asyncio
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
import shlex
import sqlite3
from typing import TYPE_CHECKING, Annotated, Any

from ..adapters.sqlite_store import Run, SqliteStore
from ..bootstrap import build
from ..cabin.navigation_summary import confirmed_navigation_receipt, summarize_navigation
from ..config import load_amap_provider, load_local_config
from .trace import record_calls

if TYPE_CHECKING:
    from ..adapters.amap import AmapProvider


def _route_points(origin: str, stops: list[str]) -> tuple[str, list[str]]:
    start = origin.strip()
    destinations = [stop.strip() for stop in stops]
    if not start or not destinations or not all(destinations):
        raise ValueError("请填写起点和至少一个站点，最后一个站点为终点")
    return start, destinations


def _action_result(store: SqliteStore, run: Run) -> dict[str, Any]:
    trip = store.get_trip(run.trip_id)
    receipt = confirmed_navigation_receipt(store, run)
    summary = summarize_navigation(store, run)
    route = (
        store.applied_navigation_route(trip)
        if receipt is not None and trip is not None and trip.applied_revision == run.revision else None
    )
    return {
        "status": run.status,
        "error": run.error,
        "task_id": run.task_id,
        "operation_id": f"{run.task_id}:navigation",
        "receipt": receipt,
        "trip": trip.to_dict() if trip is not None else None,
        "route": route,
        "summary": summary.to_dict() if summary else None,
    }


def _build_server(store: SqliteStore, provider: "AmapProvider | None"):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    from pydantic import Field

    server_name = "carbin-navigation"
    server = FastMCP(
        server_name,
        instructions="查询指定地点与驾车路线，并通过座舱工作流启动模拟导航。",
        log_level="WARNING",
    )
    record_call = record_calls(store, server_name)
    commands, workflow = build(store, map_provider=provider)
    apply_lock = asyncio.Lock()
    Place = Annotated[str, Field(strict=True, min_length=1, description="地点名称、地址或经纬度")]
    Stops = Annotated[list[Place], Field(min_length=1, description="按顺序填写，最后一项为终点")]
    map_read = ToolAnnotations(readOnlyHint=True, openWorldHint=True)

    def require_provider() -> "AmapProvider":
        if provider is None:
            raise ValueError("请设置 CARBIN_AMAP_KEY 或 carbin.local.toml 中的 navigation.amap_key")
        return provider

    @server.tool(annotations=map_read)
    @record_call
    async def navigation_search_places(
        query: Annotated[str, Field(strict=True, min_length=1, description="明确的地点名称或地址")],
        city: Annotated[str, Field(strict=True, description="可选的城市名或城市代码")] | None = None,
    ) -> dict[str, Any]:
        """用高德搜索指定地点，返回地址和坐标候选。"""
        query = query.strip()
        if not query:
            raise ValueError("地点名称不能为空")
        city = (city or "").strip() or None
        places = await require_provider().search_places(query, city=city)
        return {"source": "amap", "query": query, "city": city, "places": places}

    @server.tool(annotations=map_read)
    @record_call
    async def navigation_plan_route(origin: Place, stops: Stops) -> dict[str, Any]:
        """用高德预览途经各站点的驾车路线，返回距离、预计用时和路径。"""
        origin, stops = _route_points(origin, stops)
        return await require_provider().plan_route(origin, stops)

    @server.tool(annotations=ToolAnnotations(destructiveHint=False, openWorldHint=provider is not None))
    @record_call
    async def navigation_apply_route(origin: Place, stops: Stops) -> dict[str, Any]:
        """启动指定的座舱行程，返回任务汇总及经过核对的模拟导航回执。"""
        origin, stops = _route_points(origin, stops)
        async with apply_lock:
            active = store.get_trip()
            if (
                active is not None and active.status == "active"
                and (active.origin, active.stops) == (origin, tuple(stops))
            ):
                previous = store.latest_run(active.trip_id)
                if (
                    previous is not None and previous.kind == "route" and previous.revision == active.revision
                    and (previous.status != "failed" or active.applied_revision is not None)
                ):
                    return _action_result(store, previous)
            submission = await commands.submit(shlex.join(["/start", origin, *stops]))
        if submission.task_id is None:
            raise RuntimeError(submission.message)
        run = await workflow.execute(submission.task_id)
        return _action_result(store, run)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    @record_call
    def navigation_get_receipt(
        operation_id: Annotated[str, Field(strict=True, min_length=1, description="提交返回的导航动作 ID")],
    ) -> dict[str, Any]:
        """按动作 ID 查询座舱导航回执。"""
        operation_id = operation_id.strip()
        if not operation_id:
            raise ValueError("导航动作 ID 不能为空")
        receipt = store.navigation_receipt(operation_id)
        return {"operation_id": operation_id, "found": receipt is not None, "receipt": receipt}

    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="运行座舱导航 MCP 服务（stdio）")
    parser.add_argument("--db", type=Path, help="SQLite 数据库路径")
    args = parser.parse_args()
    if find_spec("mcp") is None:
        parser.exit(1, '请先安装 MCP SDK：python -m pip install "mcp>=1.27,<2"\n')

    try:
        config = load_local_config()
        provider = load_amap_provider(config)
        with closing(SqliteStore(args.db or config.db)) as store:
            _build_server(store, provider).run(transport="stdio")
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"导航 MCP 启动失败：{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
