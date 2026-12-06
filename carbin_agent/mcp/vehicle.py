"""Expose the local vehicle simulator to MCP clients over stdio."""

import argparse
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
import sqlite3
from typing import Annotated, Any, Literal

from ..adapters.sqlite_store import SqliteStore
from ..cabin.vehicle import MAX_TEMPERATURE_C, MIN_TEMPERATURE_C, VehicleControls
from ..config import load_local_config
from .trace import record_calls


def _build_server(controls: VehicleControls, store: SqliteStore | None = None):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    from pydantic import Field

    server_name = "carbin-vehicle"
    server = FastMCP(
        server_name,
        instructions="管理本地模拟车辆的空调与车窗，并读取它们的当前状态。",
        log_level="WARNING",
    )
    record_call = record_calls(store, server_name)

    OperationId = Annotated[
        str, Field(min_length=1, max_length=128, description="重试时复用的动作 ID")
    ]
    Temperature = Annotated[
        int, Field(strict=True, ge=MIN_TEMPERATURE_C, le=MAX_TEMPERATURE_C, description="摄氏目标温度")
    ]
    ClimatePower = Annotated[bool, Field(strict=True, description="空调开启状态")]
    Window = Literal["front_left", "front_right", "rear_left", "rear_right"]
    Opening = Annotated[int, Field(strict=True, ge=0, le=100, description="开度百分比，0 为关闭")]
    write_annotations = ToolAnnotations(destructiveHint=False, openWorldHint=False)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    @record_call
    def vehicle_get_state() -> dict[str, Any]:
        """读取模拟空调开关、目标温度、四个车窗开度和状态版本。"""
        return controls.get_state()

    @server.tool(annotations=write_annotations)
    @record_call
    def vehicle_set_climate(
        on: ClimatePower | None = None,
        temperature_c: Temperature | None = None,
        operation_id: OperationId | None = None,
    ) -> dict[str, Any]:
        """设置模拟空调的开关或目标温度，至少提供一项。返回状态和变更回执。"""
        arguments = {
            name: value for name, value in {"on": on, "temperature_c": temperature_c}.items()
            if value is not None
        }
        return controls.execute("vehicle_set_climate", arguments, operation_id)

    @server.tool(annotations=write_annotations)
    @record_call
    def vehicle_set_window(
        window: Window,
        opening_pct: Opening,
        operation_id: OperationId | None = None,
    ) -> dict[str, Any]:
        """将指定模拟车窗设到目标开度，返回状态和变更回执。"""
        return controls.execute(
            "vehicle_set_window", {"window": window, "opening_pct": opening_pct}, operation_id,
        )

    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="运行模拟车控 MCP 服务（stdio）")
    parser.add_argument("--db", type=Path, help="SQLite 数据库路径")
    args = parser.parse_args()
    if find_spec("mcp") is None:
        parser.exit(1, '请先安装 MCP SDK：python -m pip install "mcp>=1.27,<2"\n')

    try:
        database = args.db or load_local_config().db
        with closing(SqliteStore(database)) as store:
            _build_server(VehicleControls(store), store).run(transport="stdio")
    except (ValueError, OSError, sqlite3.Error) as error:
        parser.exit(1, f"车控 MCP 启动失败：{error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
