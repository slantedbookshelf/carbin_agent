"""Shared vehicle control rules for the cabin and the MCP server."""

from typing import Any, Protocol
from uuid import uuid4

from .domain import VEHICLE_WINDOW_LABELS


WINDOWS = tuple(VEHICLE_WINDOW_LABELS)
MIN_TEMPERATURE_C = 16
MAX_TEMPERATURE_C = 30


def default_vehicle_state() -> dict[str, Any]:
    return {
        "climate": {"on": True, "temperature_c": 26},
        "windows": dict.fromkeys(WINDOWS, 0),
        "revision": 0,
        "updated_at": None,
    }


def validate_vehicle_action(tool: str, arguments: dict[str, Any]) -> dict[str, bool | int]:
    if not isinstance(arguments, dict):
        raise ValueError("车控参数需要是对象")
    if tool == "vehicle_set_climate":
        if not arguments or arguments.keys() - {"on", "temperature_c"}:
            raise ValueError("请指定空调开关或目标温度")
        if "on" in arguments and type(arguments["on"]) is not bool:
            raise ValueError("空调开关需要是布尔值")
        if "temperature_c" in arguments:
            temperature = arguments["temperature_c"]
            if type(temperature) is not int or not MIN_TEMPERATURE_C <= temperature <= MAX_TEMPERATURE_C:
                raise ValueError(f"空调温度需要是 {MIN_TEMPERATURE_C}–{MAX_TEMPERATURE_C}°C 的整数")
        return {f"climate.{name}": value for name, value in arguments.items()}

    if tool == "vehicle_set_window":
        window = arguments.get("window")
        if window not in WINDOWS:
            raise ValueError("请选择左前、右前、左后或右后车窗")
        if arguments.keys() - {"window", "opening_pct"}:
            raise ValueError("车窗设置含未知参数")
        opening = arguments.get("opening_pct")
        if type(opening) is not int or not 0 <= opening <= 100:
            raise ValueError("车窗开度需要是 0–100% 的整数")
        return {f"windows.{window}": opening}

    raise ValueError(f"未知车控工具：{tool}")


class _VehicleStore(Protocol):
    def get_vehicle_state(self) -> dict[str, Any]: ...

    def apply_vehicle_action(
        self, operation_id: str, tool: str, arguments: dict[str, Any], updates: dict[str, bool | int],
        *, expected_revision: int | None = None,
    ) -> dict[str, Any]: ...


class VehicleControls:
    def __init__(self, store: _VehicleStore) -> None:
        self._store = store

    def get_state(self) -> dict[str, Any]:
        return self._store.get_vehicle_state()

    def execute(
        self, tool: str, arguments: dict[str, Any], operation_id: str | None = None,
        *, expected_revision: int | None = None,
    ) -> dict[str, Any]:
        updates = validate_vehicle_action(tool, arguments)
        if operation_id is None:
            operation_id = uuid4().hex
        if not isinstance(operation_id, str) or not operation_id.strip() or len(operation_id) > 128:
            raise ValueError("动作 ID 需要是 1–128 个字符的非空文本")
        if expected_revision is None:
            return self._store.apply_vehicle_action(operation_id, tool, arguments, updates)
        return self._store.apply_vehicle_action(operation_id, tool, arguments, updates, expected_revision=expected_revision)
