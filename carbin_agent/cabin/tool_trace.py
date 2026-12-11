"""Record returned tool results for the loopback cockpit view."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
import json
import logging
import sqlite3
from time import monotonic, time
from typing import Protocol


class ToolCallStore(Protocol):
    def record_tool_call(self, detail: dict) -> None: ...


_LOG = logging.getLogger(__name__)
_RESULT_LIMIT = 12_000


def conversation_tool_calls(nodes: list[dict]) -> list[dict]:
    """Expose returned tools from an already scoped conversation."""
    calls = []
    for node in nodes:
        tool = node.get("tool")
        if not tool or node["status"] not in {"completed", "failed"}:
            continue
        calls.append({
            "id": f"turn-tool:{node['id']}",
            "source": tool["source"],
            "service": tool.get("service"),
            "tool": tool["name"],
            "actor": node.get("role"),
            "status": node["status"],
            "at": node["at"],
            "duration_ms": node.get("duration_ms"),
            "error": node.get("error"),
            "result": node.get("output"),
        })
    return calls


@contextmanager
def trace_tool_call(
    store: ToolCallStore | None, source: str, service: str, tool: str,
) -> Iterator[Callable[[dict], dict]]:
    started = monotonic()

    def record(result: dict | None, error: str | None = None) -> None:
        if store is None:
            return
        try:
            serialized = json.dumps(result, ensure_ascii=False, indent=2)
            truncated = len(serialized) > _RESULT_LIMIT
            store.record_tool_call({
                "source": source, "service": service, "tool": tool, "at": time(),
                "duration_ms": round((monotonic() - started) * 1000),
                "status": "failed" if error is not None else "completed", "error": error,
                "result": None if truncated else result,
                "result_preview": serialized[:_RESULT_LIMIT] if truncated else None,
            })
        except (OSError, sqlite3.Error, TypeError, ValueError):
            _LOG.warning("Could not record tool call for %s", tool)

    def returned(result: dict) -> dict:
        record(result)
        return result

    try:
        yield returned
    except Exception as error:
        record(None, str(error) if isinstance(error, ValueError) and str(error) else type(error).__name__)
        raise
