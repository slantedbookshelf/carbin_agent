"""Record calls that actually entered a project MCP server."""

from functools import wraps
from inspect import iscoroutinefunction

from ..cabin.tool_trace import ToolCallStore, trace_tool_call


def record_calls(store: ToolCallStore | None, server: str):
    def decorate(action):
        if store is None:
            return action

        if iscoroutinefunction(action):
            @wraps(action)
            async def call(*args, **kwargs):
                with trace_tool_call(store, "mcp", server, action.__name__) as returned:
                    return returned(await action(*args, **kwargs))

            return call

        @wraps(action)
        def call(*args, **kwargs):
            with trace_tool_call(store, "mcp", server, action.__name__) as returned:
                return returned(action(*args, **kwargs))

        return call

    return decorate
