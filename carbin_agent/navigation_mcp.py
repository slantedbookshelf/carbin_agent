"""Compatibility entry point for the navigation MCP server."""

from .mcp.navigation import main


if __name__ == "__main__":
    raise SystemExit(main())
