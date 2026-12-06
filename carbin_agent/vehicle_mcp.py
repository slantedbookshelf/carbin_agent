"""Compatibility entry point for the vehicle MCP server."""

from .mcp.vehicle import main


if __name__ == "__main__":
    raise SystemExit(main())
