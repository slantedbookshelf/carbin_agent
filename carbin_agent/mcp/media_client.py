"""Connect the cockpit to its local NetEase MCP server over stdio."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import sys


@asynccontextmanager
async def connect_media(database: Path, *, memory_mode: bool = False):
    if sys.platform != "win32":
        raise ConnectionError("网易云音乐 MCP 需要 Windows 客户端")
    try:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client
    except ImportError as error:
        raise ConnectionError("当前座舱缺少 MCP SDK") from error

    project = Path(__file__).resolve().parents[2]
    media_python = project / ".venv-media" / "Scripts" / "python.exe"
    arguments = ["-B", "-X", "utf8", "-m", "carbin_agent.mcp.media", "--db", str(database.resolve())]
    if memory_mode:
        arguments.append("--memory")
    server = StdioServerParameters(
        command=str(media_python) if media_python.is_file() else sys.executable,
        args=arguments,
        cwd=project,
    )
    try:
        async with asyncio.timeout(15), stdio_client(server) as (read, write), ClientSession(read, write) as session:
            await session.initialize()

            async def call(tool: str, arguments: dict) -> dict:
                result = await session.call_tool(tool, arguments)
                if result.isError or not isinstance(result.structuredContent, dict):
                    raise ConnectionError("网易云 MCP 工具未返回可用结果")
                return result.structuredContent

            yield call
    except (OSError, ExceptionGroup) as error:
        raise ConnectionError("网易云 MCP 连接失败") from error
