"""Expose the local NetEase Cloud Music client over MCP stdio."""

import argparse
import asyncio
import base64
from collections.abc import Awaitable, Callable
from contextlib import ExitStack, closing
from http.client import HTTPException
from importlib.util import find_spec
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
from typing import Annotated, Any, Literal
from unicodedata import normalize
from urllib.parse import parse_qs, urlencode, urlsplit
from urllib.request import Request, urlopen

from ..adapters.netease_music import NetEaseMusic, PlayerError
from ..adapters.sqlite_store import SqliteStore
from ..config import load_local_config
from .trace import record_calls


_LOG = logging.getLogger(__name__)
_NETEASE_HOSTS = {"music.163.com", "y.music.163.com"}
_SONG_SEARCH_URL = "https://music.163.com/api/search/get/web"
_MEDIA_ID = re.compile(r"[1-9][0-9]{0,18}")
_MediaType = Literal["song", "playlist"]


def _parse_media_id(kind: _MediaType, reference: str) -> str:
    value = reference.strip()
    if _MEDIA_ID.fullmatch(value):
        return value

    try:
        url = urlsplit(value)
        if url.scheme in {"http", "https"} and url.netloc.lower() in _NETEASE_HOSTS:
            if url.path in {"", "/"} and url.fragment.startswith("/") and not url.fragment.startswith("//"):
                url = urlsplit(url.fragment)
            match = re.fullmatch(rf"/(?:m/)?{kind}(?:/([0-9]+))?/?", url.path)
            if match:
                query_ids = parse_qs(url.query, keep_blank_values=True).get("id", [])
                path_id = match[1]
                ids = [path_id, *query_ids] if path_id else query_ids
                if len(ids) == 1 and _MEDIA_ID.fullmatch(ids[0]):
                    return ids[0]
    except ValueError:
        pass
    label = "歌曲" if kind == "song" else "歌单"
    raise ValueError(f"请提供网易云的完整{label}分享链接或数字 ID")


def _submit_playback(kind: _MediaType, reference: str) -> dict[str, Any]:
    try:
        media_id = _parse_media_id(kind, reference)
    except ValueError as error:
        return {"status": "invalid_request", "message": str(error)}
    if sys.platform != "win32":
        return {"status": "unsupported_platform", "message": "网易云播放指令需要在 Windows 客户端所在的电脑运行"}

    command = {"type": kind, "id": media_id, "cmd": "play"}
    encoded = base64.b64encode(json.dumps(command, separators=(",", ":")).encode("utf-8"))
    uri = "orpheus://" + encoded.decode("ascii")
    try:
        os.startfile(uri)
    except OSError:
        return {"status": "client_unavailable", "message": "Windows 无法打开网易云播放协议，请检查客户端安装"}
    return {"status": "submitted", "type": kind, "id": media_id}


def _name_key(value: str) -> str:
    return " ".join(normalize("NFKC", value).split()).casefold()


def _search_songs(title: str, artist: str, album: str) -> list[dict[str, Any]]:
    keywords = " ".join(part for part in (title, artist) if part)
    query = urlencode({"s": keywords, "type": 1, "limit": 25})
    request = Request(f"{_SONG_SEARCH_URL}?{query}", headers={
        "Accept": "application/json",
        "Referer": "https://music.163.com/",
    })
    with urlopen(request, timeout=6) as response:
        payload = json.loads(response.read(1024 * 1024))
    if not isinstance(payload, dict) or payload.get("code") != 200:
        raise ValueError("NetEase search did not return results")
    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("Unexpected NetEase search response")
    songs = result.get("songs", [])
    if not isinstance(songs, list):
        raise ValueError("Unexpected NetEase search response")

    title_key, artist_key, album_key = map(_name_key, (title, artist, album))
    matches = {}
    for song in songs:
        if not isinstance(song, dict):
            continue
        song_title = song.get("name")
        media_id = str(song.get("id", ""))
        if not isinstance(song_title, str) or _name_key(song_title) != title_key or not _MEDIA_ID.fullmatch(media_id):
            continue
        credits = song.get("artists")
        if not isinstance(credits, list):
            continue
        names = [credit["name"] for credit in credits
                 if isinstance(credit, dict) and isinstance(credit.get("name"), str)]
        if artist_key and not any(_name_key(name) == artist_key for name in names):
            continue
        release = song.get("album")
        album_name = release.get("name") if isinstance(release, dict) else None
        if album_key and (not isinstance(album_name, str) or _name_key(album_name) != album_key):
            continue
        matches[media_id] = {"id": media_id, "title": song_title, "artists": names,
                             "album": album_name if isinstance(album_name, str) else None}
    return list(matches.values())


async def _find_songs(title: str | None, artist: str | None, album: str | None) -> dict[str, Any]:
    if title is None or not title.strip():
        return {"status": "invalid_request", "message": "请提供歌名、完整分享链接或数字 ID"}

    try:
        matches = await asyncio.to_thread(_search_songs, title.strip(), (artist or "").strip(), (album or "").strip())
    except (OSError, HTTPException, ValueError):
        return {"status": "search_unavailable", "message": "当前无法搜索网易云曲库，请稍后重试"}
    if not matches:
        return {"status": "song_not_found", "message": "未找到匹配的歌曲，请核对歌名、歌手或专辑"}
    return {"status": "found", "candidates": matches}


async def _play_song(reference: str | None, title: str | None, artist: str | None, album: str | None) -> dict[str, Any]:
    if reference is not None:
        if any(value is not None for value in (title, artist, album)):
            return {"status": "invalid_request", "message": "请只传分享链接或 ID，或按歌名和歌手查找"}
        return _submit_playback("song", reference)
    found = await _find_songs(title, artist, album)
    if found["status"] != "found":
        return found
    matches = found["candidates"]
    if len(matches) > 1:
        return {"status": "ambiguous", "message": "找到多个版本，请用歌手或专辑区分，再用候选 ID 播放",
                "candidates": matches}

    match = matches[0]
    result = _submit_playback("song", match["id"])
    if result["status"] == "submitted":
        result.update(match)
    return result


def _build_server(player: NetEaseMusic, store: SqliteStore | None = None):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    from pydantic import Field

    server_name = "carbin-netease-music"
    server = FastMCP(server_name, instructions="控制当前 Windows 会话中的网易云音乐客户端。", log_level="WARNING")
    record_call = record_calls(store, server_name)
    lock = asyncio.Lock()
    MediaReference = Annotated[str, Field(strict=True, min_length=1, max_length=2048)]
    SongText = Annotated[str, Field(strict=True, min_length=1, max_length=128)]
    VolumePercent = Annotated[int, Field(strict=True, ge=0, le=100)]
    play_annotations = ToolAnnotations(destructiveHint=False, idempotentHint=False, openWorldHint=True)
    control_annotations = ToolAnnotations(destructiveHint=False, idempotentHint=True, openWorldHint=False)

    async def run(action: Callable[..., Awaitable[dict]], *arguments: int | bool) -> dict[str, Any]:
        async with lock:
            try:
                return await action(*arguments)
            except PlayerError as error:
                return {"status": error.status, "message": str(error)}
            except Exception:
                _LOG.exception("NetEase client interaction failed")
                return {"status": "client_error", "message": "无法操作当前网易云窗口，请核对客户端窗口和登录状态"}

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
    @record_call
    async def media_get_state() -> dict[str, Any]:
        """读取网易云播放栏的歌名、歌手和播放状态。"""
        return await run(player.state)

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True))
    @record_call
    async def media_search_song(title: SongText, artist: SongText | None = None, album: SongText | None = None) -> dict:
        """查询匹配的歌曲和版本，返回供审核的候选曲目。"""
        return await _find_songs(title, artist, album)

    @server.tool(annotations=play_annotations)
    @record_call
    async def media_play_song(
        reference: MediaReference | None = None,
        title: SongText | None = None,
        artist: SongText | None = None,
        album: SongText | None = None,
    ) -> dict[str, Any]:
        """按歌名及可选的歌手、专辑在网易云查歌后提交播放，也可直接传分享链接或数字 ID。

        多个版本时向用户确认，再用选中候选的 ID 播放。用 media_get_state 查询实际状态。
        """
        async with lock:
            return await _play_song(reference, title, artist, album)

    @server.tool(annotations=play_annotations)
    @record_call
    async def media_play_playlist(reference: MediaReference) -> dict[str, Any]:
        """按网易云歌单分享链接或数字 ID 提交播放，用 media_get_state 查询实际状态。"""
        async with lock:
            return _submit_playback("playlist", reference)

    @server.tool(annotations=control_annotations)
    @record_call
    async def media_pause() -> dict[str, Any]:
        """将网易云播放状态设为暂停，并读回实际状态。已暂停时直接返回。"""
        return await run(player.set_playing, False)

    @server.tool(annotations=control_annotations)
    @record_call
    async def media_resume() -> dict[str, Any]:
        """继续播放网易云中的当前歌曲，并读回实际状态。正在播放时直接返回。"""
        return await run(player.set_playing, True)

    @server.tool(annotations=control_annotations)
    @record_call
    async def media_set_volume(percent: VolumePercent) -> dict[str, Any]:
        """将网易云客户端音量设为 0–100 的整数百分比，返回实际读到的音量。"""
        return await run(player.set_volume, percent)

    return server


def main() -> int:
    parser = argparse.ArgumentParser(description="运行本机网易云音乐 MCP 服务（stdio）")
    parser.add_argument("--exe", type=Path, help="限定状态查询与播放栏控制连接的 cloudmusic.exe 路径")
    parser.add_argument("--db", type=Path, help="座舱运行轨迹使用的 SQLite 数据库路径")
    parser.add_argument("--memory", action="store_true", help="将运行轨迹写入记忆模式的座舱数据库")
    args = parser.parse_args()
    if sys.platform != "win32":
        parser.exit(1, "网易云音乐 MCP 需要 Windows。\n")
    if find_spec("mcp") is None:
        parser.exit(1, '请先安装 MCP SDK：python -m pip install "mcp>=1.27,<2"\n')
    if args.exe is not None and not args.exe.is_file():
        parser.error("--exe 需要指向本机的 cloudmusic.exe")
    try:
        with ExitStack() as resources:
            store = None
            try:
                database = args.db or (Path(".carbin.memory.sqlite3") if args.memory else load_local_config().db)
                store = resources.enter_context(closing(SqliteStore(database, memory_mode=args.memory)))
            except (OSError, ValueError, sqlite3.Error):
                _LOG.warning("无法打开座舱数据库，音乐调用记录暂不可用")
            _build_server(NetEaseMusic(args.exe), store).run(transport="stdio")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
