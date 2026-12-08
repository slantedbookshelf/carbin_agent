"""Conversation state for song selection and playback confirmation."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import asdict, dataclass, replace
import re
from typing import TYPE_CHECKING
from uuid import uuid4

from .domain import SongRequest

if TYPE_CHECKING:
    from ..adapters.sqlite_store import SqliteStore


MediaCall = Callable[[str, dict], Awaitable[dict]]
MediaConnection = Callable[[], AbstractAsyncContextManager[MediaCall]]


@dataclass(frozen=True)
class MediaReply:
    message: str
    choice: str | None = None
    outcome: str = "failed"
    selected_album: str | None = None
    played_song: SongRequest | None = None


@dataclass(frozen=True)
class SongVersion:
    reference: str
    album: str
    artists: tuple[str, ...]


_ORDINAL = re.compile(r"(?:选|播放|就播)?\s*第\s*([1-9][0-9]*|[一二三四])\s*(?:个|首|版)")
_ORDINALS = {"一": 1, "二": 2, "三": 3, "四": 4}


def _key(value: str | None) -> str:
    return " ".join((value or "").split()).casefold()


class MediaCommands:
    def __init__(self, connect: MediaConnection, store: "SqliteStore | None" = None) -> None:
        self._connect = connect
        self._store = store
        self._pending: dict[str, tuple[SongRequest, list[SongVersion]]] = {}

    async def select(self, token: str, text: str) -> MediaReply | None:
        value = text.strip().rstrip("。！! ")
        ordinal = _ORDINAL.fullmatch(value)
        album_name = re.sub(r"^(?:选|播放|就播)\s*|\s*(?:那一?版|这个版本)$", "", value).strip(" 《》")
        if self._store is not None:
            saved = self._store.get_media_choice(token)
            pending = (SongRequest(**saved["song"]), [
                SongVersion(item["reference"], item["album"], tuple(item["artists"])) for item in saved["versions"]
            ]) if saved is not None else None
        else:
            pending = self._pending.get(token)
        if pending is None:
            if ordinal or value.endswith(("那版", "那一版")):
                return MediaReply("这组音乐候选已失效，请重新说一下歌名。")
            return None

        song, choices = pending
        if ordinal:
            number = _ORDINALS[ordinal[1]] if ordinal[1] in _ORDINALS else int(ordinal[1])
            matches = choices[number - 1:number]
        else:
            matches = [choice for choice in choices if _key(choice.album) == _key(album_name)]
            if not matches and not value.endswith(("那版", "那一版")):
                return None
        if len(matches) != 1:
            return MediaReply(f"请从上面的 {len(choices)} 个版本里选一个编号。", token, "choice")

        if not self.discard(token):
            return MediaReply("这组音乐候选已失效，请重新说一下歌名。")
        selected = matches[0]
        return replace(await self._play(song, {"reference": selected.reference}), selected_album=selected.album)

    async def play(self, song: SongRequest, previous_choice: str | None = None) -> MediaReply:
        self.discard(previous_choice)
        arguments = {key: value for key, value in asdict(song).items() if value}
        if not song.title or any(len(value) > 128 for value in arguments.values()):
            return MediaReply("请提供简短的歌名，可附上歌手或专辑。")
        return await self._play(song, arguments)

    def discard(self, token: str | None) -> bool:
        if token is None:
            return False
        if self._store is not None:
            return self._store.remove_media_choice(token)
        return self._pending.pop(token, None) is not None

    async def _play(self, song: SongRequest, arguments: dict) -> MediaReply:
        label = f"{song.artist or ''}的《{song.title}》" if song.artist else f"《{song.title}》"
        submitted = False
        try:
            async with self._connect() as call:
                result = await call("media_play_song", arguments)
                status = result.get("status")
                if status == "ambiguous":
                    return self._offer_versions(song, label, result["candidates"])
                if status == "song_not_found":
                    return MediaReply(f"网易云曲库里没找到匹配的{label}。你可以补充专辑名，或试试另一首歌。")
                if status != "submitted":
                    return MediaReply(str(result.get("message") or "网易云暂时无法播放这首歌。"))
                submitted = True
                for attempt in range(2):
                    if attempt:
                        await asyncio.sleep(0.35)
                    state = await call("media_get_state", {})
                    same_song = _key(state.get("title")) == _key(song.title) and (
                        song.artist is None or _key(state.get("artist")) == _key(song.artist)
                    )
                    if same_song and state.get("status") == "playing":
                        album = state.get("album")
                        verified = SongRequest(song.title, state.get("artist") or song.artist,
                                               album if isinstance(album, str) else None)
                        return MediaReply(f"网易云正在播放{label}。", outcome="playing", played_song=verified)
        except (ConnectionError, TimeoutError):
            if not submitted:
                return MediaReply("座舱暂时无法连接网易云音乐 MCP。")
        return MediaReply(f"已向网易云提交{label}的播放请求，播放状态待确认。", outcome="submitted")

    def _offer_versions(self, song: SongRequest, label: str, candidates: list[dict]) -> MediaReply:
        choices = [SongVersion(item["id"], item.get("album") or "专辑未标注", tuple(item["artists"]))
                   for item in candidates[:4]]
        token = uuid4().hex
        if self._store is not None:
            self._store.save_media_choice(token, {"song": asdict(song), "versions": [asdict(choice) for choice in choices]})
        else:
            if len(self._pending) >= 32:
                del self._pending[next(iter(self._pending))]
            self._pending[token] = song, choices
        lines = [f"{label}有几个版本，你想听哪一个？"]
        for index, choice in enumerate(choices, start=1):
            artists = "、".join(choice.artists)
            lines.append(f"{index}. {choice.album}" + (f" · {artists}" if artists else ""))
        return MediaReply("\n".join(lines), token, "choice")
