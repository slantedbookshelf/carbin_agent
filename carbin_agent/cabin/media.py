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
    from .conversation import ConversationTurn
    from .tool_workflow import ToolExecution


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
    return " ".join(value.split()).casefold() if isinstance(value, str) else ""


class MediaCommands:
    def __init__(
        self, connect: MediaConnection, store: "SqliteStore | None" = None, *,
        catalog: str | None = None, simulated: bool = False,
    ) -> None:
        self._connect = connect
        self._store = store
        self._catalog = catalog
        self._simulated = simulated
        self._pending: dict[str, tuple[SongRequest, list[SongVersion]]] = {}

    def _choice(self, token: str) -> tuple[SongRequest, list[SongVersion]] | None:
        if self._store is None:
            return self._pending.get(token)
        saved = self._store.get_media_choice(token)
        # Song IDs from a saved candidate list belong to its original catalog.
        if saved is None or saved.get("catalog") != self._catalog:
            return None
        return SongRequest(**saved["song"]), [
            SongVersion(item["reference"], item["album"], tuple(item["artists"])) for item in saved["versions"]
        ]

    def choice_facts(self, token: str | None) -> dict:
        if token is None or (pending := self._choice(token)) is None:
            return {}
        song, choices = pending
        return {
            "status": "waiting_user", "song": song.title[:128], "artist": (song.artist or "")[:128],
            "versions": [{"number": index, "label": choice.album[:80]} for index, choice in enumerate(choices, 1)],
        }

    async def select(
        self, token: str, text: str, *, execution: "ToolExecution", turn: "ConversationTurn | None" = None,
    ) -> MediaReply | None:
        value = text.strip().rstrip("。！! ")
        ordinal = _ORDINAL.fullmatch(value)
        album_name = re.sub(r"^(?:选|播放|就播)\s*|\s*(?:那一?版|这个版本)$", "", value).strip(" 《》")
        pending = self._choice(token)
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
        selected_song = replace(song, album=selected.album if selected.album != "专辑未标注" else None)
        return replace(
            await self._play(selected_song, {"reference": selected.reference}, execution, turn),
            selected_album=selected.album,
        )

    async def play(
        self, song: SongRequest, previous_choice: str | None = None, *,
        execution: "ToolExecution", turn: "ConversationTurn | None" = None,
    ) -> MediaReply:
        self.discard(previous_choice)
        arguments = {key: value for key, value in asdict(song).items() if value}
        if not song.title or any(len(value) > 128 for value in arguments.values()):
            return MediaReply("请提供简短的歌名，可附上歌手或专辑。")
        return await self._play(song, arguments, execution, turn)

    def discard(self, token: str | None) -> bool:
        if token is None:
            return False
        if self._store is not None:
            return self._store.remove_media_choice(token)
        return self._pending.pop(token, None) is not None

    async def _play(
        self, song: SongRequest, arguments: dict, execution: "ToolExecution", turn: "ConversationTurn | None",
    ) -> MediaReply:
        label = f"{song.artist or ''}的《{song.title}》" if song.artist else f"《{song.title}》"
        attempted = False
        source = "local" if self._simulated else "mcp"
        service = "网易云音乐" if source == "mcp" else "模拟音乐"
        try:
            async with self._connect() as call:
                reference = arguments.get("reference")
                if reference is None:
                    async def search(payload: dict) -> dict:
                        return await call("media_search_song", payload)

                    found = await execution.invoke(
                        "media_search_song", arguments, search, turn=turn, label="查询歌曲版本",
                        source=source, service=service, timeout=10,
                        check=lambda result: result.get("status") in {"found", "song_not_found", "search_unavailable", "invalid_request"},
                    )
                    if found["status"] == "song_not_found":
                        return MediaReply(f"网易云曲库里没找到匹配的{label}。你可以补充专辑名，或试试另一首歌。")
                    if found["status"] != "found":
                        return MediaReply(str(found.get("message") or "网易云暂时无法搜索这首歌。"))
                    candidates = found.get("candidates")
                    if not execution.review("审核歌曲候选", lambda: self._matches(song, candidates), turn):
                        return MediaReply("搜索结果与点歌要求不符，请补充歌手或专辑。")
                    if len(candidates) > 1:
                        return self._offer_versions(song, label, candidates)
                    candidate, = candidates
                    reference = candidate["id"]
                    song = replace(song, album=candidate.get("album") or song.album)

                async def play(payload: dict) -> dict:
                    nonlocal attempted
                    attempted = True
                    return await call("media_play_song", payload)

                result = await execution.invoke(
                    "media_play_song", {"reference": reference}, play, writes=True, turn=turn,
                    label="提交歌曲播放", source=source, service=service, timeout=10,
                    check=lambda payload: payload == {"reference": reference}
                    and isinstance(reference, str) and reference.isascii() and reference.isdecimal(),
                )
                status = result.get("status")
                if status != "submitted":
                    return MediaReply(str(result.get("message") or "网易云暂时无法播放这首歌。"))

                async def get_state(payload: dict) -> dict:
                    return await call("media_get_state", payload)

                for attempt in range(2):
                    if attempt:
                        await asyncio.sleep(0.35)
                    state = await execution.invoke(
                        "media_get_state", {}, get_state, turn=turn, label="读取播放状态",
                        source=source, service=service,
                    )
                    def matches_playback() -> bool:
                        return (
                            state.get("status") == "playing" and _key(state.get("title")) == _key(song.title)
                            and (song.artist is None or _key(state.get("artist")) == _key(song.artist))
                            and (song.album is None or state.get("album") is None
                                 or _key(state.get("album")) == _key(song.album))
                        )
                    if execution.review("核对播放回执", matches_playback, turn):
                        album = state.get("album")
                        verified = SongRequest(song.title, state.get("artist") or song.artist,
                                               album if isinstance(album, str) else None)
                        return MediaReply(f"网易云正在播放{label}。", outcome="playing", played_song=verified)
        except (ConnectionError, TimeoutError):
            if not attempted:
                return MediaReply("座舱暂时无法连接网易云音乐 MCP。")
        except (PermissionError, ValueError):
            if not attempted:
                return MediaReply("歌曲没有通过播放授权或候选校验。")
        return MediaReply(f"已向网易云提交{label}的播放请求，播放状态待确认。", outcome="submitted")

    @staticmethod
    def _matches(song: SongRequest, candidates: object) -> bool:
        return isinstance(candidates, list) and bool(candidates) and all(
            isinstance(item, dict) and isinstance(item.get("id"), str) and item["id"].isascii()
            and item["id"].isdecimal() and _key(item.get("title")) == _key(song.title)
            and isinstance(item.get("artists"), list) and all(isinstance(name, str) for name in item["artists"])
            and (song.artist is None or _key(song.artist) in {_key(name) for name in item["artists"]})
            and (song.album is None or _key(song.album) == _key(item.get("album")))
            for item in candidates
        )

    def _offer_versions(self, song: SongRequest, label: str, candidates: list[dict]) -> MediaReply:
        choices = [SongVersion(item["id"], item.get("album") or "专辑未标注", tuple(item["artists"]))
                   for item in candidates[:4]]
        token = uuid4().hex
        if self._store is not None:
            self._store.save_media_choice(token, {
                "catalog": self._catalog, "song": asdict(song), "versions": [asdict(choice) for choice in choices],
            })
        else:
            if len(self._pending) >= 32:
                del self._pending[next(iter(self._pending))]
            self._pending[token] = song, choices
        lines = [f"{label}有几个版本，你想听哪一个？"]
        for index, choice in enumerate(choices, start=1):
            artists = "、".join(choice.artists)
            lines.append(f"{index}. {choice.album}" + (f" · {artists}" if artists else ""))
        return MediaReply("\n".join(lines), token, "choice")
