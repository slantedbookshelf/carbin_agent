"""Driver-scoped, offline long-term memory backed by the cabin database."""

from contextlib import AbstractContextManager
from datetime import datetime, timezone
from hashlib import sha256
import json
import re
import sqlite3
from typing import Callable
import unicodedata
from uuid import uuid4

from ..cabin.domain import SongRequest


_RETENTION_SECONDS = 90 * 86400
_OBSERVATION_COUNT = 3
_OBSERVATION_DAYS = 2
_PLACE_HINTS = {
    "超市": ("超市", "商超", "超级市场", "大卖场", "生鲜卖场"),
    "商场": ("商场", "购物中心", "购物广场", "商业广场"),
    "充电站": ("充电站", "充电桩", "补能站"),
}
_PRIVATE_PLACE = re.compile(r"\d.*(?:号|栋|楼|室)|\d+(?:\.\d+)\s*[,，]\s*-?\d+(?:\.\d+)")


def _key(text: str) -> str:
    return "".join(character for character in _normalized_text(text) if character.isalnum())


def _normalized_text(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _dump(value) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _fingerprint(value: str) -> str:
    return sha256(value.encode()).hexdigest()


def place_label(label: str) -> str:
    """Hide street numbers and coordinates in ordinary memory views."""
    return "已保存地点（地址已隐藏）" if _PRIVATE_PLACE.search(label) else label


def _search_score(query: str, text: str) -> int:
    """Match exact keywords, local concepts, then character pairs for nearby wording."""
    query, text = _key(query), _key(text)
    if not query:
        return 0
    if query in text:
        return 100
    if any(any(term in query for term in aliases) and any(term in text for term in aliases)
           for aliases in _PLACE_HINTS.values()):
        return 70
    pairs = {query[index:index + 2] for index in range(len(query) - 1)}
    if len(pairs) > 1:
        overlap = sum(pair in text for pair in pairs)
        if overlap * 2 >= len(pairs):
            return 40 * overlap // len(pairs)
    return 0


class PersonalMemory:
    def __init__(self, connection: sqlite3.Connection, write: Callable[[], AbstractContextManager], clock,
                 journal: Callable[[list[tuple[str, str, str]]], None]) -> None:
        self._db = connection
        self._write = write
        self._clock = clock
        self._journal = journal
        self._db.executescript("""
            BEGIN IMMEDIATE;
            CREATE TABLE IF NOT EXISTS personal_entities (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL, entity_key TEXT NOT NULL,
                label TEXT NOT NULL, attributes TEXT NOT NULL, source TEXT NOT NULL,
                UNIQUE(scope, kind, entity_key)
            );
            CREATE TABLE IF NOT EXISTS personal_aliases (
                entity_id TEXT NOT NULL REFERENCES personal_entities(id) ON DELETE CASCADE,
                alias TEXT NOT NULL, alias_key TEXT NOT NULL, PRIMARY KEY(entity_id, alias_key)
            );
            CREATE TABLE IF NOT EXISTS personal_relations (
                source_id TEXT NOT NULL REFERENCES personal_entities(id) ON DELETE CASCADE,
                relation TEXT NOT NULL, target_id TEXT NOT NULL REFERENCES personal_entities(id) ON DELETE CASCADE,
                PRIMARY KEY(source_id, relation, target_id)
            );
            CREATE TABLE IF NOT EXISTS personal_entity_roles (
                scope TEXT NOT NULL, role TEXT NOT NULL,
                entity_id TEXT NOT NULL REFERENCES personal_entities(id) ON DELETE CASCADE,
                updated_at REAL NOT NULL, PRIMARY KEY(scope, role)
            );
            CREATE TABLE IF NOT EXISTS personal_episodes (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, kind TEXT NOT NULL, source_key TEXT NOT NULL,
                entity_id TEXT REFERENCES personal_entities(id) ON DELETE CASCADE,
                summary TEXT NOT NULL, occurred_at REAL NOT NULL, expires_at REAL NOT NULL,
                UNIQUE(scope, kind, source_key)
            );
            CREATE INDEX IF NOT EXISTS personal_episodes_recent ON personal_episodes(scope, kind, occurred_at DESC);
            CREATE INDEX IF NOT EXISTS personal_episodes_expiry ON personal_episodes(expires_at);
            CREATE TABLE IF NOT EXISTS personal_preferences (
                id TEXT PRIMARY KEY, scope TEXT NOT NULL, topic TEXT NOT NULL, slot TEXT NOT NULL,
                entity_id TEXT REFERENCES personal_entities(id) ON DELETE CASCADE,
                value TEXT NOT NULL, updated_at REAL NOT NULL, UNIQUE(scope, topic, slot)
            );
            CREATE TABLE IF NOT EXISTS personal_evidence (
                scope TEXT NOT NULL, topic TEXT NOT NULL, source_key TEXT NOT NULL, value TEXT NOT NULL,
                entity_id TEXT REFERENCES personal_entities(id) ON DELETE CASCADE,
                observed_at REAL NOT NULL, day TEXT NOT NULL, PRIMARY KEY(scope, topic, source_key)
            );
            CREATE INDEX IF NOT EXISTS personal_evidence_recent ON personal_evidence(scope, topic, observed_at);
            CREATE INDEX IF NOT EXISTS personal_evidence_expiry ON personal_evidence(observed_at);
            CREATE TABLE IF NOT EXISTS personal_tombstones (
                scope TEXT NOT NULL, kind TEXT NOT NULL, digest TEXT NOT NULL, PRIMARY KEY(scope, kind, digest)
            );
            COMMIT;
        """)

    def _active_driver(self, session) -> str | None:
        scope = session.scope
        if scope.startswith("driver:") and self._db.execute(
            "SELECT 1 FROM memory_sessions WHERE session_id=? AND scope=? AND expires_at>?",
            (session.session_id, scope, self._clock()),
        ).fetchone():
            return scope
        return None

    def _driver(self, session) -> str:
        scope = self._active_driver(session)
        if scope is None:
            raise PermissionError("请先登录司机档案再使用个人记忆。")
        return scope

    def _entity(self, scope: str, kind: str, identity: str, label: str, attributes: dict, source: str) -> str:
        normalized = _key(label)
        if not normalized or len(label) > 160:
            raise ValueError("记忆名称需要包含文字或数字，且不超过 160 个字符")
        entity_key = _fingerprint(identity)
        self._db.execute(
            "INSERT INTO personal_entities VALUES (?,?,?,?,?,?,?) ON CONFLICT(scope,kind,entity_key) DO NOTHING",
            (uuid4().hex, scope, kind, entity_key, label, _dump(attributes), source),
        )
        entity_id = self._db.execute(
            "SELECT id FROM personal_entities WHERE scope=? AND kind=? AND entity_key=?", (scope, kind, entity_key),
        ).fetchone()["id"]
        self._db.execute("INSERT OR IGNORE INTO personal_aliases VALUES (?,?,?)", (entity_id, label, normalized))
        return entity_id

    def _song(self, scope: str, song: SongRequest, source: str) -> str:
        values = {"title": song.title, "artist": song.artist, "album": song.album}
        identity = _dump([_key(value or "") for value in values.values()])
        song_id = self._entity(scope, "song", identity, song.title, values, source)
        if song.artist:
            artist_id = self._entity(scope, "artist", _key(song.artist), song.artist, {}, source)
            self._db.execute("INSERT OR IGNORE INTO personal_relations VALUES (?,'performed_by',?)", (song_id, artist_id))
        return song_id

    def _episode(self, scope: str, kind: str, source: str, summary: str, entity_id: str | None = None) -> str | None:
        digest, now = _fingerprint(source), self._clock()
        if self._removed(scope, kind, digest):
            return None
        record_id = uuid4().hex
        result = self._db.execute("INSERT OR IGNORE INTO personal_episodes VALUES (?,?,?,?,?,?,?,?)",
                                  (record_id, scope, kind, digest, entity_id, summary, now, now + _RETENTION_SECONDS))
        return record_id if result.rowcount else None

    def _removed(self, scope: str, kind: str, digest: str) -> bool:
        return self._db.execute("SELECT 1 FROM personal_tombstones WHERE scope=? AND kind=? AND digest=?",
                                (scope, kind, digest)).fetchone() is not None

    def record_visit(self, session, stop: str, run_id: str, *, provider_id: str | None = None,
                     resolved_name: str | None = None) -> str | None:
        """Called inside the transaction that confirms arrival."""
        if not session.scope.startswith("driver:") or not _key(stop) or len(stop) > 160:
            return None
        scope = self._active_driver(session)
        if scope is None or self._removed(scope, "arrival", _fingerprint(run_id)):
            return None
        label = resolved_name if resolved_name and len(resolved_name) <= 160 and _key(resolved_name) else stop
        identity = provider_id or _dump([_normalized_text(label), _normalized_text(stop)])
        entity_id = self._entity(scope, "place", identity, label, {"destination": stop, "provider_id": provider_id}, "arrival")
        self._db.execute("INSERT OR IGNORE INTO personal_aliases VALUES (?,?,?)", (entity_id, stop, _key(stop)))
        return self._episode(scope, "arrival", run_id, f"到达{self.visible_place(session, label, stop)}", entity_id)

    def record_completion(self, session, task_id: str) -> None:
        if scope := self._active_driver(session):
            self._episode(scope, "trip_completed", task_id, "完成分段导航")

    def _observe(self, scope: str, topic: str, source: str, value, entity_id: str | None = None) -> None:
        digest, now = _fingerprint(source), self._clock()
        if self._removed(scope, topic, digest):
            return
        day = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        self._db.execute("INSERT OR IGNORE INTO personal_evidence VALUES (?,?,?,?,?,?,?)",
                         (scope, topic, digest, _dump(value), entity_id, now, day))

    def record_playback(self, session, song: SongRequest, task_id: str) -> str | None:
        """Persist evidence only after the player confirmed the song."""
        if not session.scope.startswith("driver:") or not _key(song.title) or len(song.title) > 160:
            return None
        scope = self._active_driver(session)
        if scope is None or self._removed(scope, "playback", _fingerprint(task_id)) or self._removed(scope, "music", _fingerprint(task_id)):
            return None
        artist = song.artist if song.artist and _key(song.artist) and len(song.artist) <= 160 else None
        album = song.album if song.album and _key(song.album) and len(song.album) <= 160 else None
        entity_id = self._song(scope, SongRequest(song.title, artist, album), "playback")
        self._observe(scope, "music", task_id, {}, entity_id)
        return self._episode(scope, "playback", task_id, f"已确认播放《{song.title}》", entity_id)

    def record_temperature(self, session, temperature: int, operation_id: str) -> None:
        if scope := self._active_driver(session):
            self._observe(scope, "temperature", operation_id, temperature)

    def remember_home(self, session, destination: str) -> None:
        destination = destination.strip()
        if destination in {"家", "回家"}:
            raise ValueError("请输入家的地点名称或地址")
        with self._write():
            scope = self._driver(session)
            identity = _normalized_text(destination)
            entity_id = self._entity(scope, "place", _dump([identity, identity]),
                                     destination, {"destination": destination, "private": True}, "explicit")
            attributes = self._entity_record(scope, entity_id)["attributes"] | {"private": True}
            self._db.execute("UPDATE personal_entities SET attributes=? WHERE id=?", (_dump(attributes), entity_id))
            old = self._db.execute("SELECT entity_id FROM personal_entity_roles WHERE scope=? AND role='HOME'", (scope,)).fetchone()
            self._db.execute("INSERT INTO personal_entity_roles VALUES (?,'HOME',?,?) ON CONFLICT(scope,role) "
                             "DO UPDATE SET entity_id=excluded.entity_id,updated_at=excluded.updated_at",
                             (scope, entity_id, self._clock()))
            if old and old["entity_id"] != entity_id:
                self._episode(scope, "correction", uuid4().hex, "司机更正了家的地点")

    def home(self, session) -> str | None:
        row = self._db.execute("SELECT e.attributes FROM personal_entity_roles r JOIN personal_entities e ON e.id=r.entity_id "
                               "WHERE r.scope=? AND r.role='HOME'", (self._driver(session),)).fetchone()
        return json.loads(row["attributes"])["destination"] if row else None

    def visible_place(self, session, label: str, destination: str) -> str:
        home = self.home(session)
        return "家" if home and _normalized_text(home) == _normalized_text(destination) else place_label(label)

    def remember_alias(self, session, entity_id: str, alias: str) -> None:
        alias = alias.strip()
        if not _key(alias) or len(alias) > 80:
            raise ValueError("别名需要包含文字或数字，且不超过 80 个字符")
        with self._write():
            if self._entity_record(self._driver(session), entity_id) is None:
                raise ValueError("找不到这条实体记忆")
            self._db.execute("INSERT OR IGNORE INTO personal_aliases VALUES (?,?,?)", (entity_id, alias, _key(alias)))

    def remember_song(self, session, song: SongRequest, *, favorite: bool) -> None:
        with self._write():
            scope = self._driver(session)
            entity_id = self._song(scope, song, "explicit")
            self._remember_preference(scope, "music", "favorite" if favorite else entity_id, {}, entity_id)

    def remember_temperature(self, session, temperature: int, context: str = "default") -> None:
        with self._write():
            self._remember_preference(self._driver(session), "temperature", context, temperature)

    def _remember_preference(self, scope: str, topic: str, slot: str, value, entity_id: str | None = None) -> None:
        encoded = _dump(value)
        previous = self._db.execute("SELECT value,entity_id FROM personal_preferences WHERE scope=? AND topic=? AND slot=?",
                                    (scope, topic, slot)).fetchone()
        self._db.execute("INSERT INTO personal_preferences VALUES (?,?,?,?,?,?,?) ON CONFLICT(scope,topic,slot) "
                         "DO UPDATE SET entity_id=excluded.entity_id,value=excluded.value,updated_at=excluded.updated_at",
                         (uuid4().hex, scope, topic, slot, entity_id, encoded, self._clock()))
        if previous and (previous["value"], previous["entity_id"]) != (encoded, entity_id):
            self._episode(scope, "correction", uuid4().hex, "司机更正了个人偏好")

    def _inferred(self, scope: str, topic: str) -> list[sqlite3.Row]:
        return self._db.execute(
            "SELECT entity_id,value,COUNT(*) AS observations FROM personal_evidence WHERE scope=? AND topic=? "
            "AND observed_at>? GROUP BY entity_id,value HAVING COUNT(*)>=? AND COUNT(DISTINCT day)>=? "
            "ORDER BY observations DESC LIMIT 5",
            (scope, topic, self._clock() - _RETENTION_SECONDS, _OBSERVATION_COUNT, _OBSERVATION_DAYS),
        ).fetchall()

    def preferred_songs(self, session) -> tuple[str, list[dict]]:
        scope = self._driver(session)
        explicit = self._db.execute(
            "SELECT entity_id,slot FROM personal_preferences WHERE scope=? AND topic='music' "
            "ORDER BY (slot='favorite') DESC,updated_at DESC LIMIT 5", (scope,),
        ).fetchall()
        if explicit:
            chosen = explicit[:1] if explicit[0]["slot"] == "favorite" else explicit
            return "explicit", [self._entity_record(scope, row["entity_id"]) for row in chosen]
        inferred = self._inferred(scope, "music")
        return "inferred", [self._entity_record(scope, row["entity_id"]) for row in inferred]

    def preferred_temperature(self, session, context: str = "default") -> tuple[str, int] | None:
        scope = self._driver(session)
        row = self._db.execute("SELECT value FROM personal_preferences WHERE scope=? AND topic='temperature' "
                               "AND slot IN (?, 'default') ORDER BY (slot=?) DESC LIMIT 1",
                               (scope, context, context)).fetchone()
        if row:
            return "explicit", json.loads(row["value"])
        inferred = self._inferred(scope, "temperature")
        if inferred and (len(inferred) == 1 or inferred[0]["observations"] > inferred[1]["observations"]):
            return "inferred", json.loads(inferred[0]["value"])
        return None

    def _entity_record(self, scope: str, entity_id: str) -> dict | None:
        row = self._db.execute("SELECT id,kind,label,attributes,source FROM personal_entities WHERE scope=? AND id=?",
                               (scope, entity_id)).fetchone()
        return dict(row) | {"attributes": json.loads(row["attributes"])} if row else None

    def latest_places(self, session, query: str) -> list[dict]:
        key = _key(query)
        scope = self._driver(session)
        if not key:
            return []
        candidates = self._db.execute(
            "SELECT p.id,p.entity_id,p.occurred_at,e.label,e.attributes,"
            "(SELECT group_concat(alias_key) FROM personal_aliases a WHERE a.entity_id=e.id) AS aliases "
            "FROM personal_episodes p JOIN personal_entities e ON e.id=p.entity_id "
            "WHERE p.scope=? AND p.kind='arrival' AND p.expires_at>? "
            "ORDER BY p.occurred_at DESC,p.rowid DESC LIMIT 200", (scope, self._clock()),
        ).fetchall()
        hits = []
        similar = {}
        hints = next((aliases for aliases in _PLACE_HINTS.values() if key in aliases), ())
        for row in candidates:
            names = (row["aliases"] or "").split(",")
            item = {name: row[name] for name in ("id", "entity_id", "occurred_at", "label")}
            item["destination"] = json.loads(row["attributes"])["destination"]
            if key in {"地方", "地点"} or any(key in name or any(hint in name for hint in hints) for name in names):
                hits.append(item)
            elif score := max(_search_score(key, name) for name in names):
                similar.setdefault(item["entity_id"], (score, item | {"approximate": True}))
        if not hits:
            ranked = sorted(similar.values(), key=lambda pair: -pair[0])
            return [item for _, item in ranked[:4]]
        latest = hits[0]
        names = {latest["entity_id"]}
        choices = [latest]
        for row in hits[1:]:
            if _key(row["label"]) == _key(latest["label"]) and row["entity_id"] not in names:
                choices.append(row)
                names.add(row["entity_id"])
        return choices[:4]

    def visit(self, session, episode_id: str) -> dict | None:
        scope = self._driver(session)
        row = self._db.execute("SELECT id,entity_id,occurred_at FROM personal_episodes "
                               "WHERE scope=? AND kind='arrival' AND id=? AND expires_at>?",
                               (scope, episode_id, self._clock())).fetchone()
        if row is None:
            return None
        entity = self._entity_record(scope, row["entity_id"])
        return dict(row) | {"label": entity["label"], "destination": entity["attributes"]["destination"]}

    def entries(self, session, category: str = "all", *, raw: bool = False) -> list[dict]:
        scope = self._driver(session)
        items = []
        if category in {"all", "episode"}:
            items.extend(dict(row) | {"category": "episode"} for row in self._db.execute(
                "SELECT id,kind,summary,occurred_at,expires_at,entity_id FROM personal_episodes "
                "WHERE scope=? AND expires_at>? ORDER BY occurred_at DESC,rowid DESC", (scope, self._clock()),
            ))
        if category in {"all", "entity"}:
            for row in self._db.execute("SELECT id FROM personal_entities WHERE scope=? ORDER BY rowid DESC", (scope,)):
                entity = self._entity_record(scope, row["id"])
                aliases = [alias["alias"] for alias in self._db.execute("SELECT alias FROM personal_aliases WHERE entity_id=?",
                                                                        (entity["id"],))]
                if not raw and entity["kind"] == "place":
                    destination = entity["attributes"]["destination"]
                    entity["label"] = self.visible_place(session, entity["label"], destination)
                    aliases = [self.visible_place(session, alias, destination) for alias in aliases]
                    if entity["attributes"].get("private") and entity["label"] != "家":
                        entity["label"] = "已保存的私人地点"
                        aliases = []
                    entity.pop("attributes")
                items.append(entity | {"category": "entity", "aliases": list(dict.fromkeys(aliases))})
        if category in {"all", "preference"}:
            for row in self._db.execute("SELECT id,topic,slot,value,entity_id,updated_at FROM personal_preferences "
                                        "WHERE scope=? ORDER BY updated_at DESC", (scope,)):
                entity = self._entity_record(scope, row["entity_id"])
                value = dict(row) | {"category": "preference", "source": "explicit", "value": json.loads(row["value"])}
                if entity:
                    value["song"] = entity["attributes"]
                items.append(value)
            for topic in ("music", "temperature"):
                for row in self._inferred(scope, topic):
                    entity = self._entity_record(scope, row["entity_id"])
                    value = json.loads(row["value"])
                    inferred_id = f"inferred-song-{entity['id']}" if entity else f"inferred-temperature-{value}"
                    item = {"id": inferred_id, "category": "preference", "topic": topic, "slot": "default", "value": value,
                            "source": "inferred", "observations": row["observations"]}
                    if entity:
                        item["song"] = entity["attributes"]
                    items.append(item)
        return items

    def search(self, session, query: str, *, since: float | None = None, until: float | None = None) -> list[dict]:
        items = self.entries(session, "episode" if since is not None or until is not None else "all")
        matches = []
        for item in items:
            when = item.get("occurred_at")
            if (since is not None and when < since) or (until is not None and when >= until):
                continue
            text = " ".join(str(item[key]) for key in ("label", "aliases", "summary", "song", "value") if key in item)
            score = _search_score(query, text)
            if score or not query:
                matches.append((score, when or item.get("updated_at") or 0, item))
        matches.sort(key=lambda result: (-result[0], -result[1]))
        return [item for _, _, item in matches[:20]]

    def export(self, session) -> dict:
        scope = self._driver(session)
        roles = self._db.execute("SELECT role,entity_id,updated_at FROM personal_entity_roles WHERE scope=?", (scope,))
        aliases = self._db.execute("SELECT a.entity_id,a.alias FROM personal_aliases a JOIN personal_entities e ON e.id=a.entity_id "
                                  "WHERE e.scope=?", (scope,))
        relations = self._db.execute("SELECT r.source_id,r.relation,r.target_id FROM personal_relations r "
                                     "JOIN personal_entities e ON e.id=r.source_id WHERE e.scope=?", (scope,))
        evidence = self._db.execute("SELECT topic,value,entity_id,observed_at FROM personal_evidence WHERE scope=? "
                                    "AND observed_at>?", (scope, self._clock() - _RETENTION_SECONDS))
        return {"version": 1, "records": self.entries(session, raw=True), "roles": [dict(row) for row in roles],
                "aliases": [dict(row) for row in aliases], "relations": [dict(row) for row in relations],
                "evidence": [dict(row) | {"value": json.loads(row["value"])} for row in evidence]}

    def forget(self, session, record_id: str) -> str | None:
        with self._write():
            scope = self._driver(session)
            markers = []
            episode = self._db.execute("SELECT kind,source_key FROM personal_episodes WHERE scope=? AND id=?",
                                       (scope, record_id)).fetchone()
            entity = self._entity_record(scope, record_id)
            preference = self._db.execute("SELECT topic,entity_id,value FROM personal_preferences WHERE scope=? AND id=?",
                                          (scope, record_id)).fetchone()
            if episode:
                markers.append((scope, episode["kind"], episode["source_key"]))
                if episode["kind"] == "playback":
                    markers.append((scope, "music", episode["source_key"]))
                    self._db.execute("DELETE FROM personal_evidence WHERE scope=? AND topic='music' AND source_key=?",
                                     (scope, episode["source_key"]))
                self._db.execute("DELETE FROM personal_episodes WHERE id=?", (record_id,))
                category = "episode"
            elif entity:
                markers.extend((scope, row["kind"], row["source_key"]) for row in self._db.execute(
                    "SELECT kind,source_key FROM personal_episodes WHERE entity_id=?", (record_id,)))
                markers.extend((scope, "role", row["role"]) for row in self._db.execute(
                    "SELECT role FROM personal_entity_roles WHERE scope=? AND entity_id=?", (scope, record_id)))
                markers.extend(self._forget_evidence(scope, entity_id=record_id))
                self._db.execute("DELETE FROM personal_entities WHERE id=?", (record_id,))
                category = "entity"
            elif preference:
                markers.extend(self._forget_evidence(scope, entity_id=preference["entity_id"], topic=preference["topic"],
                                                     value=preference["value"]))
                self._db.execute("DELETE FROM personal_preferences WHERE id=?", (record_id,))
                category = "preference"
            else:
                inferred = next((item for item in self.entries(session, "preference")
                                 if item["id"] == record_id and item["source"] == "inferred"), None)
                if inferred is None:
                    return None
                markers.extend(self._forget_evidence(scope,
                    entity_id=record_id.removeprefix("inferred-song-") if "song" in inferred else None,
                    topic=inferred["topic"], value=_dump(inferred["value"])))
                category = "preference"
            if episode or entity or preference:
                markers.append((scope, f"record:{category}", record_id))
            self._journal(markers)
            self.apply_deletions(markers)
            self._prune_entities()
            return category

    def _forget_evidence(self, scope, *, entity_id=None, topic=None, value=None):
        if entity_id:
            where, parameters = "scope=? AND entity_id=?", (scope, entity_id)
        else:
            where, parameters = "scope=? AND topic=? AND value=?", (scope, topic, value)
        markers = [(scope, row["topic"], row["source_key"]) for row in self._db.execute(
            f"SELECT topic,source_key FROM personal_evidence WHERE {where}", parameters,
        )]
        self._db.execute(f"DELETE FROM personal_evidence WHERE {where}", parameters)
        return markers

    def _tombstone(self, scope: str, kind: str, digest: str) -> None:
        self._db.execute("INSERT OR IGNORE INTO personal_tombstones VALUES (?,?,?)", (scope, kind, digest))

    def apply_deletions(self, markers: list[tuple[str, str, str]]) -> None:
        tables = {"record:episode": "personal_episodes", "record:entity": "personal_entities",
                  "record:preference": "personal_preferences"}
        for scope, kind, value in markers:
            if kind in tables:
                self._db.execute(f"DELETE FROM {tables[kind]} WHERE scope=? AND id=?", (scope, value))
            elif kind == "role":
                self._db.execute("DELETE FROM personal_entity_roles WHERE scope=? AND role=?", (scope, value))
            else:
                self._tombstone(scope, kind, value)
                if kind in {"music", "temperature"}:
                    self._db.execute("DELETE FROM personal_evidence WHERE scope=? AND topic=? AND source_key=?", (scope, kind, value))
                else:
                    self._db.execute("DELETE FROM personal_episodes WHERE scope=? AND kind=? AND source_key=?", (scope, kind, value))

    def clean_recovered_entities(self) -> None:
        self._prune_entities()

    def prune(self, batch_size: int = 100) -> tuple[int, int]:
        now = self._clock()
        episodes = self._db.execute("DELETE FROM personal_episodes WHERE rowid IN "
                                    "(SELECT rowid FROM personal_episodes WHERE expires_at<=? ORDER BY expires_at LIMIT ?)", (now, batch_size))
        evidence = self._db.execute("DELETE FROM personal_evidence WHERE rowid IN "
                                    "(SELECT rowid FROM personal_evidence WHERE observed_at<=? ORDER BY observed_at LIMIT ?)",
                                    (now - _RETENTION_SECONDS, batch_size))
        if episodes.rowcount or evidence.rowcount:
            self._prune_entities()
        return episodes.rowcount, evidence.rowcount

    def _prune_entities(self) -> None:
        for kind in ("place", "song", "artist"):
            self._db.execute(
                "DELETE FROM personal_entities WHERE kind=? AND source IN ('arrival','playback') "
                "AND NOT EXISTS (SELECT 1 FROM personal_entity_roles WHERE entity_id=personal_entities.id) "
                "AND NOT EXISTS (SELECT 1 FROM personal_episodes WHERE entity_id=personal_entities.id) "
                "AND NOT EXISTS (SELECT 1 FROM personal_preferences WHERE entity_id=personal_entities.id) "
                "AND NOT EXISTS (SELECT 1 FROM personal_evidence WHERE entity_id=personal_entities.id) "
                "AND NOT EXISTS (SELECT 1 FROM personal_relations WHERE target_id=personal_entities.id)", (kind,),
            )
