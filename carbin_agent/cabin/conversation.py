"""A recorded conversation turn and its Lead stages."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from time import monotonic, time
from uuid import uuid4

from ..adapters.sqlite_store import SqliteStore


class ConversationTurn:
    def __init__(self, store: SqliteStore, conversation_id: str, text: str, *, stored_text: str | None = None) -> None:
        self.store = store
        self.conversation_id = conversation_id
        self.turn_id = uuid4().hex
        self.text = text
        self._stored_text = stored_text if stored_text is not None else text
        self.media_choice: str | None = None
        self.clarification: str | None = None
        self._nodes: list[dict] = []

    def start(self) -> None:
        self.media_choice, self.clarification = self.store.begin_conversation_turn(
            self.conversation_id, self.turn_id, self._stored_text,
        )

    def history(self) -> list[dict[str, str]]:
        return self.store.conversation_history(self.conversation_id)

    def finish(self, reply: str) -> None:
        self.store.finish_conversation_turn(self.conversation_id, self.turn_id, reply, self.media_choice, self.clarification)

    @contextmanager
    def step(self, label: str) -> Iterator[dict]:
        started = monotonic()
        node = {
            "id": f"{self.turn_id}:{len(self._nodes)}", "turn_id": self.turn_id,
            "label": label, "role": "Lead", "at": time(), "status": "running",
        }
        self._nodes.append(node)
        self.store.save_conversation_nodes(self.turn_id, self._nodes)
        try:
            yield node
        except asyncio.CancelledError:
            node.update(status="interrupted", message="话轮已中断")
            raise
        except Exception as error:
            reason = "模型请求超时" if isinstance(error, TimeoutError) else type(error).__name__
            node.update(status="failed", error=reason)
            raise
        else:
            node["status"] = "completed"
        finally:
            node["duration_ms"] = round((monotonic() - started) * 1000)
            self.store.save_conversation_nodes(self.turn_id, self._nodes)
