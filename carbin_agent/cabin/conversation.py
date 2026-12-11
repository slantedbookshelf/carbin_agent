"""A recorded conversation turn and its Lead stages."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
import json
from time import monotonic, time
from uuid import uuid4

from ..adapters.sqlite_store import SqliteStore
from .intent import ContextTarget, IntentContext

# 管理 Agent 与用户之间的一轮完整对话，以及这一轮对话中各个执行步骤的状态和记录。
class ConversationTurn:
    def __init__(self, store: SqliteStore, conversation_id: str, text: str, *, stored_text: str | None = None) -> None:
        self.store = store
        self.conversation_id = conversation_id
        self.turn_id = uuid4().hex
        self.text = text
        self._stored_text = stored_text if stored_text is not None else text
        self.media_choice: str | None = None
        self.intent_targets: dict[str, dict] = {}
        self.intent_result: dict | None = None
        self._nodes: list[dict] = []

    def start(self) -> None:
        self.media_choice, clarification = self.store.begin_conversation_turn(
            self.conversation_id, self.turn_id, self._stored_text,
        )
        if clarification == "climate_temperature":
            self.remember_intent("pending_climate", "vehicle.climate.set_temperature")
        elif clarification and clarification.startswith("{"):
            try:
                decoded = json.loads(clarification)
            except json.JSONDecodeError:
                return
            self.intent_targets = {
                ref: item for ref, item in decoded.items()
                if isinstance(item, dict) and isinstance(item.get("expires_at"), (int, float))
                and item["expires_at"] > time()
            }

    def history(self) -> list[dict[str, str]]:
        return self.store.conversation_history(self.conversation_id)

    def finish(self, reply: str) -> None:
        saved = json.dumps(self.intent_targets, ensure_ascii=False) if self.intent_targets else None
        self.store.finish_conversation_turn(self.conversation_id, self.turn_id, reply, self.media_choice, saved)

    def remember_intent(self, ref: str, action: str, slots: dict | None = None, *, facts: dict | None = None) -> None:
        pending = ref.startswith("pending_")
        previous = self.intent_targets.get(ref, {}) if pending else {}
        self.intent_targets[ref] = {
            "action": action, "target_id": previous.get("target_id", self.turn_id), "slots": slots or {},
            "expires_at": time() + (600 if pending else 300),
            **({"facts": facts} if facts else {}),
        }

    def intent_context(self, *, task_facts: dict[str, dict] | None = None) -> IntentContext:
        return IntentContext(tuple(self.history()), {
            ref: ContextTarget(item["action"], item["target_id"], item["slots"],
                               status="waiting_user" if ref.startswith("pending_") else "confirmed",
                               facts=item.get("facts", {}))
            for ref, item in self.intent_targets.items()
        }, task_facts or {})

    @contextmanager
    def step(self, label: str, *, role: str = "Lead") -> Iterator[dict]:
        started = monotonic()
        node = {
            "id": f"{self.turn_id}:{len(self._nodes)}", "turn_id": self.turn_id,
            "label": label, "role": role, "at": time(), "status": "running",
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
            node["status"] = "failed"
            node.setdefault("error", reason)
            raise
        else:
            if node["status"] == "running":
                node["status"] = "completed"
        finally:
            node["duration_ms"] = round((monotonic() - started) * 1000)
            self.store.save_conversation_nodes(self.turn_id, self._nodes)
