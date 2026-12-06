"""Facts given to Lead for closing a task, and the resulting user-facing summary."""

from dataclasses import dataclass
from typing import Literal


TaskOutcome = Literal["success", "partial", "pending", "failed", "superseded", "cancelled"]


@dataclass(frozen=True)
class TaskOutcomeView:
    outcome: TaskOutcome
    subject: str
    completed: tuple[str, ...] = ()
    pending: tuple[str, ...] = ()
    reason: str | None = None
    reason_code: str | None = None


@dataclass(frozen=True)
class TaskSummary:
    outcome: TaskOutcome
    message: str
    completed: tuple[str, ...]
    pending: tuple[str, ...]
    reason: str | None
    reason_code: str | None

    def to_dict(self) -> dict:
        return {
            "outcome": self.outcome,
            "message": self.message,
            "completed": list(self.completed),
            "pending": list(self.pending),
            "reason": self.reason,
            "reason_code": self.reason_code,
        }
