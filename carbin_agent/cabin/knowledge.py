"""Evidence and interfaces for read-only encyclopedia questions."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class KnowledgeSource:
    title: str
    url: str
    excerpt: str


@dataclass(frozen=True)
class KnowledgeAnswer:
    text: str | None
    citations: tuple[int, ...] = ()


class KnowledgeSearchError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class KnowledgeSearch(Protocol):
    timeout: float

    async def search(self, query: str) -> tuple[KnowledgeSource, ...]: ...
