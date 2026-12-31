"""What a turn answers (docs/02-architecture.md §3 step 10, D84, D89): the parts, for any interface to draw. No HTML, and
nothing of a terminal."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.schemas.guard import NoticeKind, PendingType, ShownCommand
from kube_assistant.schemas.llm_output import AnswerCoverage
from kube_assistant.strict_model import StrictModel

ASKS = frozenset({NoticeKind.CONFIRMATION, NoticeKind.INCIDENT_CONFIRMATION})


class DegradedKind(StrEnum):
    """What the answer lacks, because the memory failed (§3.7)."""

    MEMORY_NOT_USED = "memory_not_used"
    NOT_SAVED = "not_saved"
    CONFIRMATION_NOT_STORED = "confirmation_not_stored"


class ReplyNotice(StrictModel):
    kind: NoticeKind | DegradedKind
    text: str


class Source(StrictModel):
    """A link to a page of the documentation."""

    marker: int | None = Field(ge=1)        # `[n]` in the text. None: the model read it, and cited nothing (D89)
    url: str
    title: str                              # of the page and its section: `Debug Pods › Events`


class ConfirmationRequest(StrictModel):
    """What this turn began to wait for: `confirm TOKEN`, or `cancel`. What a held command is, is not here (§3.3)."""

    type: PendingType
    token: str = Field(pattern=r"^[0-9a-f]{4}$")


class Reply(StrictModel):
    kind: Literal["answer", "fixed"]        # `fixed`: the code wrote all of it
    text: str                               # Markdown
    sources: tuple[Source, ...] = ()
    commands: tuple[ShownCommand, ...] = ()     # L0 and L1, each with its level
    notices: tuple[ReplyNotice, ...] = ()
    confirmation: ConfirmationRequest | None = None
    coverage: AnswerCoverage | None = None

    @model_validator(mode="after")
    def _consistent(self) -> Reply:
        extras = self.sources or self.commands or self.notices or self.confirmation or self.coverage
        if self.kind == "fixed" and (extras or not self.text):
            raise ValueError("a fixed reply is its text, and nothing else")
        if self.kind == "answer" and self.coverage is None:
            raise ValueError("an answer has its coverage")
        if self.coverage in ("full", "partial") and not self.sources:
            raise ValueError("an answer that used the documentation links to it (docs/03-evaluation.md §5)")
        if any(notice.kind in ASKS for notice in self.notices) != (self.confirmation is not None):
            raise ValueError("a confirmation is asked for with its notice")
        return self
