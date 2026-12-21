"""What the memory layer reads and writes for a session (docs/02-architecture.md §4, D37, D42)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, Field, NonNegativeInt, model_validator

from kube_assistant.schemas.guard import GuardedAnswer, PendingAction
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.strict_model import StrictModel


class SessionState(StrictModel):
    """What a turn reads of its session at step 2. ``slot_version`` is what it writes against (D37)."""

    session_id: str
    user_id: str
    started_at: AwareDatetime
    updated_at: AwareDatetime
    summary: str | None
    slot: PendingAction | None
    slot_version: NonNegativeInt


class Commit(StrEnum):
    """What became of a turn's writes: all of them, or none (D42)."""

    COMMITTED = "committed"
    SLOT_CHANGED = "slot_changed"           # another request changed the slot since the turn read it
    SESSION_GONE = "session_gone"           # ended or purged since the turn read it


class TurnWrite(StrictModel):
    """One turn: the user's message, the answer, and the session's state after them.

    The message is a ``Preprocessed``, never a ``str``: only text that went through the redaction of
    step 1 can be stored (R4), and anything else is a type error, not a slip.
    """

    session_id: str
    read_version: NonNegativeInt            # the `slot_version` of the state the turn read
    user_message_id: str = Field(min_length=1)
    assistant_message_id: str = Field(min_length=1)
    message: Preprocessed
    answer: GuardedAnswer | None            # None: step 1 answered the message, with a fixed reply
    slot: PendingAction | None              # after the turn
    summary: str | None = None              # None: as it was
    now: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> TurnWrite:
        if self.user_message_id == self.assistant_message_id:
            raise ValueError("the two messages of a turn have two ids")
        skipped = self.message.reply is not None
        if skipped == (self.answer is not None):
            raise ValueError("there is an answer of the LLM exactly when step 1 lets the message through")
        before = self.message.confirmation.slot
        allowed = (before,) if skipped else (before, self.answer.pending_action)
        if self.slot not in allowed:
            raise ValueError("the slot after a turn is the one of step 1, or the action that step 8 held")
        return self

    @property
    def answer_text(self) -> str:
        return self.message.reply if self.answer is None else self.answer.answer
