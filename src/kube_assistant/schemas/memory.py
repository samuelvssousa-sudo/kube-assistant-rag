"""What the memory layer reads and writes for a session (docs/02-architecture.md §4, D37, D42, D48, D52)."""

from __future__ import annotations

from enum import StrEnum

from pydantic import AwareDatetime, Field, NonNegativeInt, model_validator

from kube_assistant.schemas.guard import GuardedAnswer, NoticeKind, Pending, PendingIncident
from kube_assistant.schemas.incident import IncidentDraft
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.profile import Accepted
from kube_assistant.strict_model import StrictModel


class SessionState(StrictModel):
    """What a turn reads of its session at step 2. ``slot_version`` is what it writes against (D37)."""

    session_id: str
    user_id: str
    started_at: AwareDatetime
    updated_at: AwareDatetime
    summary: str | None
    slot: Pending | None
    slot_version: NonNegativeInt
    deferred: IncidentDraft | None          # an incident that waits for an empty slot (§3.3)


class Commit(StrEnum):
    """What became of a turn's writes: all of them, or none (D42)."""

    COMMITTED = "committed"
    SLOT_CHANGED = "slot_changed"           # another request changed the slot since the turn read it
    SESSION_GONE = "session_gone"           # ended or purged since the turn read it


class TurnWrite(StrictModel):
    """One turn: the user's message, the answer, the session's state after them, and the profile facts
    the turn accepted. All of it is written in one transaction, or none of it (D42).

    The message is a ``Preprocessed``, never a ``str``: only text that went through the redaction of
    step 1 can be stored (R4), and anything else is a type error, not a slip.
    """

    session_id: str
    read_version: NonNegativeInt            # the `slot_version` of the state the turn read
    user_message_id: str = Field(min_length=1)
    assistant_message_id: str = Field(min_length=1)
    message: Preprocessed
    answer: GuardedAnswer | None            # None: step 1 answered the message, with a fixed reply
    slot: Pending | None                    # after the turn
    # After the turn. No default: a turn that forgot it would delete the incident that waits. A release and
    # a cancel leave it as it is.
    deferred: IncidentDraft | None
    summary: str | None = None              # None: as it was
    profile: tuple[Accepted, ...] = ()      # new values only: each announced by a notice of the answer
    now: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> TurnWrite:
        if self.user_message_id == self.assistant_message_id:
            raise ValueError("the two messages of a turn have two ids")
        skipped = self.message.reply is not None
        if skipped == (self.answer is not None):
            raise ValueError("there is an answer of the LLM exactly when step 1 lets the message through")
        self._check_slot()
        keys = [fact.key for fact in self.profile]
        if len(set(keys)) < len(keys):
            raise ValueError("a turn writes at most one value of each profile key")
        saved = 0 if skipped else sum(notice.kind is NoticeKind.PROFILE_SAVED for notice in self.answer.notices)
        if saved != len(self.profile):
            raise ValueError("every profile fact a turn writes is announced by its notice, and only those")
        return self

    def _check_slot(self) -> None:
        """§3.3: the commands step 8 held take the slot; an incident takes it only from nothing or from
        another incident, announced with its token; anything else leaves the slot of step 1."""
        before = self.message.confirmation.slot
        held = None if self.answer is None else self.answer.pending_action
        if held is not None and self.slot != held:
            raise ValueError("the slot after a turn is the action that step 8 held, when it held one")
        offered = isinstance(self.slot, PendingIncident) and self.slot != before
        if held is None and self.slot != before and not (offered and self.answer is not None):
            raise ValueError("the slot after a turn is the one of step 1, unless the turn held or offered something")
        if offered and before is not None and before.type == "l2_command":
            raise ValueError("an incident never takes the slot from L2 commands")
        if held is not None and isinstance(before, PendingIncident) and self.deferred is None:
            raise ValueError("an incident that loses the slot to L2 commands is deferred")
        notices = () if self.answer is None else self.answer.notices
        texts = [notice.text for notice in notices if notice.kind is NoticeKind.INCIDENT_CONFIRMATION]
        if len(texts) != offered or (offered and f"confirm {self.slot.token}" not in texts[0]):
            raise ValueError("an incident is offered with its notice, which has its token")

    @property
    def answer_text(self) -> str:
        """What the user read: the answer and its notices, the code's own texts included (§4)."""
        if self.answer is None:
            return self.message.reply
        return "\n\n".join([self.answer.answer, *(notice.text for notice in self.answer.notices)])
