"""What the memory layer reads and writes for a session (docs/02-architecture.md §4, D37, D42, D48, D52, D58,
D60, D61, D63)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from kube_assistant.schemas.context import ALL_MARKS
from kube_assistant.schemas.guard import GuardedAnswer, NoticeKind, Pending, PendingIncident
from kube_assistant.schemas.incident import Incident, IncidentDraft
from kube_assistant.schemas.memory_trace import MemoryLoaded
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.profile import Accepted, ProfileFact
from kube_assistant.strict_model import StrictModel

SUMMARY_LENGTH = 1500                       # the most a stored summary has; config/memory.yaml may say less


class Turn(StrictModel):
    """One stored turn, word for word (redacted): what the user sent, and what they read."""

    number: PositiveInt
    user: str
    assistant: str


class Summary(StrictModel):
    """What the LLM wrote of the turns 1 to ``through_turn``. Derived: it may be wrong, it is no source of a
    fact and holds no instruction (§4). The type refuses the marks of a block, so it can't leave its own."""

    derived: Literal[True] = True
    text: str = Field(min_length=1, max_length=SUMMARY_LENGTH, pattern=rf"^[^{ALL_MARKS}]*$")
    through_turn: PositiveInt


class SessionState(StrictModel):
    """What a turn reads of its session at step 2. ``slot_version`` is what it writes against (D37)."""

    session_id: str
    user_id: str
    started_at: AwareDatetime
    updated_at: AwareDatetime
    summary: Summary | None
    slot: Pending | None
    slot_version: NonNegativeInt
    deferred: IncidentDraft | None          # an incident that waits for an empty slot (§3.3)


class TurnContext(StrictModel):
    """What a turn knows of the conversation and of the user, read at step 2."""

    session: SessionState                   # with the slot, the version to write against, and the summary
    profile: tuple[ProfileFact, ...]
    incidents: tuple[Incident, ...]         # the relevant ones (D54)
    window: tuple[Turn, ...]                # the last turns, oldest first
    # For the summary of step 9: the turns that this one, once written, leaves out of the window and that
    # no summary covers. After a failed summary, some of them are out of the window already.
    falling_out: tuple[Turn, ...]
    trace: MemoryLoaded

    @property
    def summary(self) -> Summary | None:
        return self.session.summary

    @property
    def cluster_version(self) -> str | None:
        return next((fact.value for fact in self.profile if fact.key == "cluster_version"), None)


class Commit(StrEnum):
    """What became of a turn's writes: all of them, or none (D42)."""

    COMMITTED = "committed"
    SLOT_CHANGED = "slot_changed"           # another request changed the slot since the turn read it
    SESSION_GONE = "session_gone"           # ended or expired since the turn read it, or another user's (D63)


class TurnWrite(StrictModel):
    """One turn: the user's message, the answer, the session's state after them, and the profile facts
    the turn accepted. All of it is written in one transaction, or none of it (D42).

    The message is a ``Preprocessed``, never a ``str``: only text that went through the redaction of
    step 1 can be stored (R4), and anything else is a type error, not a slip.
    """

    session_id: str
    user_id: str                            # who sent the message: only the session's user writes to it (D63)
    read_version: NonNegativeInt            # the `slot_version` of the state the turn read
    user_message_id: str = Field(min_length=1)
    assistant_message_id: str = Field(min_length=1)
    message: Preprocessed
    answer: GuardedAnswer | None            # None: step 1 answered the message, with a fixed reply
    slot: Pending | None                    # after the turn
    # After the turn. No default: a turn that forgot it would delete the incident that waits. A release and
    # a cancel leave it as it is.
    deferred: IncidentDraft | None
    summary: Summary | None = None          # None: as it was
    profile: tuple[Accepted, ...] = ()      # new values only: each announced by a notice of the answer
    now: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> TurnWrite:
        if self.user_message_id == self.assistant_message_id:
            raise ValueError("the two messages of a turn have two ids")
        skipped = self.message.reply is not None
        if skipped == (self.answer is not None):
            raise ValueError("there is an answer of the LLM exactly when step 1 lets the message through")
        if self.message.to_run is not None:
            raise ValueError("a session command is written by `run_command` (D58)")
        if skipped and self.summary is not None:
            raise ValueError("a turn that step 1 answered makes no summary")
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


class CommandWrite(StrictModel):
    """A session command, to run and to write as a turn, in one transaction (D58). Its reply is not here: it
    says what the transaction found."""

    session_id: str
    user_id: str                            # who sent it: the command runs on their memory (D63)
    read_version: NonNegativeInt
    user_message_id: str = Field(min_length=1)
    assistant_message_id: str = Field(min_length=1)
    message: Preprocessed
    now: AwareDatetime

    @model_validator(mode="after")
    def _consistent(self) -> CommandWrite:
        if self.user_message_id == self.assistant_message_id:
            raise ValueError("the two messages of a turn have two ids")
        if self.message.to_run is None:
            raise ValueError("only a command that step 1 recognized is run")
        return self


class CommandRun(StrictModel):
    commit: Commit
    reply: str | None                       # None: the command didn't run, and nothing changed

    @model_validator(mode="after")
    def _consistent(self) -> CommandRun:
        if (self.reply is not None) != (self.commit is Commit.COMMITTED):
            raise ValueError("a command has a reply exactly when it ran")
        return self
