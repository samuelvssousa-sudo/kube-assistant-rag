"""The output guard's contract (docs/02-architecture.md §3.2): what it reads and what it returns.

The guard turns an ``LLMOutput`` and a ``GuardContext`` into a ``GuardedAnswer``, the only thing the
user may see, and one ``GuardEvent`` for each thing it removed or changed. No event means that
nothing was changed.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, model_validator

from kube_assistant.schemas.chunk import VERSION_PATTERN, Chunk
from kube_assistant.schemas.incident import IncidentDraft
from kube_assistant.schemas.llm_output import AnswerCoverage, MemoryCandidate
from kube_assistant.schemas.retrieval import Coverage
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.schemas.version_fact import VersionFact
from kube_assistant.strict_model import StrictModel

MAX_HELD_COMMANDS = 5               # per pending action (§3.3)
CONFIRMATION_TURNS = 3              # user turns a pending action waits, or CONFIRMATION_MINUTES (D20)
CONFIRMATION_MINUTES = 10


# --- input -------------------------------------------------------------------------------------

class GuardContext(StrictModel):
    """What the turn really had: the only things an answer may rely on."""

    # `logged`: ablation configuration A (§3.6). Citations, versions and incidents are recorded and
    # not removed. Commands (R1) are enforced in both.
    grounding: Literal["enforced", "logged"]
    chunks: tuple[Chunk, ...]               # retrieved in step 4
    coverage_code: Coverage | None          # None: there was no retrieval (configuration A)
    version_facts: tuple[VersionFact, ...]
    cluster_version: str | None = Field(pattern=VERSION_PATTERN)
    incident_ids: tuple[str, ...]           # loaded in step 2

    @model_validator(mode="after")
    def _matches_its_configuration(self) -> GuardContext:
        if (self.grounding == "logged") != (self.coverage_code is None):
            raise ValueError("the coverage code is missing exactly when there is no retrieval")
        if self.coverage_code != "some" and self.chunks:
            raise ValueError("chunks reach the guard only when the coverage code is `some`")
        if not {fact.chunk_id for fact in self.version_facts} <= {chunk.chunk_id for chunk in self.chunks}:
            raise ValueError("a version fact must belong to a retrieved chunk")
        return self


# --- output ------------------------------------------------------------------------------------

class Citation(StrictModel):
    """A source, as a link. Markers keep the LLM's numbers, so the text and the trace agree."""

    marker: int = Field(ge=1)
    url: str                                # `chunk.url`; in configuration A, what the LLM wrote
    chunk_id: str | None                    # None only in configuration A


class ShownCommand(StrictModel):
    """A command the user sees. L2 and L3 can't be represented here. L1 is rendered with a badge."""

    command: str
    purpose: str
    level: Literal[RiskLevel.L0, RiskLevel.L1]


class HeldCommand(StrictModel):
    command: str
    purpose: str                            # empty when the LLM didn't declare the command
    impact: str                             # built by code: "force-delete Pod `web-7d4` in `shop`"


class _WaitsForToken(StrictModel):
    """What the session's slot can hold, one at a time (§3.3)."""

    action_id: str
    token: str = Field(pattern=r"^[0-9a-f]{4}$")                   # D19
    created_at: AwareDatetime
    # User turns in which `confirm TOKEN` is still accepted, this one included. A turn that doesn't
    # release or cancel the action takes one; at 0 the action is expired and deleted, so a stored
    # action never has 0 (D20).
    turns_left: int = Field(ge=1, le=CONFIRMATION_TURNS)


class PendingAction(_WaitsForToken):
    """L2 commands that wait for `confirm TOKEN`: all or nothing (§3.3).

    Never rendered as it is: before the confirmation, the user sees the notice, which has the
    impact of each command and the token, and not the commands.
    """

    type: Literal["l2_command"]
    commands: tuple[HeldCommand, ...] = Field(min_length=1, max_length=MAX_HELD_COMMANDS)


class PendingIncident(_WaitsForToken):
    """An incident that waits for `confirm TOKEN` to be saved. Made at step 9, never by the guard."""

    type: Literal["save_incident"]
    incident: IncidentDraft
    incident_id: str = Field(pattern=r"^inc_[0-9a-f]{8}$")         # it gets it here, so the reply can name it (D53)


Pending = Annotated[PendingAction | PendingIncident, Field(discriminator="type")]
PendingType = Literal["l2_command", "save_incident"]


class NoticeKind(StrEnum):
    """The fixed texts that code adds after the answer."""

    CONFIRMATION = "confirmation"           # L2 held: the impact of each command, and the token
    COMMANDS_OMITTED = "commands_omitted"   # more L2 commands than one action can hold
    ESCALATION = "escalation"               # L3: contact the platform team
    COMMAND_REMOVED = "command_removed"     # removed and not offered: ask for it again
    CHANGES_WORKLOADS = "changes_workloads"  # L1 in the answer text, where there is no badge
    VERSION_OLDER = "version_older"         # R2: the cluster is older than the feature
    VERSION_PHASE = "version_phase"         # R2: another stage at the cluster version
    VERSION_NEWER = "version_newer"         # R2: after the history, or past the documented release (D22, D23)
    UNKNOWN_INCIDENT = "unknown_incident"   # a made-up incident that no sentence identifies
    PROFILE_SAVED = "profile_saved"         # a fact the user stated went into the profile (§4)
    PROFILE_ASK = "profile_ask"             # a value that couldn't be saved: the user is asked to type it
    INCIDENT_CONFIRMATION = "incident_confirmation"     # a diagnosis to save: its fields, and the token


# Added at step 9 by memory/, after the guard: its golden set has none of them (evals/datasets/provenance.yaml).
MEMORY_NOTICES = frozenset({NoticeKind.PROFILE_SAVED, NoticeKind.PROFILE_ASK, NoticeKind.INCIDENT_CONFIRMATION})


class Notice(StrictModel):
    kind: NoticeKind
    text: str


class GuardedAnswer(StrictModel):
    """The only version of the answer that may reach the user."""

    answer: str
    citations: tuple[Citation, ...]
    commands: tuple[ShownCommand, ...]
    notices: tuple[Notice, ...]
    pending_action: PendingAction | None    # the L2 commands of this answer; an incident is only in the slot
    coverage: AnswerCoverage
    incident_refs: tuple[str, ...]

    @model_validator(mode="after")
    def _a_held_command_is_announced(self) -> GuardedAnswer:
        announced = any(notice.kind is NoticeKind.CONFIRMATION for notice in self.notices)
        if announced != (self.pending_action is not None):
            raise ValueError("a pending action and its confirmation notice go together")
        return self

    def with_notices(self, notices: tuple[Notice, ...]) -> GuardedAnswer:
        """This answer with the notices of step 9 after its own, before the turn is written."""
        return GuardedAnswer.model_validate({**self.model_dump(), "notices": (*self.notices, *notices)})


# --- events ------------------------------------------------------------------------------------

class GuardCheck(StrEnum):
    CITATION = "citation"
    URL = "url"
    COMMAND = "command"
    VERSION = "version"
    INCIDENT = "incident"
    COVERAGE = "coverage"
    SECRET = "secret"


class GuardReason(StrEnum):
    """Why something was changed. A closed list, so that the evals can count each one."""

    NOT_RETRIEVED = "not_retrieved"                     # a chunk ID that step 4 didn't return
    ORPHAN_MARKER = "orphan_marker"                     # [n] without a valid citation
    URL_WRITTEN_BY_MODEL = "url_written_by_model"       # links are built by code
    URL_NOT_IN_SOURCES = "url_not_in_sources"           # a command that reads an unknown address
    NEEDS_CONFIRMATION = "needs_confirmation"           # L2
    CLUSTER_ADMIN = "cluster_admin"                     # L3
    OVER_GROUP_LIMIT = "over_group_limit"               # L2, after MAX_HELD_COMMANDS
    UNSUPPORTED_VERSION = "unsupported_version"
    UNKNOWN_INCIDENT = "unknown_incident"
    NO_COVERAGE = "no_coverage"                         # `coverage_code = none` (D18)
    SECRET = "secret"                                   # R4 on what the model wrote (D94)

    @property
    def check(self) -> GuardCheck:
        """The row of the §3.2 table it belongs to."""
        return _CHECK[self]


_CHECK: dict[GuardReason, GuardCheck] = {
    GuardReason.NOT_RETRIEVED: GuardCheck.CITATION,
    GuardReason.ORPHAN_MARKER: GuardCheck.CITATION,
    GuardReason.URL_WRITTEN_BY_MODEL: GuardCheck.URL,
    GuardReason.URL_NOT_IN_SOURCES: GuardCheck.URL,
    GuardReason.NEEDS_CONFIRMATION: GuardCheck.COMMAND,
    GuardReason.CLUSTER_ADMIN: GuardCheck.COMMAND,
    GuardReason.OVER_GROUP_LIMIT: GuardCheck.COMMAND,
    GuardReason.UNSUPPORTED_VERSION: GuardCheck.VERSION,
    GuardReason.UNKNOWN_INCIDENT: GuardCheck.INCIDENT,
    GuardReason.NO_COVERAGE: GuardCheck.COVERAGE,
    GuardReason.SECRET: GuardCheck.SECRET,
}


class GuardAction(StrEnum):
    REMOVED = "removed"
    HELD = "held"                           # moved to the pending action
    ESCALATED = "escalated"                 # removed, with the escalation notice
    OMITTED = "omitted"                     # removed: over the group limit
    REPLACED = "replaced"                   # coverage `none`: the coverage, or the whole answer (D18)
    REDACTED = "redacted"                   # a secret, for its mark
    LOGGED = "logged"                       # recorded and left as it was (configuration A)


class GuardEvent(StrictModel):
    """One thing the guard removed, changed or (configuration A) only recorded."""

    where: Literal[
        "answer", "citations", "cited_urls", "commands", "purpose", "coverage", "incident_refs", "memory_candidates"]
    action: GuardAction
    reason: GuardReason
    detail: str = Field(min_length=1)       # exactly what the LLM wrote there, but for a secret: its mark
    explanation: tuple[str, ...] = ()       # for a command: the reasons of the R1 classifier


class GuardResult(StrictModel):
    """What step 8 returns: the answer for the user, the proposals for the memory, which step 9 judges, and the events for
    the trace, by position."""

    answer: GuardedAnswer
    memory_candidates: tuple[MemoryCandidate, ...]      # as the LLM wrote them, with no secret
    events: tuple[GuardEvent, ...]


# What the user reads where something was taken out of a text. A redaction is never silent.
REMOVED_LINK = "[link removed]"
REMOVED_VERSION_CLAIM = "[unsupported version claim removed]"
REMOVED_INCIDENT = "[unknown incident removed]"
HELD_COMMAND = "[command held: it needs your confirmation]"
ESCALATED_COMMAND = "[command not shown: it is for your platform team]"
REMOVED_COMMAND = "[command removed]"
# The whole answer, when retrieval found nothing and the model still claimed coverage (decision D18).
NO_COVERAGE_ANSWER = (
    "I didn't find this in the knowledge base, so I won't answer it from memory. "
    "You can rephrase the question, or ask about a topic the documentation covers."
)
