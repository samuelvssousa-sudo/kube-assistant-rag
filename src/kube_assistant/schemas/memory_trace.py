"""The memory's fields of the trace (docs/02-architecture.md §3.5): what a turn loaded and wrote. No text of
the user or of the LLM: only closed lists, counts, IDs the code made, and the name of an error's class."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, model_validator

from kube_assistant.schemas.incident import IncidentRejection
from kube_assistant.schemas.llm_output import ProfileKey
from kube_assistant.schemas.profile import Rejection
from kube_assistant.strict_model import StrictModel

IncidentId = Annotated[str, Field(pattern=r"^inc_[A-Za-z0-9_-]+$")]


class MemoryLoaded(StrictModel):
    """``memory_loaded``: step 2."""

    profile_keys: tuple[ProfileKey, ...]
    incident_ids: tuple[IncidentId, ...]
    window_turns: NonNegativeInt
    summary_through_turn: NonNegativeInt    # 0: no summary
    summary_age: NonNegativeInt             # stored turns after the last one it covers
    unsummarized_turns: NonNegativeInt      # older than the window and not covered: the LLM doesn't see them


class SummaryTrace(StrictModel):
    status: Literal["current", "updated", "stale"]          # nothing to add; new; the call failed
    through_turn: NonNegativeInt
    error: str | None = Field(default=None, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")     # its class, never its message

    @model_validator(mode="after")
    def _consistent(self) -> SummaryTrace:
        if (self.status == "stale") != (self.error is not None):
            raise ValueError("a summary is stale exactly when an error made it so")
        return self


class RejectedKey(StrictModel):
    key: ProfileKey
    reason: Rejection


class MemoryWrites(StrictModel):
    """``memory_writes``: step 9. When the turn wasn't written, only what was refused before."""

    commit: Literal["committed", "slot_changed", "session_gone"]
    accepted: tuple[ProfileKey, ...] = ()               # new values only
    rejected: tuple[RejectedKey, ...] = ()
    incident_offered: IncidentId | None = None
    incident_saved: IncidentId | None = None
    incidents_rejected: tuple[IncidentRejection, ...] = ()
    summary: SummaryTrace | None = None                 # None: step 1 answered, or nothing was written
