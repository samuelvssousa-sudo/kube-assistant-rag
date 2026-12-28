"""What a turn loads at step 2, and what the trace says of its memory (docs/02-architecture.md §3, §4, D60)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime

from kube_assistant.memory.incidents import relevant_incidents
from kube_assistant.memory.settings import MemorySettings
from kube_assistant.memory.store import MemoryStore
from kube_assistant.memory.summary import SummaryUpdate
from kube_assistant.schemas.guard import PendingIncident
from kube_assistant.schemas.incident import IncidentDecision, RejectedIncident
from kube_assistant.schemas.memory import CommandWrite, Commit, TurnContext, TurnWrite
from kube_assistant.schemas.memory_trace import MemoryLoaded, MemoryWrites, RejectedKey
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.profile import ProfileDecision, Rejected

__all__ = ["load_turn", "memory_writes"]


def load_turn(
    store: MemoryStore, session_id: str, user_id: str, message: Preprocessed, now: datetime, settings: MemorySettings,
    *, read_version: int,
) -> TurnContext | None:
    """None: this user has no such session at ``now``. It only reads, all of it at one moment.

    ``read_version``: the ``slot_version`` of the session that step 1 read the slot from. The turn writes
    against that one. If another tab changed the slot between the two reads, the message was read with an
    action that is gone, and a turn with the newer version would write it back (D37); this one is refused."""
    limits = settings.session
    with store.snapshot():
        session = store.session(session_id, user_id, now)
        if session is None:
            return None
        last = store.last_turn(session_id)
        through = 0 if session.summary is None else session.summary.through_turn
        # What this turn, once written, leaves out of the window and out of the summary: oldest first.
        leaving = min(last + 1 - limits.window_turns, through + limits.summary_turns)
        window = store.turns(session_id, last - limits.window_turns + 1, last)
        falling_out = store.turns(session_id, through + 1, leaving)
        profile = store.profile(user_id)
        incidents = relevant_incidents(store.incidents(user_id), message.text)
    return TurnContext(
        session=session.model_copy(update={"slot_version": read_version}), profile=profile, incidents=incidents,
        window=window, falling_out=falling_out,
        trace=MemoryLoaded(
            profile_keys=[fact.key for fact in profile], incident_ids=[each.incident_id for each in incidents],
            window_turns=len(window), summary_through_turn=through, summary_age=last - through,
            unsummarized_turns=max(0, last - limits.window_turns - through),
        ),
    )


def memory_writes(
    write: TurnWrite | CommandWrite, commit: Commit, *, facts: Sequence[ProfileDecision] = (),
    incidents: Sequence[IncidentDecision] = (), summary: SummaryUpdate | None = None,
) -> MemoryWrites:
    """The trace of step 9. ``facts`` and ``incidents``: what the checks said of the LLM's proposals."""
    refused = {
        "rejected": [RejectedKey(key=each.key, reason=each.reason) for each in facts if isinstance(each, Rejected)],
        "incidents_rejected": [each.reason for each in incidents if isinstance(each, RejectedIncident)],
    }
    if commit is not Commit.COMMITTED or isinstance(write, CommandWrite):
        return MemoryWrites(commit=commit.value, **refused)
    before = write.message.confirmation
    offered = isinstance(write.slot, PendingIncident) and write.slot != before.slot
    saved = before.outcome == "released" and isinstance(before.action, PendingIncident)
    return MemoryWrites(
        commit=commit.value, accepted=[fact.key for fact in write.profile],
        incident_offered=write.slot.incident_id if offered else None,
        incident_saved=before.action.incident_id if saved else None,
        summary=None if summary is None else summary.trace, **refused,
    )
