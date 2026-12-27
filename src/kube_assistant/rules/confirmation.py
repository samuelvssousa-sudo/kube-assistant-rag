"""The confirmation state machine: what a message does to the pending action (architecture §3.3).

Pure functions over the session's slot (``Pending | None``). They store nothing, read no clock
and never change the slot they receive: they return the new one, which the orchestrator stores only
if the turn ends. Two requests at the same time are the memory layer's problem (D37).

The form of the message decides, after trimming and lowercasing the whole of it (D34):

* ``cancel``: cancels;
* ``confirm`` and at most one more word: an attempt. It never reaches the LLM. It releases only as
  ``confirm``, spaces or tabs, and the token of the valid action;
* anything else: a normal turn.

The replies are fixed texts, in ``guard_notices.reply``.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta

from kube_assistant.schemas.confirmation import (
    Cancelled,
    ExpiredBy,
    MessageOutcome,
    NothingToConfirm,
    Proceed,
    Released,
    WrongToken,
)
from kube_assistant.schemas.guard import CONFIRMATION_MINUTES, Pending

_ATTEMPT = re.compile(r"confirm(?:\s+\S+)?")
_EXACT = re.compile(r"confirm[ \t]+([0-9a-f]{4})")
_TIME_LIMIT = timedelta(minutes=CONFIRMATION_MINUTES)
# Who may take the slot from whom: equal or higher. An incident that loses it, or can't take it, is
# deferred by the caller, memory/incidents.py (§3.3).
_PRIORITY = {"save_incident": 0, "l2_command": 1}


def on_message(slot: Pending | None, message: str, now: datetime) -> MessageOutcome:
    """Step 1(a), before anything else reads the message."""
    # `lower`, not `casefold`: case folding turns one character into several, so the ligature in
    # "con\ufb01rm" would become "fi" and release (D34).
    said = message.strip().lower()
    cancel, attempt = said == "cancel", _ATTEMPT.fullmatch(said) is not None

    if slot is None or not _in_time(slot, now):             # time first, whatever turns are left
        gone = {} if slot is None else {"action_id": slot.action_id, "expired_by": ExpiredBy.TIME}
        return NothingToConfirm(**gone) if cancel or attempt else Proceed(**gone)
    if cancel:
        return Cancelled(action_id=slot.action_id, action_type=slot.type)
    exact = _EXACT.fullmatch(said)
    if exact and exact[1] == slot.token:
        return Released(action=slot)

    left = slot.model_copy(update={"turns_left": slot.turns_left - 1}) if slot.turns_left > 1 else None
    took_a_turn = {"action_id": slot.action_id, "slot": left, "expired_by": None if left else ExpiredBy.TURNS}
    return WrongToken(action_type=slot.type, **took_a_turn) if attempt else Proceed(**took_a_turn)


def offer(slot: Pending | None, new: Pending) -> Pending:
    """The slot after a turn that made a new action: the new one replaces an old one of equal or
    lower priority, whose token dies with it."""
    if slot is None or _PRIORITY[new.type] >= _PRIORITY[slot.type]:
        return new
    return slot


def _in_time(action: Pending, now: datetime) -> bool:
    """A negative age means that a clock is wrong: the real age is unknown, so it counts as expired."""
    return timedelta(0) <= now - action.created_at < _TIME_LIMIT
