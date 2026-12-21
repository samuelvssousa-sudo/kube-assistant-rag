"""Step 1 of a turn: what the message does to the pending action, its secrets, and what was pasted.

The order is fixed (architecture §3): (a) reads the message as the user sent it, because the token
must be the whole message; (b) always runs, also when (a) answers the turn, because the message goes to
the history and the trace either way; (c) reads the redacted text, the one its positions refer to.

An error is never caught here: the turn aborts, and nothing unredacted goes on (fail closed, §3.7).
"""

from __future__ import annotations

from datetime import datetime

from kube_assistant.rules.confirmation import on_message
from kube_assistant.rules.guard_notices import reply
from kube_assistant.rules.pasted import find_pasted
from kube_assistant.rules.secrets import SecretPatterns, redact
from kube_assistant.schemas.guard import PendingAction
from kube_assistant.schemas.preprocess import Preprocessed

__all__ = ["preprocess"]


def preprocess(message: str, slot: PendingAction | None, now: datetime, patterns: SecretPatterns) -> Preprocessed:
    outcome = on_message(slot, message, now)
    redaction = redact(message, patterns)
    return Preprocessed(
        confirmation=outcome,
        reply=reply(outcome),
        text=redaction.text,
        secrets=redaction.counts,
        pasted=find_pasted(redaction.text),
    )
