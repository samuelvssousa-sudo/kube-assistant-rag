"""Step 1 of a turn: what the message does to the pending action, whether it is a session command, its
secrets, and what was pasted.

The order is fixed (architecture §3): (a) reads the message as the user sent it, because the token
must be the whole message, and so does the command, which takes a turn of the action as any message (D57);
(b) always runs, also when (a) answers the turn, because the message goes to
the history and the trace either way; (c) reads the redacted text, the one its positions refer to.

An error is never caught here: the turn aborts, and nothing unredacted goes on (fail closed, §3.7).
"""

from __future__ import annotations

from datetime import datetime

from kube_assistant.rules.command_replies import unknown_reply
from kube_assistant.rules.confirmation import on_message
from kube_assistant.rules.guard_notices import reply
from kube_assistant.rules.pasted import find_pasted
from kube_assistant.rules.secrets import SecretPatterns, redact
from kube_assistant.rules.session_commands import session_command
from kube_assistant.schemas.guard import Pending
from kube_assistant.schemas.preprocess import Preprocessed
from kube_assistant.schemas.session_command import UnknownCommand

__all__ = ["preprocess"]


def preprocess(message: str, slot: Pending | None, now: datetime, patterns: SecretPatterns) -> Preprocessed:
    outcome = on_message(slot, message, now)
    command = session_command(message)
    redaction = redact(message, patterns)
    return Preprocessed(
        confirmation=outcome,
        command=command,
        reply=unknown_reply(command) if isinstance(command, UnknownCommand) else reply(outcome),
        text=redaction.text,
        secrets=redaction.counts,
        pasted=find_pasted(redaction.text),
    )
