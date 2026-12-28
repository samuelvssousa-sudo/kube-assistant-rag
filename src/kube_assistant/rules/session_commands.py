"""The commands of a session (docs/02-architecture.md §4, D56). Pure: `memory/` runs them.

The whole message decides, trimmed and lowercased, as for the confirmation (D34). A message that starts
with `/` and a word belongs to the code: a known command, or ``UnknownCommand``, whose reply is the list. It
never reaches the LLM, which could answer that something was forgotten when nothing was. What isn't a
command: a path, which has a second `/` in its first word, and a pasted shell prompt (`/app # env`), of
several lines and with no command's word.
"""

from __future__ import annotations

import re

from kube_assistant.schemas.session_command import (
    EndSession,
    ForgetAll,
    ForgetIncident,
    ForgetProfile,
    SessionCommand,
    ShowMemory,
    UnknownCommand,
)

__all__ = ["session_command"]

# Possessive (`++`, `*+`): what is read once is not read again, so a long word costs its length.
_WORD = re.compile(r"/([a-z]++)[^\s/]*+(?=\s|$)")
_FORGET = re.compile(r"/forget[ \t]+(?:(profile)|(all)|(inc_[0-9a-f]{8}))")
_NAMES = frozenset({"memory", "forget", "end"})


def session_command(message: str) -> SessionCommand | None:
    """None: the message is not a command, and goes on as any other."""
    said = message.strip().lower()
    word = _WORD.match(said)
    if word is None:
        return None
    if said == "/memory":
        return ShowMemory()
    if said == "/end":
        return EndSession()
    if forget := _FORGET.fullmatch(said):
        if forget[3]:
            return ForgetIncident(incident_id=forget[3])
        return ForgetProfile() if forget[1] else ForgetAll()
    if word[1] in _NAMES:
        return UnknownCommand(name=word[1])
    return None if re.search(r"[\r\n]", said) else UnknownCommand(name=None)
