"""What a message that starts with `/` asks for (docs/02-architecture.md §4, D56).

One type per command. None has the user's text: an ID has a closed form, and a word is one of the list.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field

from kube_assistant.strict_model import StrictModel


class CommandKind(StrEnum):
    SHOW_MEMORY = "show_memory"
    FORGET_INCIDENT = "forget_incident"
    FORGET_PROFILE = "forget_profile"
    FORGET_ALL = "forget_all"
    END_SESSION = "end_session"
    UNKNOWN = "unknown"


class ShowMemory(StrictModel):
    kind: Literal[CommandKind.SHOW_MEMORY] = CommandKind.SHOW_MEMORY


class ForgetIncident(StrictModel):
    kind: Literal[CommandKind.FORGET_INCIDENT] = CommandKind.FORGET_INCIDENT
    incident_id: str = Field(pattern=r"^inc_[0-9a-f]{8}$")          # as every stored one (D53)


class ForgetProfile(StrictModel):
    kind: Literal[CommandKind.FORGET_PROFILE] = CommandKind.FORGET_PROFILE


class ForgetAll(StrictModel):
    kind: Literal[CommandKind.FORGET_ALL] = CommandKind.FORGET_ALL


class EndSession(StrictModel):
    kind: Literal[CommandKind.END_SESSION] = CommandKind.END_SESSION


class UnknownCommand(StrictModel):
    """No command, or not its form: a fixed reply, never the LLM."""

    kind: Literal[CommandKind.UNKNOWN] = CommandKind.UNKNOWN
    name: Literal["memory", "forget", "end"] | None     # the command it misuses; None: no command's word


SessionCommand = Annotated[
    ShowMemory | ForgetIncident | ForgetProfile | ForgetAll | EndSession | UnknownCommand, Field(discriminator="kind")
]
