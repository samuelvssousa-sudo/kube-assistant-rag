"""Step 3: what is searched for a message (docs/02-architecture.md §3, D2, D85). Pure."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt

from kube_assistant.memory import referred_incidents
from kube_assistant.schemas.incident import Incident
from kube_assistant.schemas.memory import Turn
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class QuerySettings(StrictModel):
    """``config/query.yaml``."""

    version: Literal[1]
    previous_turns: NonNegativeInt
    recurrence_cues: tuple[Annotated[str, Field(pattern=r"^[a-z]+$")], ...]


def load_query_settings(path: Path) -> QuerySettings:
    """Raises InvalidFileError."""
    return load_yaml_model(path, QuerySettings)


def search_query(message: str, window: Sequence[Turn], incidents: Sequence[Incident], settings: QuerySettings) -> str:
    """The message, as step 1 redacted it; then what the user wrote in the last turns, the newest first; then the service
    and the symptom of the loaded incidents that the message is about. Never a reply of the assistant.

    A cue such as "again" refers to an incident only in the first message of a session: later, it refers to the
    conversation."""
    earlier = [turn.user for turn in reversed(window)][:settings.previous_turns]
    about = referred_incidents(incidents, message, () if window else settings.recurrence_cues)
    return "\n".join([message, *earlier, *(f"{each.service} {each.symptom}" for each in about)])
