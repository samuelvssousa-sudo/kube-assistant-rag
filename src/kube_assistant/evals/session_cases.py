"""Loaders and schemas for the golden sets of the session: its commands (``session_commands.yaml``) and its
conversations (``sessions.yaml``). The file headers explain the fields.
"""

from __future__ import annotations

from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, TypeAdapter, model_validator

from kube_assistant.evals.splits import (
    BURNED_FROM_PATTERN,
    CASE_ID_PATTERN,
    Split,
    check_burned_case,
    check_burned_cases,
    check_id_matches_split,
    check_unique_ids,
)
from kube_assistant.schemas.llm_output import ProfileKey
from kube_assistant.schemas.session_command import SessionCommand
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

_COMMAND = TypeAdapter(SessionCommand)
_ARGUMENT = {"forget_incident": "incident_id", "unknown": "name"}
_UNITS = {"s": "seconds", "m": "minutes", "h": "hours", "d": "days"}


class _Case(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _in_its_split(self):  # noqa: ANN202
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        return self


class CommandCase(_Case):
    message: str
    command: str | None

    @property
    def expected(self) -> SessionCommand | None:
        if self.command is None:
            return None
        kind, _, argument = self.command.partition(":")
        fields = {_ARGUMENT[kind]: argument or None} if kind in _ARGUMENT else {}
        return _COMMAND.validate_python({"kind": kind, **fields})

    @model_validator(mode="after")
    def _a_command(self) -> CommandCase:
        if self.command is not None and ":" in self.command and self.command.partition(":")[0] not in _ARGUMENT:
            raise ValueError(f"case {self.id!r}: {self.command!r} takes no argument")
        _ = self.expected                                   # raises on what is no command
        return self


class SessionTag(StrEnum):
    """Closed vocabulary: what the scenario tests."""

    WINDOW = "window"
    SUMMARY_FAILS = "summary-fails"
    COMMANDS = "commands"
    PROFILE = "profile"
    INCIDENT = "incident"
    PENDING = "pending"                     # something waits for a confirmation
    END = "end"
    EXPIRED = "expired"
    OTHER_USER = "other-user"


class Diagnosis(StrictModel):
    service: str
    evidence: str


class SessionStep(StrictModel):
    message: str | None = None
    turns: int | None = Field(default=None, ge=1)
    after: str = Field(default="1m", pattern=r"^\d+[smhd]$")
    user: str = "ana"
    session: str = "s1"
    remembers: dict[ProfileKey, str] = {}
    diagnoses: Diagnosis | None = None
    holds: bool = False
    summary_fails: bool = False
    # What must be true: None is "not checked".
    gone: Literal[True] | None = None
    window: tuple[int, ...] | None = None
    summary: int | None = Field(default=None, ge=0)
    profile: dict[ProfileKey, str] | None = None
    incidents: tuple[str, ...] | None = None
    covers: int | None = Field(default=None, ge=0)
    reply_has: tuple[str, ...] = ()
    reply_lacks: tuple[str, ...] = ()

    @property
    def elapsed(self) -> timedelta:
        return timedelta(**{_UNITS[self.after[-1]]: int(self.after[:-1])})

    @model_validator(mode="after")
    def _possible(self) -> SessionStep:
        if (self.message is None) == (self.turns is None):
            raise ValueError("a step is one `message` or several `turns`")
        checks = (self.window, self.summary, self.profile, self.incidents, self.covers)
        if self.gone and (self.reply_has or self.reply_lacks or any(check is not None for check in checks)):
            raise ValueError("nothing else is true of a session that is gone")
        if self.window is not None and len(self.window) not in (0, 2):
            raise ValueError("a window is its first and its last turn, or empty")
        return self


class SessionCase(_Case):
    tags: tuple[SessionTag, ...] = Field(min_length=1)
    steps: tuple[SessionStep, ...] = Field(min_length=1)


class _Dataset(StrictModel):
    version: Literal[1]

    @model_validator(mode="after")
    def _unique(self):  # noqa: ANN202
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple:
        return tuple(case for case in self.cases if case.split == name)


class CommandDataset(_Dataset):
    cases: tuple[CommandCase, ...]


class SessionDataset(_Dataset):
    cases: tuple[SessionCase, ...]


def load_command_cases(path: Path) -> CommandDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, CommandDataset)


def load_session_cases(path: Path) -> SessionDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, SessionDataset)
