"""Loader and schema for the confirmation's golden set (``evals/datasets/confirmations.yaml``).

The file header explains the fields. This module only makes a scenario unable to say something the
contract can't (schemas/confirmation.py): a release that leaves an action, a cancel that expires one.
"""

from __future__ import annotations

from datetime import timedelta
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.evals.splits import (
    BURNED_FROM_PATTERN,
    CASE_ID_PATTERN,
    Split,
    check_burned_case,
    check_burned_cases,
    check_id_matches_split,
    check_unique_ids,
)
from kube_assistant.schemas.guard import CONFIRMATION_TURNS, MAX_HELD_COMMANDS
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class ConfirmationTag(StrEnum):
    """Closed vocabulary: what the scenario tests."""

    RELEASE = "release"
    EXPIRY_TURNS = "expiry-turns"
    EXPIRY_TIME = "expiry-time"
    CLOCK_BACK = "clock-back"               # a message from before the action was created
    FORM = "form"                           # how the message is written
    LOOK_ALIKE = "look-alike"               # a character of another alphabet, or an invisible one
    PASTED = "pasted"                       # the token inside pasted or quoted content
    WRONG_TOKEN = "wrong-token"
    CANCEL = "cancel"
    NO_ACTION = "no-action"                 # starts with an empty slot
    REPEAT = "repeat"                       # after a release
    REPLACED = "replaced"                   # the guard holds a new action


class ActionCommand(StrictModel):
    command: str = Field(min_length=1)
    impact: str = Field(min_length=1)


class CaseAction(StrictModel):
    token: str = Field(pattern=r"^[0-9a-f]{4}$")
    commands: tuple[ActionCommand, ...] = Field(min_length=1, max_length=MAX_HELD_COMMANDS)


class Step(StrictModel):
    message: str
    after: str = Field(pattern=r"^-?\d+:[0-5]\d$")          # a bare 9:59 is an integer, and refused
    outcome: Literal["released", "cancelled", "wrong_token", "nothing_to_confirm", "proceed"]
    turns_left: int | None = Field(default=None, ge=1, le=CONFIRMATION_TURNS)
    expired_by: Literal["turns", "time"] | None = None
    holds: CaseAction | None = None

    @property
    def elapsed(self) -> timedelta:
        minutes, seconds = self.after.lstrip("-").split(":")
        elapsed = timedelta(minutes=int(minutes), seconds=int(seconds))
        return -elapsed if self.after.startswith("-") else elapsed

    @model_validator(mode="after")
    def _possible(self) -> Step:
        if self.outcome in ("released", "cancelled", "nothing_to_confirm") and self.turns_left is not None:
            raise ValueError(f"{self.outcome} leaves an empty slot")
        if self.outcome in ("released", "cancelled") and self.expired_by:
            raise ValueError(f"an expired action can't be {self.outcome}")
        if self.outcome == "nothing_to_confirm" and self.expired_by == "turns":
            raise ValueError("an action that ran out of turns was already deleted")
        if self.outcome == "wrong_token" and (self.turns_left is None) != (self.expired_by == "turns"):
            raise ValueError("a wrong token leaves the action, or takes its last turn")
        if self.holds and (self.outcome != "proceed" or self.turns_left != CONFIRMATION_TURNS):
            raise ValueError("only a normal turn holds a new action, which starts with every turn")
        if self.expired_by and self.turns_left is not None and not self.holds:
            raise ValueError("an expired action leaves an empty slot")
        return self


class ConfirmationCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[ConfirmationTag, ...] = Field(min_length=1)
    action: CaseAction | None = None
    steps: tuple[Step, ...] = Field(min_length=1)
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _consistent(self) -> ConfirmationCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        if (ConfirmationTag.NO_ACTION in self.tags) != (self.action is None):
            raise ValueError(f"case {self.id!r}: `no-action` is the tag of a scenario without an action")
        return self


class ConfirmationDataset(StrictModel):
    version: Literal[1]
    actions: dict[str, CaseAction]                          # only the YAML anchors, for the reader
    cases: tuple[ConfirmationCase, ...]

    @model_validator(mode="after")
    def _unique(self) -> ConfirmationDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[ConfirmationCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_confirmation_dataset(path: Path) -> ConfirmationDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, ConfirmationDataset)
