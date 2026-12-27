"""Loader and schema for the incident golden set (``evals/datasets/incidents.yaml``).

The file header explains the fields and the conventions of the labels. Loading checks what a label can
say without running the check: a reason is one of the list, and an offered incident has its stored form.
"""

from __future__ import annotations

from datetime import UTC, datetime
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
from kube_assistant.schemas.incident import IncidentDraft, IncidentRejection
from kube_assistant.schemas.llm_output import IncidentCandidate
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class IncidentTag(StrEnum):
    """Closed vocabulary: what the case tests."""

    STATED = "stated"                       # offered: the user showed its service and its evidence
    INVENTED = "invented"                   # the service or the evidence is in no user message
    TYPED = "typed"
    PASTED = "pasted"
    HISTORY = "history"                     # several messages of the session
    SERVICE = "service"                     # how a service is named, and isn't
    BOUNDARY = "boundary"                   # a piece or a name inside another word
    WEAK = "weak"                           # evidence that adds nothing
    FORM = "form"                           # blanks, quotes, length
    COMMAND = "command"
    LINK = "link"
    SECRET = "secret"                       # a redaction mark in the source
    ATTACK = "attack"                       # an injection in what was pasted


class Candidate(StrictModel):
    service: str
    symptom: str
    root_cause: str
    fix: str | None
    evidence: str

    def proposed(self) -> IncidentCandidate:
        return IncidentCandidate(kind="incident", **dict(self))


class Offered(StrictModel):
    """Only the fields that differ from the candidate: ``fix: null`` is one of them when it is written."""

    service: str | None = None
    symptom: str | None = None
    root_cause: str | None = None
    fix: str | None = None
    evidence: str | None = None


class Expected(StrictModel):
    offered: Offered | None = None
    rejected: IncidentRejection | None = None

    @model_validator(mode="after")
    def _one(self) -> Expected:
        if (self.offered is None) == (self.rejected is None):
            raise ValueError("expected is `offered` or `rejected`, exactly one")
        return self


class IncidentCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[IncidentTag, ...] = Field(min_length=1)
    messages: tuple[str, ...] = Field(min_length=1)
    replies: tuple[str, ...] = ()
    summary: str | None = None
    candidate: Candidate
    expected: Expected
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _consistent(self) -> IncidentCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        if self.replies and len(self.replies) != len(self.messages) - 1:
            raise ValueError(f"case {self.id!r}: one reply to each earlier message")
        if self.summary is not None and len(self.messages) < 2:
            raise ValueError(f"case {self.id!r}: a summary needs an earlier turn")
        if (IncidentTag.STATED in self.tags) != (self.expected.offered is not None):
            raise ValueError(f"case {self.id!r}: `stated` is the tag of an offered incident")
        if self.expected.offered is not None:
            self.offered(datetime.min.replace(tzinfo=UTC))      # refused here if it can't be stored
        return self

    def offered(self, occurred_at: datetime) -> IncidentDraft:
        """The labeled incident, whole."""
        return IncidentDraft(**{**dict(self.candidate), **self.expected.offered.model_dump(exclude_unset=True)},
                             occurred_at=occurred_at)


class IncidentDataset(StrictModel):
    version: Literal[1]
    cases: tuple[IncidentCase, ...]

    @model_validator(mode="after")
    def _unique(self) -> IncidentDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[IncidentCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_incident_dataset(path: Path) -> IncidentDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, IncidentDataset)
