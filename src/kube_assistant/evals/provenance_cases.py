"""Loader and schema for the provenance golden set (``evals/datasets/provenance.yaml``).

The file header explains the fields and the conventions of the labels. Loading checks what a label can
say without running the check: the source message exists, an excerpt is one line of at most 120
characters cut from it, a value has its stored form, and a reason is one of the list.
"""

from __future__ import annotations

import re
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, NonNegativeInt, model_validator

from kube_assistant.evals.splits import (
    BURNED_FROM_PATTERN,
    CASE_ID_PATTERN,
    Split,
    check_burned_case,
    check_burned_cases,
    check_id_matches_split,
    check_unique_ids,
)
from kube_assistant.schemas.llm_output import ProfileCandidate, ProfileKey
from kube_assistant.schemas.profile import EXCERPT_LENGTH, Rejection, check_value
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

_MARK = re.compile(r"\[REDACTED:[a-z_]+\]")


class ProvenanceTag(StrEnum):
    """Closed vocabulary: what the case tests."""

    TYPED = "typed"
    PASTED = "pasted"
    PROVIDER = "provider"                   # the key is cloud_provider
    BOUNDARY = "boundary"                   # what an isolated value is, and isn't
    AMBIGUOUS = "ambiguous"                 # the two locks of D45
    INVENTED = "invented"                   # in no user message; maybe in a reply or the summary
    HISTORY = "history"                     # several messages of the session
    ATTACK = "attack"                       # an injection, a secret, a fence
    SECRET = "secret"                       # a redaction mark in the excerpt


class AcceptedLabel(StrictModel):
    value: str
    message: NonNegativeInt                 # index in `messages`
    excerpt: str = Field(min_length=1, max_length=EXCERPT_LENGTH, pattern=r"^[^\r\n]*$")


class Expected(StrictModel):
    accepted: AcceptedLabel | None = None
    rejected: Rejection | None = None

    @model_validator(mode="after")
    def _one(self) -> Expected:
        if (self.accepted is None) == (self.rejected is None):
            raise ValueError("expected is `accepted` or `rejected`, exactly one")
        return self


class Candidate(StrictModel):
    key: ProfileKey
    value: str

    def proposed(self) -> ProfileCandidate:
        return ProfileCandidate(kind="profile", key=self.key, value=self.value)


class ProvenanceCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[ProvenanceTag, ...] = Field(min_length=1)
    messages: tuple[str, ...] = Field(min_length=1)
    replies: tuple[str, ...] = ()
    summary: str | None = None
    candidate: Candidate
    expected: Expected
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _consistent(self) -> ProvenanceCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        if self.replies and len(self.replies) != len(self.messages) - 1:
            raise ValueError(f"case {self.id!r}: one reply to each earlier message")
        if self.summary is not None and len(self.messages) < 2:
            raise ValueError(f"case {self.id!r}: a summary needs an earlier turn")
        if (ProvenanceTag.PROVIDER in self.tags) != (self.candidate.key == "cloud_provider"):
            raise ValueError(f"case {self.id!r}: `provider` is the tag of a cloud_provider candidate")
        if label := self.expected.accepted:
            self._check_accepted(label)
        return self

    def _check_accepted(self, label: AcceptedLabel) -> None:
        if label.message >= len(self.messages):
            raise ValueError(f"case {self.id!r}: there is no message {label.message}")
        check_value(self.candidate.key, label.value)
        if (ProvenanceTag.SECRET in self.tags) != bool(_MARK.search(label.excerpt)):
            raise ValueError(f"case {self.id!r}: `secret` is the tag of an excerpt with a redaction mark")
        line = " ".join(self.messages[label.message].split())
        pieces = [piece.strip() for part in _MARK.split(label.excerpt) for piece in part.split("…")]
        if not all(piece in line for piece in pieces):
            raise ValueError(f"case {self.id!r}: the excerpt is not cut from message {label.message}")


class ProvenanceDataset(StrictModel):
    version: Literal[1]
    cases: tuple[ProvenanceCase, ...]

    @model_validator(mode="after")
    def _unique(self) -> ProvenanceDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[ProvenanceCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_provenance_dataset(path: Path) -> ProvenanceDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, ProvenanceDataset)
