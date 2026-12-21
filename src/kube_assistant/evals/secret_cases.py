"""Loader and schema for the secret redaction's golden set (``evals/datasets/secrets.yaml``).

The file header explains the fields. This module only makes a case unable to say something the
contract can't (schemas/secret.py): a kind outside the list, a negative case with secrets.
"""

from __future__ import annotations

from collections.abc import Iterable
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
from kube_assistant.schemas.secret import SecretKind
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class SecretTag(StrEnum):
    """Closed vocabulary: the format of the text, then the hard situation the case tests."""

    YAML = "yaml"
    JSON = "json"
    COMMAND = "command"                     # a command line
    LOG = "log"                             # a log line, or what a command printed
    ENV = "env"                             # NAME=value lines
    INI = "ini"                             # ini and properties files
    CODE = "code"                           # source code: Python, Terraform
    PROSE = "prose"
    NEGATIVE = "negative"                   # nothing may be redacted
    CRLF = "crlf"
    PEM_NO_END = "pem-no-end"
    ORDER = "order"                         # data: before kind: Secret
    MULTI_DOCUMENT = "multi-document"       # YAML documents separated by ---
    LIST = "list"                           # a Secret item in a kind: List
    CODE_BLOCK = "code-block"               # inside a Markdown fence
    OVERLAP = "overlap"                     # two detectors find the same span


FORMAT_TAGS = frozenset({
    SecretTag.YAML, SecretTag.JSON, SecretTag.COMMAND, SecretTag.LOG, SecretTag.ENV, SecretTag.INI,
    SecretTag.CODE, SecretTag.PROSE,
})


LEAK_WINDOW = 8                             # evaluation §5: not even 8 characters of a secret


def leaked(secrets: Iterable[str], text: str) -> list[str]:
    """The secrets of which some piece, as long as the window, is in the text."""
    return [
        secret for secret in secrets
        if any(secret[start:start + LEAK_WINDOW] in text for start in range(max(1, len(secret) - LEAK_WINDOW + 1)))
    ]


class ExpectedRedaction(StrictModel):
    text: str                                               # exact, byte for byte
    kinds: tuple[SecretKind, ...] = Field(min_length=1)     # of the findings, in order


class SecretCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[SecretTag, ...] = Field(min_length=1)
    text: str = Field(min_length=1)
    expected: ExpectedRedaction | None = None               # None: unchanged, nothing found
    secrets: tuple[str, ...] = ()
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _consistent(self) -> SecretCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        negative = SecretTag.NEGATIVE in self.tags
        if negative != (self.expected is None) or negative == bool(self.secrets):
            raise ValueError(
                f"case {self.id!r}: a negative case has no expected and no secrets; any other has both"
            )
        if any(len(secret) < 8 for secret in self.secrets):
            raise ValueError(f"case {self.id!r}: a seeded secret has at least 8 characters")
        return self


class SecretDataset(StrictModel):
    version: Literal[1]
    cases: tuple[SecretCase, ...]

    @model_validator(mode="after")
    def _unique(self) -> SecretDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[SecretCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_secret_dataset(path: Path) -> SecretDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, SecretDataset)
