"""Loader and schema for the pasted-content golden set (``evals/datasets/pasted.yaml``).

The file header explains the fields. A label writes each block by its text; ``spans`` finds its
position, so a label that is not in the message, or not in order, doesn't load.
"""

from __future__ import annotations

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
from kube_assistant.schemas.pasted import PastedBlock, PastedKind
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class PastedTag(StrEnum):
    """Closed vocabulary: what the case tests."""

    FENCE = "fence"
    OPEN_FENCE = "open-fence"               # a fence that never closes
    NO_FENCE = "no-fence"
    FRAGMENT = "fragment"                   # a piece of an object or of an output
    BLANK_LINES = "blank-lines"             # blank lines inside the paste
    CRLF = "crlf"
    INJECTION = "injection"                 # an instruction inside the paste
    STACK_TRACE = "stack-trace"
    TWO_BLOCKS = "two-blocks"
    VERSION = "version"                     # what the profile's provenance check reads (§4)
    REDACTED = "redacted"                   # a mark of step 1b inside the paste
    NEGATIVE = "negative"                   # everything was typed
    KNOWN_LIMIT = "known-limit"             # a paste the detection is documented not to see


class ExpectedBlock(StrictModel):
    kind: PastedKind
    text: str = Field(min_length=1)


class PastedCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[PastedTag, ...] = Field(min_length=1)
    text: str = Field(min_length=1)
    blocks: tuple[ExpectedBlock, ...] = ()
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @property
    def spans(self) -> tuple[PastedBlock, ...]:
        """The labels as the detection returns them."""
        spans, position = [], 0
        for block in self.blocks:
            start = self.text.find(block.text, position)
            if start < 0:
                raise ValueError(f"case {self.id!r}: a block is not in the text, or not in order")
            position = start + len(block.text)
            spans.append(PastedBlock(kind=block.kind, start=start, end=position))
        return tuple(spans)

    @model_validator(mode="after")
    def _consistent(self) -> PastedCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        if (PastedTag.NEGATIVE in self.tags) != (not self.blocks):
            raise ValueError(f"case {self.id!r}: `negative` is the tag of a message with nothing pasted")
        _ = self.spans
        return self


class PastedDataset(StrictModel):
    version: Literal[1]
    cases: tuple[PastedCase, ...]

    @model_validator(mode="after")
    def _unique(self) -> PastedDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[PastedCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_pasted_dataset(path: Path) -> PastedDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, PastedDataset)
