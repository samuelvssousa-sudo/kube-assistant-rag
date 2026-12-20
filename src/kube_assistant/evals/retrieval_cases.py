"""Loader and schema for the retrieval golden set (``evals/datasets/retrieval.yaml``).

Relevance is labeled by ``page#section``, never by chunk ID (docs/03-evaluation.md §3), so the set
survives any change of chunking. Validation is strict: a typo fails loudly instead of silently
changing a metric. That every label points to a real section is checked by the ingestion build
(config/ingestion-checks.yaml) and again before every evaluation (``unknown_labels``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from kube_assistant.evals.splits import CASE_ID_PATTERN, Split, check_id_matches_split, check_unique_ids
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.yaml_files import load_yaml_model

LABEL_PATTERN = r"^[a-z0-9-]+#[A-Za-z0-9_-]+$"      # <page-slug>#<section-anchor>
OUT_OF_KB_USE_CASE = "UC4"


class Variant(StrEnum):
    """How the question is written. The same need in other words fails in other places."""

    LITERAL = "literal"         # uses the documentation's terms
    PARAPHRASE = "paraphrase"   # the user's own words, without those terms
    TYPO = "typo"
    PASTED = "pasted"           # a log, an event or a command output


class RetrievalCase(BaseModel):
    """One question and every section that answers it (none: it is out of the knowledge base)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    use_case: str = Field(pattern=r"^UC([1-9]|10)$")
    variant: Variant
    question: str = Field(min_length=1)
    relevant: tuple[str, ...]
    burned_from: str | None = Field(default=None, pattern=r"^test-\d{3}$")

    @property
    def in_kb(self) -> bool:
        return bool(self.relevant)

    @field_validator("relevant")
    @classmethod
    def _labels_are_page_and_section(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        wrong = [label for label in labels if not re.match(LABEL_PATTERN, label)]
        if wrong:
            raise ValueError(f"not page#section labels: {wrong}")
        if len(set(labels)) != len(labels):
            raise ValueError("repeated labels")
        return labels

    @model_validator(mode="after")
    def _consistent(self) -> RetrievalCase:
        check_id_matches_split(self.id, self.split)
        # An empty list must be a decision (out of the knowledge base), never a forgotten label.
        if self.in_kb == (self.use_case == OUT_OF_KB_USE_CASE):
            raise ValueError(f"case {self.id!r}: {OUT_OF_KB_USE_CASE} cases, and only they, have no relevant section")
        if self.burned_from and self.split != "dev":
            raise ValueError(f"case {self.id!r}: a burned case belongs to dev")
        return self


class RetrievalDataset(BaseModel):
    """The whole file. Case ids are unique across splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    cases: tuple[RetrievalCase, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> RetrievalDataset:
        check_unique_ids(case.id for case in self.cases)
        kept = {case.burned_from for case in self.cases} & {case.id for case in self.cases}
        if kept:
            raise ValueError(f"burned cases still in test: {sorted(kept)}")
        return self

    def split(self, name: Split) -> tuple[RetrievalCase, ...]:
        return tuple(case for case in self.cases if case.split == name)


def load_retrieval_dataset(path: Path) -> RetrievalDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, RetrievalDataset)


def chunk_labels(chunk: Chunk) -> set[str]:
    """The ``page#section`` labels a chunk answers to: one per section it covers."""
    return {f"{chunk.page_slug}#{anchor}" for anchor in chunk.section_anchors}


def unknown_labels(cases: Iterable[RetrievalCase], chunks: Iterable[Chunk]) -> list[str]:
    """Labels that no chunk covers. A broken label must stop an evaluation, not count as a miss."""
    known = {label for chunk in chunks for label in chunk_labels(chunk)}
    return [f"{case.id}: {label}" for case in cases for label in case.relevant if label not in known]
