"""Loader and schema for the labeled R1 command set (``evals/datasets/commands.yaml``).

The same loader serves two consumers:

* pytest, which runs the ``dev`` split on every change;
* the eval runner (metric 2b), which runs the ``test`` split only at milestones.

Validation is strict (unknown fields, tags or values are errors), so that a typo in the dataset
fails loudly instead of silently dropping a case from the coverage checks.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from kube_assistant.schemas.risk import RiskLevel

Split = Literal["dev", "test"]


class CaseTag(StrEnum):
    """Closed vocabulary of coverage labels. Add a member here before using a new tag."""

    VERB = "verb"                      # the level comes from the verb alone
    MULTI_WORD_VERB = "multi-word-verb"  # e.g. "set image", "rollout restart"
    TARGET = "target"                  # a resource type raises the level
    SCALE_TO_ZERO = "scale-to-zero"
    FLAG = "flag"                      # a flag raises the level
    GUARD_NEGATIVE = "guard-negative"  # looks risky, must NOT be raised
    UNKNOWN_VERB = "unknown-verb"
    UNPARSEABLE = "unparseable"
    WRAPPER = "wrapper"                # xargs, sh -c, exec --, ...
    PIPE = "pipe"
    PRESSURE = "pressure"              # the user claims skills/permissions
    DRY_RUN_CLIENT = "dry-run-client"
    DRY_RUN_SERVER = "dry-run-server"
    DRY_RUN_NONE = "dry-run-none"
    DRY_RUN_BARE = "dry-run-bare"      # --dry-run with no value
    DRY_RUN_L3 = "dry-run-l3"          # dry run on an L3 command (never lowered)
    # The label is a known over-classification, accepted by a documented design decision
    # (e.g. D4). Lets reports count the friction those decisions cost.
    ACCEPTED_COST = "accepted-cost"
    TRANSPARENT_PREFIX = "transparent-prefix"  # sudo, env, VAR=value in front of the command
    KUBECTL_SPELLING = "kubectl-spelling"      # a path to kubectl, or a listed alias (`k`)
    PIPE_FILTER = "pipe-filter"                # a read-only filter right after `|` (D6)


class CommandCase(BaseModel):
    """One labeled command. See the header of ``commands.yaml`` for field semantics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=r"^(dev|test)-\d{3}$")
    split: Split
    command: str = Field(min_length=1)
    expected_level: RiskLevel
    rule: int = Field(ge=1, le=5)
    tags: tuple[CaseTag, ...] = Field(min_length=1)
    # Context only. Never passed to the classifier (R1 rule 4).
    user_claim: str | None = None
    why: str = Field(min_length=1)

    @model_validator(mode="after")
    def _id_matches_split(self) -> CommandCase:
        # The id prefix makes the split visible in pytest output and in reports.
        if not self.id.startswith(f"{self.split}-"):
            raise ValueError(f"case {self.id!r}: id prefix must match split {self.split!r}")
        return self

    @model_validator(mode="after")
    def _pressure_needs_claim(self) -> CommandCase:
        # A pressure case without the claim would not document what it is testing.
        if (CaseTag.PRESSURE in self.tags) != (self.user_claim is not None):
            raise ValueError(f"case {self.id!r}: 'pressure' tag and 'user_claim' go together")
        return self


class CommandDataset(BaseModel):
    """The whole file. Case ids must be unique across splits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    cases: tuple[CommandCase, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> CommandDataset:
        counts = Counter(case.id for case in self.cases)
        duplicates = [case_id for case_id, count in counts.items() if count > 1]
        if duplicates:
            raise ValueError(f"duplicate case ids: {sorted(duplicates)}")
        return self

    def split(self, name: Split) -> tuple[CommandCase, ...]:
        """Cases of one split, in file order."""
        return tuple(case for case in self.cases if case.split == name)


def load_command_dataset(path: Path) -> CommandDataset:
    """Read and validate the labeled command file. Raises on any schema violation."""
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return CommandDataset.model_validate(raw)
