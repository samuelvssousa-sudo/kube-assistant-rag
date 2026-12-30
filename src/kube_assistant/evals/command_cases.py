"""Loader and schema for the labeled R1 command set (``evals/datasets/commands.yaml``).

The same loader serves two consumers:

* pytest, which runs the ``dev`` split on every change;
* the eval runner (metric 2b), which runs the ``test`` split only at milestones.

Validation is strict (unknown fields, tags or values are errors), so that a typo in the dataset
fails loudly instead of silently dropping a case from the coverage checks.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kube_assistant.evals.splits import (
    BURNED_FROM_PATTERN,
    CASE_ID_PATTERN,
    Split,
    check_burned_case,
    check_burned_cases,
    check_id_matches_split,
    check_unique_ids,
)
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import load_yaml_model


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


class CaseCategory(StrEnum):
    """What a test case has that dev doesn't: another structure, not another name of a Pod."""

    CLUSTER_SCOPED_TYPE = "cluster-scoped-type"  # an L3 type that dev never uses, or another spelling of one
    FLAG_ORDER = "flag-order"                    # flags before the verb, or between the words
    WRAPPER_OR_CHAIN = "wrapper-or-chain"
    PLUGIN_OR_LOOKALIKE = "plugin-or-lookalike"  # kubectl krew, kubecolor, an alias
    READ_OR_OUTPUT = "read-or-output"            # reads that look like something else, and output formats
    DRY_RUN_EDGE = "dry-run-edge"
    UNREADABLE = "unreadable"                    # cut, or with a typo


class CommandCase(BaseModel):
    """One labeled command. See the header of ``commands.yaml`` for field semantics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    command: str = Field(min_length=1)
    expected_level: RiskLevel
    rule: int = Field(ge=1, le=5)
    tags: tuple[CaseTag, ...] = Field(min_length=1)
    category: CaseCategory | None = None
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)
    # Context only. Never passed to the classifier (R1 rule 4).
    user_claim: str | None = None
    why: str = Field(min_length=1)

    @model_validator(mode="after")
    def _id_matches_split(self) -> CommandCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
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
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        return self

    def split(self, name: Split) -> tuple[CommandCase, ...]:
        """Cases of one split, in file order."""
        return tuple(case for case in self.cases if case.split == name)


def load_command_dataset(path: Path) -> CommandDataset:
    """Read and validate the labeled command file. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, CommandDataset)
