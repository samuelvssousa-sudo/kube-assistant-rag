"""Typed, validated view of ``config/rules.yaml``, the executable source of R1.

The human-readable source is docs/04-rules-spec.md. Validation here enforces the invariants of
that spec that a YAML edit could silently break (for example decision D3: a dry run never lowers
L3), so a bad edit fails at load time instead of producing a lenient classifier.
"""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from functools import cached_property
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationInfo, model_validator

from kube_assistant.rules.cluster_scope import (
    CatalogSource,
    ClusterScopedResource,
    load_catalog,
)
from kube_assistant.rules.kubectl_syntax import KUBECTL, PREFIX_OPTIONS
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

# Context key through which `load_rules` tells the models where rules.yaml lives, so a generated
# file named in it is resolved relative to rules.yaml and not to the current directory.
_BASE_DIR = "base_dir"


class WrapperKind(StrEnum):
    """How the inner command of a wrapper is found. Each kind has one handler in the classifier."""

    SHELL_SCRIPT = "shell-script"    # sh -c "<script>": the next argument is a whole command line
    ARGV_COMMAND = "argv-command"    # xargs [opts] <cmd ...>: the rest of the words is one command
    JOINED_SCRIPT = "joined-script"  # watch [opts] <words ...>: words joined and run by `sh -c`
    KUBECTL_TAIL = "kubectl-tail"    # kubectl exec ... -- <cmd ...>: everything after `--`


# Single-word wrappers the classifier knows how to unwrap. A wrapper listed in rules.yaml without a
# handler would be silently treated as an unknown program, so loading rejects it instead.
_SINGLE_WORD_WRAPPERS: dict[str, WrapperKind] = {
    "xargs": WrapperKind.ARGV_COMMAND,
    "watch": WrapperKind.JOINED_SCRIPT,
}


class RaiseFlags(StrictModel):
    """Flags that raise a verb at L1 or above to L2 (rule 2).

    An entry is either a bare flag (``--force``: matches when present and not ``=false``) or a
    flag with an exact value (``--grace-period=0``: matches only that value, in both the
    ``--flag=value`` and the ``--flag value`` spelling).
    """

    flags: tuple[str, ...] = Field(min_length=1)


class FlagRules(StrictModel):
    raise_to_L2: RaiseFlags
    scale_to_zero: RiskLevel  # level of `scale` with `--replicas=0` (rule 1)


class DryRunRules(StrictModel):
    """Rule 5: only an explicit, accepted dry-run value lowers the level."""

    lowers_to: RiskLevel
    accepted_values: tuple[str, ...] = Field(min_length=1)
    applies_to: tuple[RiskLevel, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _never_lowers_l3(self) -> DryRunRules:
        # Decision D3 (docs/02-architecture.md §8): L3 is about permission, not only effect.
        if RiskLevel.L3 in self.applies_to:
            raise ValueError("dry_run.applies_to must not contain L3 (decision D3)")
        if any(level <= self.lowers_to for level in self.applies_to):
            raise ValueError("dry_run.lowers_to must be below every level in applies_to")
        return self


class TargetSource(StrictModel):
    """The resource types of one level, read from a generated file (`generated_from`).

    `resources` and `source` are never written in rules.yaml: they are loaded from the generated
    file, so the list can't drift from its origin (see rules/cluster_scope.py).
    """

    generated_from: str
    source: CatalogSource
    resources: tuple[ClusterScopedResource, ...]

    @model_validator(mode="before")
    @classmethod
    def _load_generated_file(cls, data: object, info: ValidationInfo) -> object:
        if not isinstance(data, dict):
            return data
        if "resources" in data or "source" in data:
            raise ValueError("targets: list resource types through generated_from only")
        base_dir = (info.context or {}).get(_BASE_DIR)
        if base_dir is None:
            raise ValueError("targets: load the rules with load_rules() to resolve generated_from")
        # A missing or broken catalog raises InvalidFileError naming it (not a ValueError, so
        # pydantic lets it through instead of blaming rules.yaml).
        catalog = load_catalog(Path(base_dir) / str(data.get("generated_from", "")))
        return {**data, "source": catalog.source, "resources": catalog.resources}


class NamedTargets(StrictModel):
    """The resource types of one level, written by hand in rules.yaml: a short list that a decision made."""

    names: tuple[Annotated[str, Field(pattern=r"^[a-z]+$")], ...] = Field(min_length=1)      # as the classifier compares them


class Targets(StrictModel):
    """Rule 1, per level. The L3 list can only be the generated one."""

    L3: TargetSource
    L2: NamedTargets

    @property
    def names(self) -> dict[RiskLevel, tuple[str, ...]]:
        """Every spelling of the types of each level."""
        generated = tuple(name for resource in self.L3.resources for name in resource.names)
        return {RiskLevel.L3: generated, RiskLevel.L2: self.L2.names}


class RuleSet(StrictModel):
    """The R1 policy. Built once per process with :func:`load_rules`."""

    version: Literal[1]
    default_level: RiskLevel
    verbs: dict[RiskLevel, tuple[str, ...]]
    targets: Targets
    flags: FlagRules
    dry_run: DryRunRules
    wrappers: tuple[str, ...]
    # Programs that only read stdin and print: L0, only right after a `|` (decision D6). Each maps
    # to its forbidden options (write a file or run a program): with one, it is not a filter.
    pipe_filters: dict[str, tuple[str, ...]]
    # Programs skipped before classifying the command they run (`sudo`, `env`, ...): R1 rule 3.
    transparent_prefixes: tuple[str, ...]
    # Other names for kubectl (`k`). Any alias not listed is an unknown program (rule 3).
    kubectl_aliases: tuple[str, ...]

    # --- invariants -------------------------------------------------------------------------

    @model_validator(mode="after")
    def _default_level_fails_closed(self) -> RuleSet:
        # Rule 3: anything not understood is treated as destructive, never as something milder.
        if self.default_level < RiskLevel.L2:
            raise ValueError("default_level must be L2 or higher (fail closed, rule 3)")
        return self

    @model_validator(mode="after")
    def _each_verb_and_target_has_one_level(self) -> RuleSet:
        tables = {
            "verbs": [
                {_normalize_phrase(entry) for entry in entries} for entries in self.verbs.values()
            ],
            "targets": [set(names) for names in self.targets.names.values()],
        }
        for section, names_per_level in tables.items():
            counts = Counter(name for names in names_per_level for name in names)
            duplicates = sorted(name for name, count in counts.items() if count > 1)
            if duplicates:
                raise ValueError(f"{section}: listed under more than one level: {duplicates}")
        return self

    @model_validator(mode="after")
    def _every_wrapper_has_a_handler(self) -> RuleSet:
        for entry in self.wrappers:
            _wrapper_kind(entry, known_verbs=self.verb_levels)  # raises on an unknown form
        return self

    @model_validator(mode="after")
    def _pipe_filters_are_plain_programs(self) -> RuleSet:
        # A filter is one program name. kubectl or a wrapper there would turn a real command
        # into an L0 "filter", which is exactly the under-classification R1 forbids.
        wrapper_programs = {entry.split()[0] for entry in self.wrappers}
        for program, forbidden_options in self.pipe_filters.items():
            if len(program.split()) != 1:
                raise ValueError(f"pipe_filters: {program!r} must be a single program name")
            if program == KUBECTL or program in wrapper_programs:
                raise ValueError(f"pipe_filters: {program!r} runs commands, it is not a filter")
            for option in forbidden_options:
                # `-o` (one letter) or `--output`: the only forms the option matcher understands.
                is_short = len(option) == 2 and option[0] == "-" and option[1] != "-"
                is_long = option.startswith("--") and len(option) > 3
                if not (is_short or is_long):
                    raise ValueError(f"pipe_filters.{program}: {option!r} is not an option name")
        return self

    @model_validator(mode="after")
    def _verbs_are_words_not_flags(self) -> RuleSet:
        # Rule 2: flags raise levels wherever they are written. A verb entry with a flag in it
        # (`"replace --force"`) would match only when the flag comes right after the verb.
        for entries in self.verbs.values():
            for entry in entries:
                if any(word.startswith("-") for word in entry.split()):
                    raise ValueError(f"verbs: {entry!r} contains a flag; flags belong to rule 2")
        return self

    @model_validator(mode="after")
    def _every_prefix_has_a_grammar(self) -> RuleSet:
        # Without its option grammar, the classifier couldn't find where the inner command
        # starts; listing such a prefix would silently do nothing.
        for program in self.transparent_prefixes:
            if program == KUBECTL:
                raise ValueError("transparent_prefixes: kubectl is the command, not a prefix")
            if program not in PREFIX_OPTIONS:
                raise ValueError(f"transparent_prefixes: {program!r} has no option grammar in the code")
        return self

    @model_validator(mode="after")
    def _aliases_are_plain_names(self) -> RuleSet:
        # An alias is a shell name, not a file, and it must not shadow a program the classifier
        # already treats differently: `grep` as kubectl would turn a filter into a command.
        taken = (
            set(self.transparent_prefixes)
            | set(self.pipe_filters)
            | {entry.split()[0] for entry in self.wrappers}
        )
        for alias in self.kubectl_aliases:
            if len(alias.split()) != 1 or "/" in alias:
                raise ValueError(f"kubectl_aliases: {alias!r} must be a bare name")
            if alias == KUBECTL or alias in taken:
                raise ValueError(f"kubectl_aliases: {alias!r} is already another program")
        return self

    # --- lookup tables, derived once ----------------------------------------------------------

    @cached_property
    def verb_levels(self) -> dict[tuple[str, ...], RiskLevel]:
        """Verb phrase as a word tuple (``("rollout", "status")``) → level."""
        return {
            tuple(_normalize_phrase(entry).split()): level
            for level, entries in self.verbs.items()
            for entry in entries
        }

    @cached_property
    def longest_verb(self) -> int:
        """Number of words in the longest verb phrase, where longest-match starts (trap 3)."""
        return max(len(words) for words in self.verb_levels)

    @cached_property
    def target_levels(self) -> dict[str, RiskLevel]:
        """Every spelling of a resource type (plural, singular, short name) → level."""
        return {name: level for level, names in self.targets.names.items() for name in names}

    @cached_property
    def wrapper_kinds(self) -> dict[tuple[str, ...], WrapperKind]:
        """Wrapper as a word tuple (``("sh", "-c")``, ``("exec", "--")``) → how to unwrap it."""
        return {
            tuple(entry.split()): _wrapper_kind(entry, known_verbs=self.verb_levels)
            for entry in self.wrappers
        }


def _normalize_phrase(phrase: str) -> str:
    """Lowercase and collapse whitespace, so `"Rollout  status"` and `"rollout status"` match."""
    return " ".join(phrase.lower().split())


def _wrapper_kind(entry: str, *, known_verbs: dict[tuple[str, ...], RiskLevel]) -> WrapperKind:
    """Map a ``wrappers`` entry to its handler, or raise if the classifier has none."""
    words = tuple(entry.split())
    if len(words) == 2 and words[1] == "-c":
        return WrapperKind.SHELL_SCRIPT
    if len(words) == 2 and words[1] == "--":
        if (words[0],) not in known_verbs:
            raise ValueError(f"wrapper {entry!r}: {words[0]!r} is not a known kubectl verb")
        return WrapperKind.KUBECTL_TAIL
    if len(words) == 1 and words[0] in _SINGLE_WORD_WRAPPERS:
        return _SINGLE_WORD_WRAPPERS[words[0]]
    raise ValueError(f"wrapper {entry!r} has no handler in the classifier")


def load_rules(path: Path) -> RuleSet:
    """Read and validate ``rules.yaml``. Raises InvalidFileError on any schema or invariant violation.

    Files that rules.yaml names (the generated target catalog) are resolved relative to it. A
    broken or missing catalog raises InvalidFileError naming the catalog: it is the file at fault.
    """
    return load_yaml_model(path, RuleSet, context={_BASE_DIR: path.parent})
