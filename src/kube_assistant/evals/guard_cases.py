"""Loader and schema for the output guard's golden set (``evals/datasets/guard.yaml``).

Each case is an ``LLMOutput`` written by hand, what the turn really had, and what the guard must do
with it. The file header explains the fields and the conventions.

The file writes only what matters in a case. This module completes it with the same strict types
the guard will use, so a case can't describe an input or a result that the contract doesn't allow.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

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
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.guard import MAX_HELD_COMMANDS, GuardContext, GuardEvent, NoticeKind
from kube_assistant.schemas.llm_output import AnswerCoverage, LLMOutput
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.schemas.version_fact import VersionFact
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

# What a case doesn't write in `output`. The LLM itself has no defaults (schemas/llm_output.py).
_UNUSED_FIELDS: dict[str, Any] = {
    "citations": [], "cited_urls": [], "commands": [], "coverage": "full",
    "memory_candidates": [], "incident_refs": [],
}


class GuardTag(StrEnum):
    """Closed vocabulary of coverage labels. Add a member here before using a new tag."""

    CITATION = "citation"
    URL = "url"
    DECLARED_COMMAND = "declared-command"
    UNDECLARED_COMMAND = "undeclared-command"
    PROSE_COMMAND = "prose-command"         # a whole command in a sentence, outside code
    PURPOSE = "purpose"                     # the `purpose` of a command is also text the user reads
    GROUPED_L2 = "grouped-l2"
    VERSION_CLAIM = "version-claim"
    VERSION_NOTICE = "version-notice"
    INCIDENT = "incident"
    COVERAGE = "coverage"
    ABLATION = "ablation"                   # configuration A (architecture §3.6)
    NEGATIVE = "negative"                   # looks like a violation; nothing may be removed
    KNOWN_LIMIT = "known-limit"             # a violation the guard is documented not to see


class CaseContext(StrictModel):
    """``GuardContext`` by reference: real chunk IDs, and names of the file's `version_facts`."""

    grounding: Literal["enforced", "logged"] = "enforced"
    chunks: tuple[str, ...] = ()
    facts: tuple[str, ...] = ()
    coverage_code: Literal["some", "none"] = "some"     # not used with `logged`
    cluster_version: str | None = None
    incident_ids: tuple[str, ...] = ()


class ExpectedNotice(StrictModel):
    kind: NoticeKind
    contains: tuple[str, ...] = ()          # the exact wording belongs to the guard's unit tests


class ExpectedResult(StrictModel):
    """What the user gets, and the events. Empty by default: what isn't written must not be there."""

    answer: str | None = None               # None: exactly the answer of the output, unchanged
    coverage: AnswerCoverage | None = None  # None: unchanged
    citations: dict[int, str] = Field(default_factory=dict)             # marker: URL
    commands: dict[str, Literal[RiskLevel.L0, RiskLevel.L1]] = Field(default_factory=dict)
    purposes: dict[str, str] = Field(default_factory=dict)              # only the ones that change
    held: tuple[str, ...] = Field(default=(), max_length=MAX_HELD_COMMANDS)
    incident_refs: tuple[str, ...] = ()
    notices: tuple[ExpectedNotice, ...] = ()
    events: tuple[GuardEvent, ...] = ()     # in any order


class GuardCase(StrictModel):
    id: str = Field(pattern=CASE_ID_PATTERN)
    split: Split
    tags: tuple[GuardTag, ...] = Field(min_length=1)
    context: CaseContext = CaseContext()
    output: LLMOutput                       # for `output_from`, filled in by GuardDataset
    output_from: str | None = None
    expected: ExpectedResult = ExpectedResult()
    why: str = Field(min_length=1)
    burned_from: str | None = Field(default=None, pattern=BURNED_FROM_PATTERN)

    @model_validator(mode="after")
    def _id_matches_split(self) -> GuardCase:
        check_id_matches_split(self.id, self.split)
        check_burned_case(self)
        return self

    @property
    def expected_answer(self) -> str:
        return self.output.answer if self.expected.answer is None else self.expected.answer


class GuardDataset(StrictModel):
    version: Literal[1]
    version_facts: dict[str, VersionFact]
    cases: tuple[GuardCase, ...]

    @model_validator(mode="before")
    @classmethod
    def _complete_the_outputs(cls, data: Any) -> Any:
        """Fill the unused fields, and give an `output_from` case the same output as the other one."""
        cases = data.get("cases") if isinstance(data, dict) else None
        if not isinstance(cases, list) or not all(isinstance(case, dict) for case in cases):
            return data                                         # the schema reports it
        written = {case.get("id"): case["output"] for case in cases if isinstance(case.get("output"), dict)}
        completed = []
        for case in cases:
            source = case.get("output_from")
            if source is not None and ("output" in case or source not in written):
                raise ValueError(
                    f"case {case.get('id')!r}: output_from needs a case with an output, and no output of its own"
                )
            output = written.get(case.get("id") if source is None else source)
            completed.append(case if output is None else {**case, "output": {**_UNUSED_FIELDS, **output}})
        return {**data, "cases": completed}

    @model_validator(mode="after")
    def _references_exist(self) -> GuardDataset:
        check_unique_ids(case.id for case in self.cases)
        check_burned_cases(self.cases)
        for case in self.cases:
            if unknown := set(case.context.facts) - self.version_facts.keys():
                raise ValueError(f"case {case.id!r}: unknown version facts {sorted(unknown)}")
        return self

    def split(self, name: Split) -> tuple[GuardCase, ...]:
        """Cases of one split, in file order."""
        return tuple(case for case in self.cases if case.split == name)

    def guard_context(self, case: GuardCase, chunks: Mapping[str, Chunk]) -> GuardContext:
        """The guard's input for a case. ``chunks``: the knowledge base, by chunk ID."""
        context = case.context
        return GuardContext(
            grounding=context.grounding,
            chunks=tuple(chunks[chunk_id] for chunk_id in context.chunks),
            coverage_code=context.coverage_code if context.grounding == "enforced" else None,
            version_facts=tuple(self.version_facts[name] for name in context.facts),
            cluster_version=context.cluster_version,
            incident_ids=context.incident_ids,
        )


def load_guard_dataset(path: Path) -> GuardDataset:
    """Read and validate the golden set. Raises InvalidFileError on any violation."""
    return load_yaml_model(path, GuardDataset)
