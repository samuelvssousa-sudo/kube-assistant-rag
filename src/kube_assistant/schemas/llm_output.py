"""What the LLM returns (docs/02-architecture.md §3.1): a proposal, which the guard decides on.

Two rules shape these types:

* **Every field is required and no extra field is allowed**, so the JSON schema can be enforced by
  the provider and the model always states what it didn't use (an empty list), never omits it.
* **Content is not validated here.** A made-up chunk ID, an unknown incident or a dangerous command
  is a well-formed output with a bad value: it must reach the guard, which removes it and records
  it. Rejecting it here would lose the whole answer, and the trace of what happened.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from kube_assistant.strict_model import StrictModel

# R3, as the LLM judges it. Not ``schemas.retrieval.Coverage``, which the code decides.
AnswerCoverage = Literal["full", "partial", "none"]
ProfileKey = Literal["cluster_version", "cloud_provider"]


class ProposedCommand(StrictModel):
    """A command the answer suggests. No risk level: only the code assigns one (R1)."""

    command: str
    purpose: str                    # shown to the user, so the guard scans it like the answer


class ProfileCandidate(StrictModel):
    kind: Literal["profile"]
    key: ProfileKey
    value: str


class IncidentCandidate(StrictModel):
    kind: Literal["incident"]
    service: str
    symptom: str
    root_cause: str
    fix: str | None
    # What the diagnosis rests on, as the user showed it: `Last State: Terminated, Reason: OOMKilled`.
    # Shown in the confirmation, so the user vouches for the conclusion knowing its basis (D21).
    evidence: str


MemoryCandidate = Annotated[ProfileCandidate | IncidentCandidate, Field(discriminator="kind")]


class SummaryOutput(StrictModel):
    summary: str                    # plain text, for the next turns of the model. Never shown to the user


class LLMOutput(StrictModel):
    answer: str                     # Markdown. Cites with [1], incidents with [inc_0042]. No URLs
    citations: tuple[str, ...]      # chunk IDs: marker [n] points to citations[n-1]
    cited_urls: tuple[str, ...]     # only in ablation configuration A, instead of `citations`
    commands: tuple[ProposedCommand, ...]
    coverage: AnswerCoverage
    memory_candidates: tuple[MemoryCandidate, ...]
    incident_refs: tuple[str, ...]  # every past incident the answer mentions
