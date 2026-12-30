"""The trace of a turn (docs/02-architecture.md §3.5, D87): one JSONL line, whatever the end of the turn.

What the user wrote is only in ``query``, as step 1 redacted it. What the model wrote went through R4 again. A field that
is None or empty belongs to a step that the turn didn't reach.
"""

from __future__ import annotations

from typing import Literal

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from kube_assistant.schemas.context import ContextTrace
from kube_assistant.schemas.guard import GuardEvent, PendingType
from kube_assistant.schemas.llm import LLMTrace
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.memory_trace import MemoryLoaded, MemoryWrites
from kube_assistant.schemas.preprocess import PreprocessTrace
from kube_assistant.schemas.reply import Reply
from kube_assistant.schemas.retrieval import Coverage
from kube_assistant.schemas.version_fact import VersionFact
from kube_assistant.strict_model import StrictModel

Step = Literal["load", "preprocess", "query", "retrieval", "version_facts", "context", "llm", "guard", "memory", "summary",
               "reply", "trace"]


class Versions(StrictModel):
    """What the turn ran with, read once at startup."""

    git_sha: str | None = Field(pattern=r"^[0-9a-f]{40,64}$")  # None: not a git checkout
    prompt: str = Field(pattern=r"^[0-9a-f]{64}$")              # the hashes of the two files
    rules_yaml: str = Field(pattern=r"^[0-9a-f]{64}$")
    snapshot_commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    model: str


class RetrievedTrace(StrictModel):
    chunk_id: str
    bm25: float
    dense: float
    rank: PositiveInt


class LLMPart(StrictModel):
    raw_output: LLMOutput | None            # before the guard. None: there was no valid one
    call: LLMTrace


class PendingTrace(StrictModel):
    action_id: str
    type: PendingType


class TurnError(StrictModel):
    """Where and what, never the message of the exception: it may have the text of anybody."""

    step: Step
    type: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    aborted: bool                           # False: the memory failed, and the user got the answer (§3.7)


class TurnTrace(StrictModel):
    trace_id: str
    session_id: str
    user_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    ts: AwareDatetime
    versions: Versions
    preprocess: PreprocessTrace | None = None
    memory_loaded: MemoryLoaded | None = None
    query: str | None = None
    retrieval: tuple[RetrievedTrace, ...] = ()
    coverage_code: Coverage | None = None
    version_facts: tuple[VersionFact, ...] = ()         # those that the model read
    context: ContextTrace | None = None
    llm: LLMPart | None = None
    guard: tuple[GuardEvent, ...] = ()
    pending_action: PendingTrace | None = None          # what this turn asks the user to confirm
    memory_writes: MemoryWrites | None = None
    response: Reply | None = None                       # None: the trace itself failed
    latency_ms: dict[Step | Literal["total"], NonNegativeInt]
    error: TurnError | None = None

    @model_validator(mode="after")
    def _an_aborted_turn_leaves_nothing(self) -> TurnTrace:
        if self.error is not None and self.error.aborted and (
            self.pending_action or self.memory_writes or (self.response and self.response.kind != "fixed")
        ):
            raise ValueError("an aborted turn writes nothing, and answers with a fixed text")
        return self
