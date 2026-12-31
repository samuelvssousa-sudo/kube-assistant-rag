"""Whole turns through the orchestrator, with a scripted model and a fixed search (docs/02-architecture.md §3, D88).

There is no step here: ``play_turn`` gives ``run_turn`` the services of a test, and reads what came out. What step 2
loaded is read in what was **sent to the model** (``Sent``), and not in a variable on the way there.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from functools import cache, cached_property, partial
from itertools import count
from pathlib import Path

from kube_assistant.context import load_context_settings
from kube_assistant.llm import LLMClient, Message, ScriptedTransport, load_llm_settings, scripted_outputs
from kube_assistant.memory import Commit, MemorySettings, MemoryStore, Summarize, load_memory_settings
from kube_assistant.orchestrator import (
    Ids,
    Reply,
    Services,
    Settings,
    TraceList,
    TurnTrace,
    Versions,
    load_query_settings,
    run_turn,
    user_hash,
)
from kube_assistant.prompts import Prompt, load_prompt
from kube_assistant.retrieval import load_retrieval_settings
from kube_assistant.rules import RuleSet, SecretPatterns, load_secret_patterns
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.context import BLOCK_MARKS
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.memory import Summary, Turn
from kube_assistant.schemas.release import load_kubernetes_release
from kube_assistant.schemas.retrieval import Evidence, RetrievalResult, RetrievedChunk

CONFIG = Path(__file__).resolve().parents[3] / "config"
PASSAGE = Chunk(
    chunk_id="debug-pods:events:0", page_slug="debug-pods", section_anchors=["events"],
    url="https://kubernetes.io/docs/tasks/debug/debug-application/debug-pods/#events",
    text="Debug Pods › Events\n\nThe events of a Pod say what happened to it.")


# --- the parts that are not real ---------------------------------------------------------------------

@dataclass
class FixedSearch:
    """Finds the same passages, whatever the question. ``queries``: what it was asked."""

    chunks: Sequence[Chunk] = (PASSAGE,)
    queries: list[str] = field(default_factory=list)

    def search(self, query: str) -> RetrievalResult:
        self.queries.append(query)
        return RetrievalResult(
            query=query, coverage_code="some" if self.chunks else "none",
            evidence=Evidence(identifiers=(), best_bm25=0, best_bm25_share=0, best_dense=0),
            chunks=[RetrievedChunk(chunk=each, rank=rank, score=0, bm25_score=0, bm25_rank=None, dense_score=0, dense_rank=None)
                    for rank, each in enumerate(self.chunks, start=1)])


def fixed_summary(text: str) -> Summarize:
    def summarize(previous: Summary | None, turns: Sequence[Turn]) -> str:
        return text
    return summarize


def counted_ids(tab: int = 0) -> Ids:
    """Never the same one twice, and the same ones in every run. ``tab``: up to 15 tabs share no value."""
    messages, actions, traces, tokens, incidents = count(1), count(1), count(1), count((tab << 12) + 0xA00), count((0xA0 + tab) << 24)
    return Ids(message_id=lambda: f"m{tab}-{next(messages)}", action_id=lambda: f"act{tab}-{next(actions)}",
               token=lambda: f"{next(tokens):04x}", incident_id=lambda: f"inc_{next(incidents):08x}",
               trace_id=lambda: f"t{tab}-{next(traces)}")


@cache
def _project() -> tuple[Settings, Prompt]:
    """The configuration of the repository, as ``build_services`` reads it, but for the versions: no turn depends on them."""
    patterns, prompt = load_secret_patterns(CONFIG / "secrets.yaml"), load_prompt("system")
    llm = load_llm_settings(CONFIG / "llm.yaml", patterns)
    return Settings(
        memory=load_memory_settings(CONFIG / "memory.yaml"), context=load_context_settings(CONFIG / "context.yaml", prompt, llm),
        retrieval=load_retrieval_settings(CONFIG / "retrieval.yaml"), llm=llm, query=load_query_settings(CONFIG / "query.yaml"),
        docs_version=load_kubernetes_release(CONFIG / "kubernetes-release.yaml").minor,
        versions=Versions(git_sha=None, prompt=prompt.sha256, rules_yaml="0" * 64, snapshot_commit="0" * 40, model="scripted"),
    ), prompt


def scripted_services(
    store: MemoryStore, transport: ScriptedTransport, now: datetime, *, ids: Ids, rules: RuleSet, patterns: SecretPatterns,
    memory: MemorySettings | None = None, summarize: Summarize | None = None, chunks: Sequence[Chunk] = (PASSAGE,),
) -> Services:
    """The real configuration and the real steps; the model, the search, the clock and the IDs are the test's."""
    settings, prompt = _project()
    if memory is not None:
        settings = settings.model_copy(update={"memory": memory})
    clock = transport.clock
    return Services(
        store=store, retriever=FixedSearch(chunks), rules=rules, patterns=patterns, prompt=prompt, settings=settings, ids=ids,
        llm=LLMClient(settings.llm, transport, patterns, now=clock.now, sleep=clock.sleep), traces=TraceList(),
        summarize=summarize or fixed_summary("-"), now=lambda: now, timer=clock.now, user_hash=partial(user_hash, salt=b"test"))


# --- one turn ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Sent:
    """What the model was given of the memory, read in the message that was sent. No text inside a block can have the marks
    of its delimiters (D81), so what is found here is what ``context/`` wrote."""

    text: str
    profile: dict[str, str]
    incidents: tuple[tuple[str, str], ...]          # the ID and the service, in their order
    window: tuple[tuple[int, str], ...]             # the number of the turn, and what the user wrote
    summary: str | None

    @classmethod
    def of(cls, text: str) -> Sent:
        summary = _blocks(text, "summary")
        return cls(
            text=text,
            profile=dict(re.findall(r"^(\w+): (.*?) \(the user's words: ", "\n".join(body for _, body in _blocks(text, "profile")),
                                    flags=re.MULTILINE)),
            incidents=tuple((_attribute(head), re.search(r"^service: (.*)$", body, flags=re.MULTILINE)[1])
                            for head, body in _blocks(text, "incident")),
            window=tuple((int(_attribute(head)), _blocks(body, "user")[0][1]) for head, body in _blocks(text, "turn")),
            summary=summary[0][1] if summary else None)


def _blocks(text: str, name: str) -> list[tuple[str, str]]:
    """The attributes and the content of each block of this name."""
    opening, closing = BLOCK_MARKS
    return re.findall(rf"{opening}{name}((?: [^{closing}]*)?){closing}\n(.*?)\n{opening}/{name}{closing}", text, flags=re.DOTALL)


def _attribute(head: str) -> str:
    return re.search(r'"([^"]*)"', head)[1]


@dataclass(frozen=True)
class PlayedTurn:
    reply: Reply
    trace: TurnTrace
    messages: tuple[Message, ...]                   # sent to the model; none: it was not asked

    @property
    def commit(self) -> Commit:
        return Commit(self.trace.memory_writes.commit)

    @property
    def found(self) -> bool:
        """Whether there was such a session."""
        return self.trace.preprocess is not None

    @property
    def shown(self) -> str:
        """All that the user reads: the text, its notices, its commands and its links."""
        reply = self.reply
        return "\n\n".join([
            reply.text, *(each.text for each in reply.notices), *(f"{each.command}\n{each.purpose}" for each in reply.commands),
            *(each.url for each in reply.sources)])

    @cached_property
    def sent(self) -> Sent | None:
        return Sent.of(self.messages[-1].content) if self.messages else None


def play_turn(
    store: MemoryStore, session_id: str, user_id: str, message: str, now: datetime, *, output: LLMOutput, ids: Ids,
    rules: RuleSet, patterns: SecretPatterns, memory: MemorySettings, summarize: Summarize,
) -> PlayedTurn:
    """``output``: what the model returns, if it is asked. Raises when something failed: the orchestrator would turn a
    broken scenario into a polite reply."""
    transport = scripted_outputs(output)
    services = scripted_services(store, transport, now, ids=ids, rules=rules, patterns=patterns, memory=memory, summarize=summarize)
    result = run_turn(services, session_id, user_id, message)
    if result.trace.error is not None:
        raise RuntimeError(f"the turn failed: {result.trace.error}")
    if services.traces.traces != [result.trace]:
        raise RuntimeError("a turn writes one trace")
    return PlayedTurn(result.reply, result.trace, tuple(each for request in transport.requests for each in request.messages))
