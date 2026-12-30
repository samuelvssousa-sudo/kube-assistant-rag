"""One conversation through the orchestrator, for its tests: a real store, a scripted model, a fixed search and clock."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path

from memory_helpers import PATTERNS, RULES, START, dump

from kube_assistant.evals.turns import PASSAGE, counted_ids, scripted_services
from kube_assistant.llm import Reply, ScriptedTransport
from kube_assistant.memory import MemoryStore
from kube_assistant.orchestrator import TurnResult, run_turn
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.llm_output import IncidentCandidate, LLMOutput, ProfileCandidate, ProposedCommand

DELETE = ProposedCommand(command="kubectl delete pod web-1", purpose="It starts again.")
VERSION = ProfileCandidate(kind="profile", key="cluster_version", value="1.31")
OOM = IncidentCandidate(kind="incident", service="payments-api", symptom="CrashLoopBackOff", fix=None,
                        root_cause="memory limit too low", evidence="OOMKilled")


def output(answer: str = "Look at the events [1].", **fields: object) -> LLMOutput:
    return LLMOutput(**{"answer": answer, "citations": (PASSAGE.chunk_id,), "cited_urls": (), "commands": (),
                        "coverage": "full", "memory_candidates": (), "incident_refs": (), **fields})


class Conversation:
    """``say`` is one turn. ``steps``: what the transport does, when it isn't an output."""

    def __init__(self, path: Path) -> None:
        self.path, self.ids, self.now, self.traces = path, counted_ids(), START, []
        self.store = MemoryStore.open(path, busy_timeout=0.05)
        self.store.open_session("s1", "ana", START)
        self.transport = ScriptedTransport([])

    def say(self, message: str, model: LLMOutput | Sequence[object] | None = None, *, user: str = "ana", session: str = "s1",
            after: timedelta = timedelta(seconds=1), chunks: Sequence[Chunk] = (PASSAGE,), **services: object) -> TurnResult:
        self.now: datetime = self.now + after
        model = output() if model is None else model
        steps = [Reply(model.model_dump_json())] if isinstance(model, LLMOutput) else model
        self.transport = ScriptedTransport(steps)
        made = scripted_services(self.store, self.transport, self.now, ids=self.ids, rules=RULES, patterns=PATTERNS, chunks=chunks)
        self.services = replace(made, **services)
        result = run_turn(self.services, session, user, message)
        self.written = getattr(self.services.traces, "traces", None)
        return result

    def rows(self) -> dict[str, list[tuple]]:
        return dump(self.path)

    @property
    def sent(self) -> str:
        """The message of the user in the only request."""
        (request,) = self.transport.requests
        return request.messages[1].content
