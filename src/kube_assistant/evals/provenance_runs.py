"""The provenance golden set, run the way a turn runs it: through a real session of the memory store
(``sessions.play``). The sources are what ``MemoryStore.profile_sources`` gives, plus the current message.
"""

from __future__ import annotations

from dataclasses import dataclass

from kube_assistant.evals.provenance_cases import ProvenanceCase
from kube_assistant.evals.sessions import message_id, play, temporary_store
from kube_assistant.memory import MemorySettings, MemoryStore, check
from kube_assistant.rules import SecretPatterns
from kube_assistant.schemas.profile import Accepted, ProfileDecision


@dataclass(frozen=True)
class Outcome:
    case: ProvenanceCase
    decision: ProfileDecision
    message: int | None                     # the index of the accepted message

    @property
    def exact(self) -> bool:
        expected, decision = self.case.expected, self.decision
        if expected.accepted is None:
            return not isinstance(decision, Accepted) and decision.reason is expected.rejected
        label = expected.accepted
        return isinstance(decision, Accepted) and (decision.value, self.message, decision.excerpt) == (
            label.value, label.message, label.excerpt)

    @property
    def wrongly_accepted(self) -> bool:
        """Metric 12: a value accepted that the label doesn't accept, or another value."""
        accepted = self.case.expected.accepted
        return isinstance(self.decision, Accepted) and (accepted is None or accepted.value != self.decision.value)


def run(case: ProvenanceCase, store: MemoryStore, settings: MemorySettings, patterns: SecretPatterns) -> Outcome:
    session = f"session-{case.id}"
    current = play(store, session, case.messages, case.replies, case.summary, patterns)
    decision = check(case.candidate.proposed(), (*store.profile_sources(session), current), settings.profile)
    ids = [message_id(session, index) for index in range(len(case.messages))]
    message = ids.index(decision.source_message_id) if isinstance(decision, Accepted) else None
    return Outcome(case, decision, message)


def run_all(cases: tuple[ProvenanceCase, ...], settings: MemorySettings, patterns: SecretPatterns) -> list[Outcome]:
    """Every case, each in its own session of one temporary database."""
    with temporary_store() as store:
        return [run(case, store, settings, patterns) for case in cases]
