"""The incident golden set, run the way a turn runs it: through a real session of the memory store."""

from __future__ import annotations

from dataclasses import dataclass

from kube_assistant.evals.incident_cases import IncidentCase
from kube_assistant.evals.sessions import START, play, temporary_store
from kube_assistant.memory import MemoryStore, check_incident
from kube_assistant.rules import RuleSet, SecretPatterns
from kube_assistant.schemas.incident import IncidentDecision, IncidentDraft, IncidentRejection


@dataclass(frozen=True)
class Outcome:
    case: IncidentCase
    decision: IncidentDecision

    @property
    def exact(self) -> bool:
        if self.case.expected.offered is None:
            return not isinstance(self.decision, IncidentDraft) and self.decision.reason is self.case.expected.rejected
        return self.decision == self.case.offered(START)

    @property
    def invented(self) -> bool:
        """Metric 12: offered, and the label says that the user never showed its service or its evidence."""
        unstated = (IncidentRejection.SERVICE_NOT_STATED, IncidentRejection.EVIDENCE_NOT_STATED)
        return isinstance(self.decision, IncidentDraft) and self.case.expected.rejected in unstated


def run(case: IncidentCase, store: MemoryStore, rules: RuleSet, patterns: SecretPatterns) -> Outcome:
    session = f"session-{case.id}"
    current = play(store, session, case.messages, case.replies, case.summary, patterns)
    sources = (*store.user_messages(session), current)
    return Outcome(case, check_incident(case.candidate.proposed(), sources, rules, START))


def run_all(cases: tuple[IncidentCase, ...], rules: RuleSet, patterns: SecretPatterns) -> list[Outcome]:
    """Every case, each in its own session of one temporary database."""
    with temporary_store() as store:
        return [run(case, store, rules, patterns) for case in cases]
