"""The incidents of a turn (architecture §3.3, §4, D21, D50-D54). Pure.

* ``check_incident``: may this proposal be shown to the user? The LLM writes an incident, so its service
  and its evidence must be in the user's own messages, and none of its text may show what the output
  guard would remove. Symptom, root cause and fix are a conclusion: no code can check it, so the user
  confirms it.
* ``incident_updates``: who gets the session's slot at the end of the turn, and what waits for a later one.
  An incident never displaces L2 commands: it is deferred.
* ``relevant_incidents``: what a later conversation loads (UC6); ``referred_incidents``: which of those the message is
  about, for the search query (D85).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Iterable, Sequence
from datetime import datetime
from functools import lru_cache

from kube_assistant.rules import RuleSet, incident_confirmation, incident_problem, offer
from kube_assistant.schemas.guard import (
    CONFIRMATION_TURNS,
    GuardedAnswer,
    Notice,
    Pending,
    PendingAction,
    PendingIncident,
)
from kube_assistant.schemas.incident import (
    FIELD_LENGTH,
    SERVICE_LENGTH,
    Incident,
    IncidentDecision,
    IncidentDraft,
    IncidentRejection,
    RejectedIncident,
)
from kube_assistant.schemas.llm_output import IncidentCandidate
from kube_assistant.schemas.memory import Turn
from kube_assistant.schemas.profile import UserMessage
from kube_assistant.strict_model import StrictModel

__all__ = ["LOADED_INCIDENTS", "IncidentUpdate", "check_incident", "incident_updates", "referred_incidents", "relevant_incidents"]

LOADED_INCIDENTS = 3                        # in the context of a turn (§4)

# How the model joins what it copied from several lines: a comma or a semicolon, or an ellipsis.
_JOINT = re.compile(r"[,;]\s|\s*(?:…|\.\.\.)\s*|[\r\n]")
_WEAK_LENGTH = 4                            # a piece shorter than this says nothing alone: `the`, `pod`, `137`
_AROUND = " \t.,;:\"'`"                      # punctuation and quotes the model puts around a piece
# What Kubernetes adds to a workload's name to name its Pods: the hash of the ReplicaSet and five random
# characters, only these five (a DaemonSet or a Job), or a number (a StatefulSet). Its random alphabet has
# no vowels, so `payments-cache` is no Pod of `payments`.
_RANDOM = "[bcdfghjklmnpqrstvwxz2456789]"
_POD_SUFFIX = rf"(?:-(?:{_RANDOM}{{1,10}}-)?{_RANDOM}{{5}}|-\d+)?"


# --- the check (D50, D51) ------------------------------------------------------------------------------

def check_incident(
    candidate: IncidentCandidate, sources: Sequence[UserMessage], rules: RuleSet, now: datetime
) -> IncidentDecision:
    """``sources``: the user's messages of the session, the current one included."""
    def rejected(reason: IncidentRejection) -> RejectedIncident:
        return RejectedIncident(service=candidate.service, reason=reason)

    service, symptom, root_cause, evidence = map(
        _line, (candidate.service, candidate.symptom, candidate.root_cause, candidate.evidence))
    fix = _line(candidate.fix or "")
    if not all((service, symptom, root_cause, evidence)) or len(service) > SERVICE_LENGTH or any(
        len(field) > FIELD_LENGTH for field in (symptom, root_cause, evidence, fix)
    ):
        return rejected(IncidentRejection.INVALID_FIELD)
    draft = IncidentDraft(service=service, symptom=symptom, root_cause=root_cause, fix=fix or None,
                          evidence=evidence, occurred_at=now)
    if problem := incident_problem(draft, rules):
        return rejected(IncidentRejection.HAS_COMMAND if problem == "command" else IncidentRejection.HAS_LINK)
    texts = [_line(message.text).lower() for message in sources]
    if not any(_names(text, service) for text in texts):
        return rejected(IncidentRejection.SERVICE_NOT_STATED)
    pieces = [piece for part in _JOINT.split(candidate.evidence) if (piece := _line(part).strip(_AROUND).lower())]
    if not pieces or not all(any(_has(text, piece) for text in texts) for piece in pieces):
        return rejected(IncidentRejection.EVIDENCE_NOT_STATED)
    known = (service.lower(), symptom.lower())
    if all(len(piece) < _WEAK_LENGTH or any(piece in field for field in known) for piece in pieces):
        return rejected(IncidentRejection.EVIDENCE_TOO_WEAK)
    return draft


def _line(text: str) -> str:
    return " ".join(text.split())


def _has(text: str, piece: str) -> bool:
    """``piece`` in ``text``, whole: `137` is not in `1375`, nor `24mi` in `1024mi`, nor `5` in `0.5`."""
    before = r"(?<!\w)(?<!\d\.)" if piece[0].isalnum() else ""
    after = r"(?!\w|\.\d)" if piece[-1].isalnum() else ""
    return re.search(f"{before}{re.escape(piece)}{after}", text) is not None


def _names(text: str, service: str) -> bool:
    """``text``, in lowercase, names the service: whole, alone or as one of its Pods, or its DNS name."""
    return _name_pattern(service).search(text) is not None


@lru_cache(maxsize=256)
def _name_pattern(service: str) -> re.Pattern[str]:
    return re.compile(rf"(?<![\w.-]){re.escape(service.lower())}{_POD_SUFFIX}(?![\w-])")


# --- the slot (D52) --------------------------------------------------------------------------------------

class IncidentUpdate(StrictModel):
    """The session's slot and its deferred incident after the turn, for ``TurnWrite``."""

    slot: Pending | None
    deferred: IncidentDraft | None
    notices: tuple[Notice, ...] = ()        # the confirmation, when this turn offers an incident

    def shown_in(self, answer: GuardedAnswer) -> GuardedAnswer:
        return answer.with_notices(self.notices)


def incident_updates(
    decisions: Iterable[IncidentDecision],
    *,
    waiting: Pending | None,
    held: PendingAction | None,
    deferred: IncidentDraft | None,
    saved: Iterable[Incident],
    session_id: str,
    new_token: Callable[[], str],
    new_action_id: Callable[[], str],
    new_incident_id: Callable[[], str],
    now: datetime,
) -> IncidentUpdate:
    """The end of a normal turn. ``waiting``: the slot after step 1; ``held``: the L2 commands of step 8;
    ``deferred``: as step 2 read it; ``saved``: the user's incidents, all of them.

    One incident is offered per turn, the first that passed the check. An incident the user already
    confirmed in this session, or that is waiting now, is not offered again: the LLM may propose it in
    every turn, and a new token each time would kill the one the user is about to type.
    """
    here = [incident for incident in saved if incident.session_id == session_id]
    new = [draft for draft in decisions
           if isinstance(draft, IncidentDraft) and not any(_same(draft, incident) for incident in here)]
    draft = new[0] if new else None
    if held is not None:
        displaced = waiting.incident if isinstance(waiting, PendingIncident) else None
        return IncidentUpdate(slot=offer(waiting, held), deferred=draft or displaced or deferred)
    if isinstance(waiting, PendingAction):
        return IncidentUpdate(slot=waiting, deferred=draft or deferred)
    if isinstance(waiting, PendingIncident) and (
        draft is None or _same(draft, waiting.incident) and draft.fix in (None, waiting.incident.fix)
    ):
        return IncidentUpdate(slot=waiting, deferred=deferred)
    chosen = draft or deferred
    if chosen is None:
        return IncidentUpdate(slot=None, deferred=None)
    pending = PendingIncident(
        action_id=new_action_id(), type="save_incident", incident=chosen, incident_id=new_incident_id(),
        token=new_token(), created_at=now, turns_left=CONFIRMATION_TURNS,
    )
    left = None if deferred is None or _same(deferred, chosen) else deferred
    return IncidentUpdate(slot=offer(waiting, pending), deferred=left, notices=(incident_confirmation(pending),))


def _same(one: IncidentDraft, other: IncidentDraft) -> bool:
    """The same diagnosis, maybe in other words: its service, and its root cause or its evidence."""
    return one.service.lower() == other.service.lower() and (
        one.root_cause.lower() == other.root_cause.lower() or one.evidence.lower() == other.evidence.lower())


# --- what a turn loads (D54) ------------------------------------------------------------------------------

def relevant_incidents(incidents: Sequence[Incident], text: str) -> tuple[Incident, ...]:
    """``incidents``: the user's, newest first, as the store gives them; ``text``: the message, redacted.
    The newest of the services it names; when it names none, the newest of all."""
    return (_named(incidents, text) or tuple(incidents))[:LOADED_INCIDENTS]


def referred_incidents(
    incidents: Sequence[Incident], text: str, window: Sequence[Turn], cues: Collection[str],
) -> tuple[Incident, ...]:
    """Which of the loaded ``incidents``, newest first, the message is about (D2, D85): those whose service it names; if
    none, the newest when it has one of ``cues``, whole words in lowercase; if not, none.

    A cue such as "again" counts only in the first message of a session, with no turn in ``window``: later, it refers to
    the conversation."""
    if named := _named(incidents, text):
        return named
    if window:
        return ()
    return tuple(incidents[:1]) if set(cues) & set(re.findall(r"\w+", text.lower())) else ()


def _named(incidents: Sequence[Incident], text: str) -> tuple[Incident, ...]:
    text = _line(text).lower()
    return tuple(incident for incident in incidents if _names(text, incident.service))
