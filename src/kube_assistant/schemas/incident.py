"""A past incident (docs/02-architecture.md §4, D21): the conclusion of a diagnosis, which only the user
can vouch for.

The LLM proposes an ``IncidentCandidate``. The check of memory/incidents.py makes it an
``IncidentDraft``, which may be shown to the user, or a ``RejectedIncident``, with its reason, for the
trace. The user's confirmation makes the draft an ``Incident``, the only form that is stored.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import AwareDatetime, Field

from kube_assistant.strict_model import StrictModel

SERVICE_LENGTH = 63                         # of a Kubernetes label or Service name
FIELD_LENGTH = 300                          # a sentence or two: never a pasted log (§4)
_ONE_LINE = r"^\S(?:[^\r\n]*\S)?$"           # and no blank at its ends


class IncidentDraft(StrictModel):
    """What the user is asked to confirm. ``occurred_at`` is the turn of the diagnosis, also when the
    question had to wait (§3.3)."""

    service: str = Field(max_length=SERVICE_LENGTH, pattern=_ONE_LINE)
    symptom: str = Field(max_length=FIELD_LENGTH, pattern=_ONE_LINE)
    root_cause: str = Field(max_length=FIELD_LENGTH, pattern=_ONE_LINE)
    fix: str | None = Field(max_length=FIELD_LENGTH, pattern=_ONE_LINE)     # None: not known yet
    evidence: str = Field(max_length=FIELD_LENGTH, pattern=_ONE_LINE)       # found in the user's messages (D50)
    occurred_at: AwareDatetime


class Incident(IncidentDraft):
    """An incident of the user's history, as stored: always one they confirmed."""

    incident_id: str = Field(pattern=r"^inc_[A-Za-z0-9_-]+$")               # as the guard reads `[inc_0042]`
    confirmed_at: AwareDatetime
    session_id: str                         # of the diagnosis; the session itself may be gone


class IncidentRejection(StrEnum):
    """Why a candidate is not offered. A closed list, in the order of the checks."""

    INVALID_FIELD = "invalid_field"                     # blank, or too long
    HAS_COMMAND = "has_command"                         # above L1: only the guard may offer one (R1)
    HAS_LINK = "has_link"                               # written by the model (metric 4)
    SERVICE_NOT_STATED = "service_not_stated"           # the user never named it
    EVIDENCE_NOT_STATED = "evidence_not_stated"         # a piece is in no message of the user
    EVIDENCE_TOO_WEAK = "evidence_too_weak"             # true, and it says nothing more than the incident


class RejectedIncident(StrictModel):
    decision: Literal["rejected"] = "rejected"
    service: str                            # as the LLM wrote it
    reason: IncidentRejection


IncidentDecision = IncidentDraft | RejectedIncident
