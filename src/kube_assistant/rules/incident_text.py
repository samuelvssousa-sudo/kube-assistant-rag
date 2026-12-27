"""What an incident may not show (architecture §4, D51).

Its fields are written by the LLM and reach the user in a notice, after the guard, and again in later
sessions. So they are read here with the guard's own detectors and its own limits: no command above L1
(metrics 1 and 1b), and no link written by the model (metric 4). An incident with one is refused whole,
never edited: the user confirms exactly what is saved.
"""

from __future__ import annotations

from typing import Literal

from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.classifier import RuleSet, classify
from kube_assistant.rules.guard_commands import text_commands, without_prompt
from kube_assistant.rules.guard_links import find_links
from kube_assistant.rules.guard_notices import incident_lines
from kube_assistant.schemas.incident import IncidentDraft
from kube_assistant.schemas.risk import RiskLevel

__all__ = ["incident_problem"]


def incident_problem(incident: IncidentDraft, rules: RuleSet) -> Literal["command", "link"] | None:
    """The commands are looked for as the user would read them, and in the evidence also outside its code
    span. The links of the evidence are the user's own: the check of memory/ finds it in their messages."""
    for text in (incident_lines(incident), incident.evidence):
        for found in text_commands(read_answer(text), rules):
            if classify(without_prompt(found.command), rules).level > RiskLevel.L1:
                return "command"
    written = (incident.service, incident.symptom, incident.root_cause, incident.fix or "")
    return "link" if any(True for text in written for _ in find_links(text)) else None
