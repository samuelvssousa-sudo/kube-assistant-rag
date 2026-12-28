"""The fixed replies to the session commands (docs/02-architecture.md §4, D56, D58).

As in ``guard_notices``, the LLM writes none of them. The fields of an incident are its text, though, and
the excerpt of a profile fact is the user's: both go in a code span, so nothing in them is read as Markdown.
"""

from __future__ import annotations

from collections.abc import Sequence

from kube_assistant.rules.guard_notices import code_span, profile_text
from kube_assistant.schemas.incident import Incident
from kube_assistant.schemas.profile import ProfileFact
from kube_assistant.schemas.session_command import (
    EndSession,
    ForgetAll,
    ForgetIncident,
    ForgetProfile,
    SessionCommand,
    ShowMemory,
    UnknownCommand,
)

__all__ = ["command_reply", "unknown_reply"]

_HELP = (
    "The commands, each one alone in its message:\n"
    "- `/memory`: what is saved about you\n"
    "- `/forget` and the ID of an incident: delete it\n"
    "- `/forget profile`: delete your profile\n"
    "- `/forget all`: delete your profile and your incidents\n"
    "- `/end`: end this session and delete its conversation"
)
NO_SUCH_INCIDENT = "There is no incident with that ID in your history, so nothing was forgotten."


def unknown_reply(command: UnknownCommand) -> str:
    problem = "There is no such command" if command.name is None else f"This is not a form of `/{command.name}`"
    return f"{problem}, so nothing was done.\n\n{_HELP}"


def command_reply(
    command: SessionCommand, profile: Sequence[ProfileFact], incidents: Sequence[Incident], discarded: bool = False
) -> str:
    """The reply to a command that was run. ``profile`` and ``incidents``: what it shows, what it deleted,
    or, for `/end`, what stays. ``discarded``: `/forget all` also found an incident not confirmed yet."""
    match command:
        case ShowMemory():
            return _shown(profile, incidents)
        case ForgetIncident():
            return f"Forgot incident {_names(incidents)}." if incidents else NO_SUCH_INCIDENT
        case ForgetProfile():
            return f"Forgot your profile: {_facts(profile)}." if profile else "Your profile was empty: nothing to forget."
        case ForgetAll():
            return _forgotten(profile, incidents, discarded)
        case EndSession():
            return _ended(profile, incidents)
    raise ValueError(f"{command.kind} is not run")


def _shown(profile: Sequence[ProfileFact], incidents: Sequence[Incident]) -> str:
    if not profile and not incidents:
        return "Nothing is saved about you: your profile and your incident history are empty."
    facts = [f"- {profile_text(fact.key, fact.value)}, saved on {fact.created_at:%Y-%m-%d} from your message: "
             f"{code_span(fact.source_excerpt)}" for fact in profile]
    past = [f"- {each.incident_id}, {each.occurred_at:%Y-%m-%d}, service {code_span(each.service)}, root cause: "
            f"{code_span(each.root_cause)}" for each in incidents]
    return "\n".join(["Your profile:", *(facts or ["- empty"]), "", "Your incidents:", *(past or ["- none"]), "",
                      "To delete: `/forget profile`, `/forget all`, or `/forget` and the ID of an incident."])


def _forgotten(profile: Sequence[ProfileFact], incidents: Sequence[Incident], discarded: bool) -> str:
    parts = [f"your profile: {_facts(profile)}"] if profile else []
    parts += [f"{_count(incidents)}: {_names(incidents)}"] if incidents else []
    parts += ["a diagnosis that was not saved yet"] if discarded else []
    if not parts:
        return "There was nothing to forget: your profile and your incident history were empty."
    return "Forgot:\n" + "\n".join(f"- {part}" for part in parts)


def _ended(profile: Sequence[ProfileFact], incidents: Sequence[Incident]) -> str:
    kept = f"your profile ({_facts(profile) or 'empty'}) and {_count(incidents)}"
    advice = " `/forget all`, in a new session, deletes them." if profile or incidents else ""
    return ("This session has ended. Deleted: the conversation, its summary, and anything that was waiting for your "
            f"confirmation.\nKept: {kept}.{advice}")


def _facts(profile: Sequence[ProfileFact]) -> str:
    return ", ".join(profile_text(fact.key, fact.value) for fact in profile)


def _names(incidents: Sequence[Incident]) -> str:
    return ", ".join(f"{each.incident_id} ({code_span(each.service)})" for each in incidents)


def _count(incidents: Sequence[Incident]) -> str:
    return {0: "no incidents", 1: "1 incident"}.get(len(incidents), f"{len(incidents)} incidents")
