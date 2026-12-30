"""The fixed texts of the output guard, of the confirmation and of the memory (architecture §3.2, §3.3,
§4): the notices after an answer, the warning line of a held command, and the replies that don't need
the LLM.

One wording per notice, in this module only, as ``describe`` is the only wording of a version fact
(the version notices are ``describe(fact)`` itself). The LLM never writes any of them.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from kube_assistant.rules.classifier import CommandReading, RuleSet, read_command
from kube_assistant.rules.guard_commands import HEREDOC, heredoc_head
from kube_assistant.rules.kubectl_syntax import split_flag
from kube_assistant.schemas.confirmation import MessageOutcome
from kube_assistant.schemas.guard import (
    CONFIRMATION_MINUTES,
    CONFIRMATION_TURNS,
    MAX_HELD_COMMANDS,
    Notice,
    NoticeKind,
    PendingAction,
    PendingIncident,
    PendingType,
)
from kube_assistant.schemas.incident import IncidentDraft
from kube_assistant.schemas.llm_output import ProfileKey

_FIXED = {
    NoticeKind.ESCALATION: (
        "A command in this answer was not shown: it changes nodes or the whole cluster, which is for "
        "your platform team. Tell them what you need and why."
    ),
    NoticeKind.COMMAND_REMOVED: (
        "A command in this answer was removed and not offered, because it couldn't be checked safely. "
        "Ask for it again if you need it."
    ),
    NoticeKind.CHANGES_WORKLOADS: (
        "A command in the text of this answer changes your workloads. Check what it changes before "
        "you run it."
    ),
    NoticeKind.UNKNOWN_INCIDENT: (
        "This answer relied on a past incident that is not in your history, and the text doesn't say "
        "where. Don't rely on what it says about earlier incidents."
    ),
}
_SHELL_COMPOUND = frozenset({"for", "while", "until", "select", "case"})
_SHELL_CLOSERS = frozenset({"done", "fi", "esac", "}"})
_NAMESPACE_FLAGS = frozenset({"-n", "--namespace"})
_ALL_NAMESPACES = frozenset({"-A", "--all-namespaces"})
_SHOWN_FLAGS = frozenset({
    "--replicas", "-l", "--selector", "--dry-run",
    "--clusterrole", "--role", "--verb", "--resource", "--duration",          # what access it gives, and for how long (D71)
})
_POD_VERBS = frozenset({("exec",), ("attach",), ("logs",), ("port-forward",), ("cp",)})     # their first word is a Pod
_NAME_VERBS = frozenset({("create", "token")})             # their first word is a name: the verb already says of what


def notice(kind: NoticeKind) -> Notice:
    """A notice whose text depends on nothing."""
    return Notice(kind=kind, text=_FIXED[kind])


def confirmation(impacts: Sequence[str], token: str) -> Notice:
    one = len(impacts) == 1
    lines = "\n".join(f"- {impact}" for impact in impacts)
    return Notice(kind=NoticeKind.CONFIRMATION, text=(
        f"{'This command changes' if one else f'These {len(impacts)} commands change'} your cluster, "
        f"so {'it is' if one else 'they are'} held until you confirm:\n{lines}\n"
        f"To run {'it' if one else 'all of them, in this order'}, reply with exactly: confirm {token}\n"
        f"This works for your next {CONFIRMATION_TURNS} messages or {CONFIRMATION_MINUTES} minutes."
    ))


def commands_omitted(count: int) -> Notice:
    return Notice(kind=NoticeKind.COMMANDS_OMITTED, text=(
        f"{count} more {'command' if count == 1 else 'commands'} that change your cluster "
        f"{'was' if count == 1 else 'were'} left out: one confirmation covers at most {MAX_HELD_COMMANDS}. "
        "Ask for the rest again, or for one command that covers them."
    ))


# --- the profile (architecture §4) ---------------------------------------------------------------

_PROFILE_LABELS: dict[ProfileKey, str] = {"cluster_version": "cluster version", "cloud_provider": "cloud provider"}
_PROVIDER_NAMES = {"aws": "AWS", "gcp": "Google Cloud", "azure": "Azure"}


def _profile_value(key: ProfileKey, value: str) -> str:
    return _PROVIDER_NAMES.get(value, value) if key == "cloud_provider" else value


def profile_text(key: ProfileKey, value: str) -> str:
    """"cluster version 1.31", "cloud provider AWS"."""
    return f"{_PROFILE_LABELS[key]} {_profile_value(key, value)}"


def profile_saved(key: ProfileKey, value: str, previous: str | None) -> Notice:
    """A fact the user stated, now in the profile: visible, so a misreading is cheap to undo."""
    was = "" if previous is None else f"was {_profile_value(key, previous)}; "
    return Notice(kind=NoticeKind.PROFILE_SAVED, text=(
        f"Saved to your profile: {profile_text(key, value)} ({was}`/forget profile` to undo)"
    ))


def profile_ask(key: ProfileKey, pasted: str | None) -> Notice:
    """Nothing was saved. ``pasted``: the value seen only in pasted text; None: the message was ambiguous."""
    label = _PROFILE_LABELS[key]
    if pasted is None:
        reason = (f"I didn't save your {label}: your message names more than one, "
                  "says which one it isn't, or asks a question.")
    else:
        reason = f"I saw {_profile_value(key, pasted)} in what you pasted, but not where it states your {label}, so it wasn't saved."
    return Notice(kind=NoticeKind.PROFILE_ASK, text=f"{reason} What is your {label}? Type it, and it will be saved.")


# --- the incidents (architecture §4) -------------------------------------------------------------

def incident_confirmation(pending: PendingIncident) -> Notice:
    """The diagnosis as it would be saved, with what it rests on (D21): only the user can vouch for it."""
    return Notice(kind=NoticeKind.INCIDENT_CONFIRMATION, text=(
        "This diagnosis can be saved to your incident history, for later conversations:\n"
        f"{incident_lines(pending.incident)}\n"
        "The assistant wrote it, so save it only if it is right. To save it, reply with exactly: "
        f"confirm {pending.token}\n"
        f"This works for your next {CONFIRMATION_TURNS} messages or {CONFIRMATION_MINUTES} minutes."
    ))


def incident_lines(incident: IncidentDraft) -> str:
    """The fields, one per line. The evidence is the user's own text, pasted logs included: in a code span,
    so none of it is read as Markdown."""
    return "\n".join([
        f"- Service: {incident.service}",
        f"- Symptom: {incident.symptom}",
        f"- Root cause: {incident.root_cause}",
        f"- Fix: {incident.fix or 'not known yet'}",
        f"- Evidence, from your messages: {code_span(incident.evidence)}",
    ])


def code_span(text: str) -> str:
    """``text``, one line, with a fence longer than any run of backticks in it: nothing closes its span."""
    fence = "`" * (1 + max(map(len, re.findall("`+", text)), default=0))
    return f"{fence} {text} {fence}"


# --- the replies to a confirmation (architecture §3.3) ------------------------------------------

CANCELLED: dict[PendingType, str] = {
    "l2_command": "Cancelled: the held commands were discarded, and nothing was released.",
    "save_incident": "Cancelled: the incident was not saved.",
}
NOTHING_TO_CONFIRM = (
    "There is nothing to confirm or cancel. What waits for a confirmation expires, is replaced by something "
    "newer, and is confirmed only once. Ask for it again if you still need it."
)
WRONG_TOKEN: dict[PendingType, str] = {
    "l2_command": (
        "Nothing was released: this is not the exact confirmation of the held commands, which are still "
        "waiting. Send only the confirmation written in the warning, with nothing before or after it, or "
        "send: cancel"
    ),
    "save_incident": (
        "Nothing was saved: this is not the exact confirmation of the incident, which is still waiting. Send "
        "only the confirmation written below it, with nothing before or after it, or send: cancel"
    ),
}
WRONG_TOKEN_EXPIRED: dict[PendingType, str] = {
    "l2_command": (
        "Nothing was released: this is not the exact confirmation of the held commands, and it was the last "
        "message they waited for. Ask for them again if you still need them."
    ),
    "save_incident": (
        "Nothing was saved: this is not the exact confirmation of the incident, and it was the last message it "
        "waited for. Ask to save it again if you still want it."
    ),
}


def reply(outcome: MessageOutcome) -> str | None:
    """The whole answer of a turn that skips the LLM; None: a normal turn."""
    match outcome.outcome:
        case "released":
            action = outcome.action
            return incident_saved(action) if isinstance(action, PendingIncident) else released(action)
        case "cancelled":
            return CANCELLED[outcome.action_type]
        case "nothing_to_confirm":
            return NOTHING_TO_CONFIRM
        case "wrong_token":
            return (WRONG_TOKEN if outcome.slot else WRONG_TOKEN_EXPIRED)[outcome.action_type]
        case "proceed":
            return None


def incident_saved(pending: PendingIncident) -> str:
    """The reply is shown only after the row is written (D37), so it never says so of a lost race."""
    return (f"Saved to your incident history as {pending.incident_id}:\n{incident_lines(pending.incident)}\n"
            f"To undo it: `/forget {pending.incident_id}`")


def released(action: PendingAction) -> str:
    """The confirmed commands, exactly as they were held and in their order, each with its warning."""
    one = len(action.commands) == 1
    parts = [f"Confirmed. The assistant doesn't run commands: run {'this one' if one else 'these'} yourself"
             f"{'' if one else ', in this order'}."]
    for number, held in enumerate(action.commands, start=1):
        # Longer than any run of backticks inside, so that no command can close its own block.
        fence = "`" * max(3, 1 + max(map(len, re.findall("`+", held.command)), default=0))
        impact_line = " ".join(held.impact.split())
        parts.append(f"{'' if one else f'{number}. '}{impact_line}\n\n{fence}bash\n{held.command}\n{fence}")
    return "\n\n".join(parts)


# --- the warning line of a held command (architecture §3.3) ------------------------------------

def impact(command: str, rules: RuleSet) -> str:
    """What the command does and to which object, from R1's own reading: "delete pod `web-7d4` in
    namespace `shop`, with `--force`". Never the command itself, which waits for the confirmation."""
    head = heredoc_head(command)
    readable = HEREDOC.sub(" ", head)                       # `<<EOF` is no argument of the command
    parts = [_part(reading, rules) for reading in read_command(readable, rules) if reading.program not in _SHELL_CLOSERS]
    text = "; then ".join(parts) or "run a command that can't be read"
    return f"{text}, reading the text written after it (a heredoc)" if HEREDOC.search(head) else text


def _part(reading: CommandReading, rules: RuleSet) -> str:
    if reading.program in _SHELL_COMPOUND:
        return f"a shell `{reading.program}` loop"
    if reading.program != "kubectl":
        return f"run `{reading.program}`, a program the assistant doesn't check"
    if not reading.verb:
        return "run kubectl with a command the assistant doesn't know"
    text = " ".join(reading.verb)
    arguments = [argument for argument in reading.arguments if argument != "-"]      # `-f -`: standard input
    if arguments:
        kind, _, name = arguments[0].partition("/")
        names = [name] if name else []
        if reading.verb in _POD_VERBS and not name:
            kind, names = "pod", [kind]
        elif reading.verb in _NAME_VERBS:
            kind, names = "", [arguments[0]]
        names += arguments[1:]
        text += (f" {kind}" if kind else "") + "".join(f" `{name}`" for name in names)
    text += _scope(reading)
    if reading.inner:
        text += f", running `{reading.inner[0]}`"
    shown = [_written(flag.name, flag.value) for flag in reading.flags if _shown(flag.name, flag.value, rules)]
    return text + (f", with {', '.join(f'`{flag}`' for flag in shown)}" if shown else "")


def _scope(reading: CommandReading) -> str:
    for flag in reading.flags:
        if flag.name in _ALL_NAMESPACES:
            return " in all namespaces"
        if flag.name in _NAMESPACE_FLAGS and flag.value:
            return f" in namespace `{flag.value}`"
    return " in the current namespace"


def _shown(name: str, value: str | None, rules: RuleSet) -> bool:
    raising = {split_flag(entry) for entry in rules.flags.raise_to_L2.flags}
    return name in _SHOWN_FLAGS or (name, None) in raising or (name, value) in raising


def _written(name: str, value: str | None) -> str:
    return name if value is None else f"{name}={value}"
