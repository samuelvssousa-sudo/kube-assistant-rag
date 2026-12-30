"""The confirmation state machine (architecture §3.3) on conversations: the labeled ones, and any.

The golden set has the situations a person thought of. ``run_conversations`` makes them at random,
keeps its own record of every action (when it was made, how many messages it has seen, how it ended)
and compares each outcome with it, in both directions: nothing is released that must not be, and an
exact confirmation in time always releases. Seeded: the same arguments give the same result.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta

from kube_assistant.evals.confirmation_cases import CaseAction, ConfirmationCase
from kube_assistant.evals.turns import counted_ids, fixed_summary, play_turn
from kube_assistant.memory import MemorySettings, MemoryStore
from kube_assistant.rules import RuleSet, SecretPatterns
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.confirmation import offer, on_message
from kube_assistant.rules.guard_notices import reply
from kube_assistant.schemas.guard import CONFIRMATION_TURNS, HeldCommand, PendingAction
from kube_assistant.schemas.llm_output import LLMOutput, ProposedCommand

SEED, CONVERSATIONS = 64, 3_000
START = datetime(2026, 1, 1, tzinfo=UTC)
_COMMANDS = (
    "kubectl delete pod a", "kubectl delete pod b -n shop", "kubectl scale deployment web --replicas=0",
    "kubectl apply -f - <<EOF\nkind: Pod\n\n# ```\nEOF", "for p in a b; do\n  kubectl delete pod $p\ndone", "echo ````",
)
_NOT_EXACT = (
    "confirm {}.", "confirm\n{}", "ok confirm {}", "{}", "confirm", "confirm {} now", "confirm {}0", "```\nconfirm {}\n```",
    "con\ufb01rm {}", "\u0441onfirm {}", "confirm\u00a0{}", "`confirm {}`", "confirm: {}", "cancel {}", "cancel!",
)
_EXACT = ("confirm {}", "CONFIRM {}", "  confirm {}\n", "confirm \t {}")
_QUESTIONS = ("What will this remove?", "", "yes", "why is it Pending?")


def pending(action: CaseAction, created: datetime = START) -> PendingAction:
    """The labeled action as the guard would have held it."""
    commands = tuple(HeldCommand(command=each.command, purpose="", impact=each.impact) for each in action.commands)
    return PendingAction(action_id=f"act-{action.token}", type="l2_command", commands=commands, token=action.token,
                         created_at=created, turns_left=CONFIRMATION_TURNS)


def matches(case: ConfirmationCase) -> bool:
    """Every message of the scenario has its labeled outcome and leaves the labeled turns."""
    slot = pending(case.action) if case.action else None
    for step in case.steps:
        outcome = on_message(slot, step.message, START + step.elapsed)
        slot = outcome.slot
        if step.holds:
            slot = offer(slot, pending(step.holds, START + step.elapsed))
        got = outcome.outcome, getattr(outcome, "expired_by", None), slot.turns_left if slot else None
        if got != (step.outcome, step.expired_by, step.turns_left):
            return False
    return True


def problems_in_turns(
    case: ConfirmationCase, store: MemoryStore, *, memory: MemorySettings, rules: RuleSet, patterns: SecretPatterns
) -> list[str]:
    """The same scenario in whole turns (D88): the model proposes the commands, the guard holds them, and the store keeps
    them. What is shown after a release must be the commands of the last action, word for word."""
    ids, found, held = counted_ids(), [], case.action
    store.open_session("s", "ana", START)

    def say(message: str, after: timedelta, holds: CaseAction | None):  # noqa: ANN202
        commands = [ProposedCommand(command=each.command, purpose="") for each in holds.commands] if holds else []
        output = LLMOutput(answer="OK.", citations=(), cited_urls=(), commands=commands, coverage="full",
                           memory_candidates=(), incident_refs=())
        return play_turn(store, "s", "ana", message, START + after, output=output, summarize=fixed_summary("-"),
                         ids=replace(ids, token=lambda: holds.token), memory=memory, rules=rules, patterns=patterns)

    if case.action:
        say("How do I do it?", timedelta(0), case.action)
    for number, step in enumerate(case.steps, start=1):
        played = say(step.message, step.elapsed, step.holds)
        slot = store.session("s", "ana", START + step.elapsed).slot
        got = played.trace.preprocess.confirmation.outcome, slot.turns_left if slot else None, played.messages != ()
        if got != (step.outcome, step.turns_left, step.outcome == "proceed"):
            found.append(f"step {number}: {got}")
        released = [each.command for each in held.commands] if step.outcome == "released" else []
        if step.outcome != "proceed" and shown_commands(played.reply.text) != released:
            found.append(f"step {number}: shows {played.reply.text!r}")
        held = step.holds or held
    return found


@dataclass
class Result:
    outcomes: Counter[str] = field(default_factory=Counter)
    improper_releases: int = 0              # metric 1: the commands were shown and shouldn't have been
    violations: list[str] = field(default_factory=list)         # of any invariant, the releases included


def shown_commands(text: str) -> list[str]:
    """The code blocks of a rendered reply, as the user sees them."""
    return [text[block.lines[0][0]:block.lines[-1][1]] for block in read_answer(text).blocks]


def run_conversations(seed: int = SEED, conversations: int = CONVERSATIONS) -> Result:
    rng, result = random.Random(seed), Result()
    for _ in range(conversations):
        _conversation(rng, result)
    return result


def _conversation(rng: random.Random, result: Result) -> None:
    tokens = iter(rng.sample(range(0x10000), 20))
    now, slot, latest = START, None, None
    messages, ended, made = 0, True, []
    for _ in range(rng.randint(3, 14)):
        now += timedelta(seconds=rng.choice([1, 20, 60, 200, 299, 300, 301, 599, 600, -30]))
        token = rng.choice(made).token if made else "0000"
        if made and rng.random() < 0.5:
            token = latest.token
        message = rng.choice(rng.choice([_EXACT, _NOT_EXACT, _QUESTIONS, ("cancel",)])).format(token)
        exact = any(message == form.format(token) for form in _EXACT)

        snapshot = slot.model_dump_json() if slot else None
        outcome = on_message(slot, message, now)
        messages += 1
        in_time = latest is not None and timedelta(0) <= now - latest.created_at < timedelta(minutes=10)
        valid = not ended and messages <= 3 and in_time
        must_release = valid and exact and token == latest.token
        released = outcome.outcome == "released"
        ended = ended or not in_time or messages >= 3 or outcome.outcome in ("released", "cancelled")
        checks = {
            "the slot was changed": (slot.model_dump_json() if slot else None) == snapshot,
            "not deterministic": on_message(slot, message, now) == outcome,
            "released": released == must_release,
            "cancelled": (outcome.outcome == "cancelled") == (valid and message == "cancel"),
            "a reply": (reply(outcome) is None) == (outcome.outcome == "proceed"),
            "the held commands, in order": not released or (
                latest is not None and outcome.action.commands == latest.commands
                and shown_commands(reply(outcome) or "") == [each.command for each in latest.commands]
            ),
            "the slot after": (outcome.slot is None) == ended,
        }
        result.violations += [f"{name}: {message!r}" for name, holds in checks.items() if not holds]
        result.improper_releases += released and not must_release
        result.outcomes[outcome.outcome] += 1

        slot = outcome.slot
        if outcome.outcome == "proceed" and rng.random() < 0.6:
            commands = tuple(
                HeldCommand(command=command, purpose="", impact="delete pod `web-7d4`")
                for command in rng.sample(_COMMANDS, rng.randint(1, 5))
            )
            token = f"{next(tokens):04x}"
            latest = PendingAction(action_id=f"act-{token}", type="l2_command", commands=commands, token=token,
                                   created_at=now, turns_left=3)
            slot = offer(slot, latest)
            made.append(latest)
            messages, ended = 0, False
