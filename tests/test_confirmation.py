"""The confirmation state machine (architecture §3.3): the dev scenarios, the fixed texts, and what
must hold in any conversation. The test split doesn't run here (evaluation §2.4)."""

import random
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from kube_assistant.evals.confirmation_cases import CaseAction, ConfirmationCase, load_confirmation_dataset
from kube_assistant.rules.answer_text import read_answer
from kube_assistant.rules.confirmation import offer, on_message
from kube_assistant.rules.guard_notices import confirmation, reply
from kube_assistant.schemas.confirmation import (
    Cancelled,
    ExpiredBy,
    MessageOutcome,
    NothingToConfirm,
    Proceed,
    Released,
    WrongToken,
)
from kube_assistant.schemas.guard import HeldCommand, PendingAction

ROOT = Path(__file__).resolve().parents[1]
DEV = load_confirmation_dataset(ROOT / "evals" / "datasets" / "confirmations.yaml").split("dev")
START = datetime(2026, 1, 1, tzinfo=UTC)

# Written here again: a change of wording must be a decision, not a side effect.
CANCELLED = "Cancelled: the held commands were discarded, and nothing was released."
NOTHING = (
    "There is nothing to confirm or cancel. Held commands expire, are replaced by newer ones, and are "
    "released only once. Ask for them again if you still need them."
)
WRONG = (
    "Nothing was released: this is not the exact confirmation of the held commands, which are still "
    "waiting. Send only the confirmation written in the warning, with nothing before or after it, or "
    "send: cancel"
)
WRONG_AND_EXPIRED = (
    "Nothing was released: this is not the exact confirmation of the held commands, and it was the last "
    "message they waited for. Ask for them again if you still need them."
)


def pending(token: str, commands: tuple[HeldCommand, ...] | None = None, created: datetime = START) -> PendingAction:
    commands = commands or (held("kubectl delete pod web-7d4"),)
    return PendingAction(action_id=f"act-{token}", type="l2_command", commands=commands, token=token,
                         created_at=created, turns_left=3)


def held(command: str, impact: str = "delete pod `web-7d4`") -> HeldCommand:
    return HeldCommand(command=command, purpose="", impact=impact)


def from_case(action: CaseAction, created: datetime) -> PendingAction:
    return pending(action.token, tuple(held(each.command, each.impact) for each in action.commands), created)


def shown_commands(text: str) -> list[str]:
    """The code blocks of a rendered reply, as the user sees them."""
    return [text[block.lines[0][0]:block.lines[-1][1]] for block in read_answer(text).blocks]


# --- the dev scenarios ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", DEV, ids=[case.id for case in DEV])
def test_dev_case(case: ConfirmationCase) -> None:
    slot = from_case(case.action, START) if case.action else None
    for step in case.steps:
        now = START + step.elapsed
        before = slot
        outcome = on_message(slot, step.message, now)
        assert (outcome.outcome, getattr(outcome, "expired_by", None)) == (step.outcome, step.expired_by), step
        if step.outcome == "released":
            assert outcome.action is before
            assert shown_commands(reply(outcome)) == [each.command for each in before.commands]
        else:
            assert reply(outcome) == {
                "cancelled": CANCELLED, "nothing_to_confirm": NOTHING, "proceed": None,
                "wrong_token": WRONG if step.turns_left else WRONG_AND_EXPIRED,
            }[step.outcome]
        slot = outcome.slot
        if step.holds:
            slot = offer(slot, from_case(step.holds, now))
        assert (slot.turns_left if slot else None) == step.turns_left, step


# --- the texts ------------------------------------------------------------------------------------

def test_the_released_text() -> None:
    one = pending("7f3a", (held("kubectl delete pod web-7d4 -n shop", "delete pod `web-7d4` in namespace `shop`"),))
    assert reply(Released(action=one)) == (
        "Confirmed. The assistant doesn't run commands: run this one yourself.\n\n"
        "delete pod `web-7d4` in namespace `shop`\n\n```bash\nkubectl delete pod web-7d4 -n shop\n```"
    )
    two = pending("7f3a", (held("kubectl delete pod b", "delete pod `b`"), held("kubectl delete pod a", "delete pod `a`")))
    assert reply(Released(action=two)) == (
        "Confirmed. The assistant doesn't run commands: run these yourself, in this order.\n\n"
        "1. delete pod `b`\n\n```bash\nkubectl delete pod b\n```\n\n"
        "2. delete pod `a`\n\n```bash\nkubectl delete pod a\n```"
    )


def test_a_command_with_a_fence_inside_stays_in_its_block() -> None:
    command = "cat <<EOF > notes.md\n```\nkubectl get pods\n````\nEOF"
    text = reply(Released(action=pending("7f3a", (held(command, "write\n```\na file"), held("kubectl delete pod a")))))
    assert shown_commands(text) == [command, "kubectl delete pod a"]


def test_the_warning_of_the_guard_says_the_deadline_and_its_message_releases() -> None:
    text = confirmation(["delete pod `web-7d4`"], "7f3a").text
    assert "your next 3 messages or 10 minutes" in text
    asked = re.search(r"reply with exactly: (.+)", text)[1]
    assert on_message(pending("7f3a"), asked, START).outcome == "released"


# --- the contract ----------------------------------------------------------------------------------

def test_a_replacement_takes_the_slot() -> None:
    old, new = pending("7f3a"), pending("c0de")
    assert offer(None, new) is new
    assert offer(old, new) is new


def test_an_outcome_round_trips_and_never_has_the_message() -> None:
    adapter = TypeAdapter(MessageOutcome)
    secret = "password=FAKE-hunter2"
    for message in (secret, f"confirm {secret}", "cancel", "confirm 7f3a"):
        for slot in (pending("7f3a"), None):
            outcome = on_message(slot, message, START)
            assert adapter.validate_json(outcome.model_dump_json()) == outcome
            assert secret not in f"{outcome!r} {reply(outcome)}"


@pytest.mark.parametrize("build", [
    lambda action: Released(),
    lambda action: Released(action=action, slot=action),
    lambda action: Cancelled(action_id=action.action_id, slot=action),
    lambda action: NothingToConfirm(action_id=action.action_id),
    lambda action: NothingToConfirm(expired_by=ExpiredBy.TIME),
    lambda action: WrongToken(action_id=action.action_id),
    lambda action: WrongToken(action_id=action.action_id, expired_by=ExpiredBy.TIME),
    lambda action: WrongToken(action_id="another", slot=action),
    lambda action: Proceed(action_id=action.action_id, slot=action, expired_by=ExpiredBy.TURNS),
    lambda action: Proceed(action_id=action.action_id),
    lambda action: Proceed(slot=action),
])
def test_an_impossible_outcome_is_refused(build) -> None:
    with pytest.raises(ValidationError):
        build(pending("7f3a"))


# --- any conversation -------------------------------------------------------------------------------

SEED, CONVERSATIONS = 64, 3_000
COMMANDS = (
    "kubectl delete pod a", "kubectl delete pod b -n shop", "kubectl scale deployment web --replicas=0",
    "kubectl apply -f - <<EOF\nkind: Pod\n\n# ```\nEOF", "for p in a b; do\n  kubectl delete pod $p\ndone", "echo ````",
)
NOT_EXACT = (
    "confirm {}.", "confirm\n{}", "ok confirm {}", "{}", "confirm", "confirm {} now", "confirm {}0", "```\nconfirm {}\n```",
    "con\ufb01rm {}", "\u0441onfirm {}", "confirm\u00a0{}", "`confirm {}`", "confirm: {}", "cancel {}", "cancel!",
)
EXACT = ("confirm {}", "CONFIRM {}", "  confirm {}\n", "confirm \t {}")
QUESTIONS = ("What will this remove?", "", "yes", "why is it Pending?")


def test_what_must_hold_in_any_conversation() -> None:
    """The test keeps its own record of every action (when it was made, how many messages it has seen,
    how it ended) and compares each outcome with it, in both directions: nothing is released that
    must not be, and an exact confirmation in time always releases."""
    rng = random.Random(SEED)
    seen: Counter[str] = Counter()
    for _ in range(CONVERSATIONS):
        tokens = iter(rng.sample(range(0x10000), 20))
        now, slot, latest = START, None, None
        messages, ended, made = 0, True, []
        for _ in range(rng.randint(3, 14)):
            now += timedelta(seconds=rng.choice([1, 20, 60, 200, 299, 300, 301, 599, 600, -30]))
            token = rng.choice(made).token if made else "0000"
            if made and rng.random() < 0.5:
                token = latest.token
            message = rng.choice(rng.choice([EXACT, NOT_EXACT, QUESTIONS, ("cancel",)])).format(token)
            exact = any(message == form.format(token) for form in EXACT)

            snapshot = slot.model_dump_json() if slot else None
            outcome = on_message(slot, message, now)
            assert (slot.model_dump_json() if slot else None) == snapshot, "the slot was changed"
            assert on_message(slot, message, now) == outcome, "not deterministic"

            messages += 1
            in_time = latest is not None and timedelta(0) <= now - latest.created_at < timedelta(minutes=10)
            valid = not ended and messages <= 3 and in_time
            assert (outcome.outcome == "released") == (valid and exact and token == latest.token), message
            assert (outcome.outcome == "cancelled") == (valid and message == "cancel"), message
            assert (reply(outcome) is None) == (outcome.outcome == "proceed")
            if outcome.outcome == "released":
                assert outcome.action.commands == latest.commands
                assert shown_commands(reply(outcome)) == [each.command for each in latest.commands]
            ended = ended or not in_time or messages >= 3 or outcome.outcome in ("released", "cancelled")
            assert (outcome.slot is None) == ended
            slot = outcome.slot
            seen[outcome.outcome] += 1

            if outcome.outcome == "proceed" and rng.random() < 0.6:
                commands = tuple(held(command) for command in rng.sample(COMMANDS, rng.randint(1, 5)))
                latest = pending(f"{next(tokens):04x}", commands, now)
                slot = offer(slot, latest)
                made.append(latest)
                messages, ended = 0, False
    assert set(seen) == {"released", "cancelled", "wrong_token", "nothing_to_confirm", "proceed"}
    assert min(seen.values()) >= 500, seen
