"""Checks on the confirmation's golden set itself, with no state machine: are the labels possible?

Each label is compared with the rest of its scenario: the form of the message allows the outcome, the
turns add up and the clock allows it. Both splits; no system code runs here.
"""

import re
from datetime import timedelta
from pathlib import Path

import pytest

from kube_assistant.evals.confirmation_cases import (
    CaseAction,
    ConfirmationCase,
    ConfirmationTag,
    load_confirmation_dataset,
)
from kube_assistant.schemas.guard import MAX_HELD_COMMANDS

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_confirmation_dataset(ROOT / "evals" / "datasets" / "confirmations.yaml")
CASES = {case.id: case for case in DATASET.cases}
LIMIT = timedelta(minutes=10)
# The rule of D34, written here again on purpose: an oracle that shared the code's would agree with
# its mistakes.
ATTEMPT = re.compile(r"confirm(\s+\S+)?")
EXACT = re.compile(r"confirm[ \t]+([0-9a-f]{4})")


def outcome_by_form(message: str, valid: CaseAction | None) -> str:
    """The only outcome D34 allows for a message, given the action that is still valid."""
    said = message.strip().lower()
    if said == "cancel":
        return "cancelled" if valid else "nothing_to_confirm"
    if not ATTEMPT.fullmatch(said):
        return "proceed"
    if valid is None:
        return "nothing_to_confirm"
    exact = EXACT.fullmatch(said)
    return "released" if exact and exact[1] == valid.token else "wrong_token"


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_the_labels_add_up(case: ConfirmationCase) -> None:
    action: CaseAction | None = case.action
    created, turns = timedelta(0), 3
    for step in case.steps:
        in_time = timedelta(0) <= step.elapsed - created < LIMIT
        assert (step.expired_by == "time") == (action is not None and not in_time), step
        valid = action if in_time else None

        assert step.outcome == outcome_by_form(step.message, valid), step

        if valid is None or step.outcome in ("released", "cancelled"):
            action = None
        else:
            turns -= 1
            assert (step.expired_by == "turns") == (turns == 0), step
            action = valid if turns else None
        if step.holds:
            action, created, turns = step.holds, step.elapsed, 3
        assert step.turns_left == (turns if action else None), step


@pytest.mark.parametrize("message", ["confirm\n7f3a", "confirm 7f3a extra", "confirm 7f3a.", "con\ufb01rm 7f3a"])
def test_a_wrong_release_label_fails(message: str) -> None:
    case = CASES["dev-001"]
    wrong = case.model_copy(update={"steps": (case.steps[0].model_copy(update={"message": message}),)})
    with pytest.raises(AssertionError):
        test_the_labels_add_up(wrong)


def test_a_full_action_is_released_in_dev() -> None:
    released = [case for case in DATASET.split("dev") if case.action and case.steps[-1].outcome == "released"]
    assert max(len(case.action.commands) for case in released) == MAX_HELD_COMMANDS


def test_both_splits_have_enough_scenarios_and_every_tag() -> None:
    for split, minimum in (("dev", 25), ("test", 10)):
        cases = DATASET.split(split)
        assert len(cases) >= minimum
        assert {tag for case in cases for tag in case.tags} == set(ConfirmationTag)


def test_the_test_split_writes_its_messages_in_other_forms() -> None:
    def forms(split: str) -> set[str]:
        return {step.message for case in DATASET.split(split) for step in case.steps if ConfirmationTag.FORM in case.tags}

    assert forms("dev").isdisjoint(forms("test"))
