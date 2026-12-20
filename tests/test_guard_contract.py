"""The contract with the LLM and the guard: what the types make impossible."""

from datetime import UTC, datetime
from typing import Any

import pytest
from pydantic import ValidationError

from kube_assistant.schemas.guard import (
    CONFIRMATION_TURNS,
    MAX_HELD_COMMANDS,
    GuardCheck,
    GuardContext,
    GuardedAnswer,
    GuardReason,
    HeldCommand,
    PendingAction,
    ShownCommand,
)
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.version_fact import VersionFact

OUTPUT: dict[str, Any] = {
    "answer": "Check the Pod [1].",
    "citations": ["pod-lifecycle:restart-policy:0"],
    "cited_urls": [],
    "commands": [{"command": "kubectl describe pod web", "purpose": "check the events"}],
    "coverage": "full",
    "memory_candidates": [
        {"kind": "profile", "key": "cluster_version", "value": "1.31"},
        {"kind": "incident", "service": "payments-api", "symptom": "CrashLoopBackOff", "root_cause": "OOM", "fix": None,
         "evidence": "Last State: Terminated, Reason: OOMKilled"},
    ],
    "incident_refs": ["inc_0042"],
}
STAGE = {"stage": "stable", "from_version": "1.27"}
FACT: dict[str, Any] = {
    "chunk_id": "a:b:0", "gate": None, "stages": [STAGE], "removed": False, "min_version": None,
    "cluster": "1.31", "docs_version": "1.38", "phase_at_cluster": STAGE, "relation": "ok",
}
CONTEXT: dict[str, Any] = {
    "grounding": "enforced", "chunks": [], "coverage_code": "some", "version_facts": [],
    "cluster_version": None, "incident_ids": [],
}


def _pending(count: int, token: str = "7f3a", turns_left: int = CONFIRMATION_TURNS) -> PendingAction:
    held = HeldCommand(command="kubectl delete pod web", purpose="", impact="delete Pod `web`")
    return PendingAction(
        action_id="a1", type="l2_command", commands=(held,) * count, token=token,
        created_at=datetime(2026, 1, 1, tzinfo=UTC), turns_left=turns_left,
    )


def _answer(**changes: Any) -> GuardedAnswer:
    empty = {
        "answer": "x", "citations": (), "commands": (), "notices": (), "pending_action": None,
        "coverage": "full", "incident_refs": (),
    }
    return GuardedAnswer(**{**empty, **changes})


def test_a_complete_output_is_read() -> None:
    assert LLMOutput.model_validate(OUTPUT).model_dump(mode="json") == OUTPUT


@pytest.mark.parametrize("field", OUTPUT)
def test_the_model_must_state_every_field(field: str) -> None:
    with pytest.raises(ValidationError, match=field):
        LLMOutput.model_validate({name: value for name, value in OUTPUT.items() if name != field})


def test_bad_content_reaches_the_guard_instead_of_losing_the_answer() -> None:
    LLMOutput.model_validate({**OUTPUT, "citations": ["not an id"], "incident_refs": ["?"]})


def test_every_object_of_the_json_schema_is_closed_and_complete() -> None:
    schema = LLMOutput.model_json_schema()
    for part in [schema, *schema["$defs"].values()]:
        assert part["additionalProperties"] is False and set(part["required"]) == set(part["properties"])
    assert set(schema["$defs"]["ProposedCommand"]["properties"]) == {"command", "purpose"}     # no level


@pytest.mark.parametrize("level", ["L2", "L3"])
def test_a_dangerous_command_can_not_be_a_shown_command(level: str) -> None:
    with pytest.raises(ValidationError):
        ShownCommand(command="kubectl delete pod web", purpose="", level=level)


def test_a_pending_action_has_a_valid_token_and_one_to_five_commands() -> None:
    _pending(MAX_HELD_COMMANDS)
    for count, token in [(0, "7f3a"), (MAX_HELD_COMMANDS + 1, "7f3a"), (1, "confirm"), (1, "7F3A")]:
        with pytest.raises(ValidationError):
            _pending(count, token)


def test_an_expired_action_is_not_stored() -> None:
    _pending(1, turns_left=1)                           # the last turn in which it can be confirmed
    for turns_left in (0, CONFIRMATION_TURNS + 1):
        with pytest.raises(ValidationError, match="turns_left"):
            _pending(1, turns_left=turns_left)


def test_a_pending_action_is_never_silent() -> None:
    notice = {"kind": "confirmation", "text": "..."}
    _answer(pending_action=_pending(1), notices=(notice,))
    for changes in ({"pending_action": _pending(1)}, {"notices": (notice,)}):
        with pytest.raises(ValidationError, match="go together"):
            _answer(**changes)


@pytest.mark.parametrize("change, reason", [
    ({"stages": []}, "needs a feature state"),
    ({"stages": [], "min_version": "1.30"}, "has a phase exactly when"),
    ({"cluster": None}, "without a cluster version"),
    ({"phase_at_cluster": {"stage": "beta", "from_version": "1.24"}}, "must be one of the stages"),
    ({"phase_at_cluster": "removed", "relation": "newer"}, "only a removed gate"),
], ids=["empty", "phase-without-state", "no-cluster", "phase", "removed"])
def test_an_inconsistent_version_fact_is_refused(change: dict, reason: str) -> None:
    VersionFact.model_validate(FACT)
    with pytest.raises(ValidationError, match=reason):
        VersionFact.model_validate({**FACT, **change})


@pytest.mark.parametrize("change, reason", [
    ({"grounding": "logged"}, "no retrieval"),
    ({"coverage_code": None}, "no retrieval"),
    ({"version_facts": [FACT]}, "retrieved chunk"),
], ids=["ablation-with-coverage", "coverage-missing", "fact-without-chunk"])
def test_an_impossible_turn_is_refused(change: dict, reason: str) -> None:
    GuardContext.model_validate(CONTEXT)
    with pytest.raises(ValidationError, match=reason):
        GuardContext.model_validate({**CONTEXT, **change})


def test_every_reason_belongs_to_a_check() -> None:
    assert {reason.check for reason in GuardReason} == set(GuardCheck)
