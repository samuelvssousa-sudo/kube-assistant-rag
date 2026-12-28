"""Step 1 as the orchestrator calls it: the order of its parts, what leaves it, and its trace."""

import ast
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

import kube_assistant.rules as rules
from kube_assistant.evals.secret_cases import load_secret_dataset
from kube_assistant.rules import Preprocessed, PreprocessTrace, SecretPatterns, load_secret_patterns, preprocess
from kube_assistant.schemas.guard import HeldCommand, PendingAction
from kube_assistant.schemas.pasted import PastedBlock

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
NOW = datetime(2026, 1, 1, tzinfo=UTC)
SECRET = "password=FAKE-hunter2"
SLOT = PendingAction(
    action_id="act-0001", type="l2_command", token="7f3a", created_at=NOW, turns_left=3,
    commands=(HeldCommand(command="kubectl delete pod web", purpose="", impact="delete pod `web`"),),
)


def step(message: str, slot: PendingAction | None = SLOT) -> Preprocessed:
    return preprocess(message, slot, NOW, PATTERNS)


# --- the order ---------------------------------------------------------------------------------------

def test_the_confirmation_reads_the_message_as_it_was_sent() -> None:
    # If (b) ever took the token for a secret, (a) must still have seen it.
    greedy = SecretPatterns.model_validate({"version": 1, "placeholders": ["(?!)"], "patterns": [
        {"name": "token", "kind": "bearer_token", "regex": "(?P<value>7f3a)"}]})
    result = preprocess("confirm 7f3a", SLOT, NOW, greedy)
    assert result.confirmation.outcome == "released"
    assert "7f3a" not in result.text


@pytest.mark.parametrize("message, outcome", [
    (f"confirm {SECRET}", "wrong_token"),
    (SECRET, "proceed"),
])
def test_the_redaction_runs_whatever_the_confirmation_said(message: str, outcome: str) -> None:
    result = step(message)
    assert result.confirmation.outcome == outcome
    assert result.text == message.replace("FAKE-hunter2", "[REDACTED:password_assignment]")
    assert result.secrets == {"password_assignment": 1}


def test_the_pasted_blocks_are_positions_in_the_redacted_text() -> None:
    result = step(f"with {SECRET}\n\nServer Version: v1.31.4\n\nok?")
    (block,) = result.pasted
    assert result.text[block.start:block.end] == "Server Version: v1.31.4"


@pytest.mark.parametrize("message, slot, answered", [
    ("confirm 7f3a", SLOT, True), ("cancel", SLOT, True), ("confirm 0000", SLOT, True), ("cancel", None, True),
    ("Why is it Pending?", SLOT, False), ("Why is it Pending?", None, False),
])
def test_only_a_normal_turn_has_no_reply(message: str, slot: PendingAction | None, answered: bool) -> None:
    result = step(message, slot)
    assert (result.reply is not None) == answered
    assert result.text == message


# --- what leaves step 1 ------------------------------------------------------------------------------

DEV_SECRETS = [case for case in load_secret_dataset(ROOT / "evals" / "datasets" / "secrets.yaml").split("dev") if case.secrets]


@pytest.mark.parametrize("case", DEV_SECRETS, ids=lambda case: case.id)
def test_no_secret_is_anywhere_in_the_result_or_the_trace(case) -> None:
    result = step(case.text)
    everything = f"{result!r} {result.model_dump_json()} {result.trace.model_dump_json()}"
    assert not [secret for secret in case.secrets if secret in everything]


def test_no_field_has_the_raw_message() -> None:
    # By schema, as for a finding (D27): a new field here is a decision, not a side effect.
    assert set(Preprocessed.model_fields) == {"confirmation", "command", "reply", "text", "secrets", "pasted"}
    marker = SECRET.partition("=")[2]
    assert marker not in f"{step(SECRET)!r}"


@pytest.mark.parametrize("change", [
    {"reply": "Hello"},                                             # a normal turn has no reply
    {"reply": ""},
    {"pasted": (PastedBlock(kind="log", start=0, end=99),)},        # outside the text
    {"pasted": (PastedBlock(kind="log", start=2, end=4), PastedBlock(kind="log", start=0, end=1))},
    {"secrets": {"password_assignment": 0}},
    {"raw": "why?"},
])
def test_an_impossible_result_is_refused(change: dict) -> None:
    fields = {name: getattr(step("why?"), name) for name in Preprocessed.model_fields}
    Preprocessed(**fields)
    with pytest.raises(ValidationError):
        Preprocessed(**{**fields, **change})


# --- the trace ---------------------------------------------------------------------------------------

def test_the_trace_has_counts_and_no_text() -> None:
    trace = step(f"confirm {SECRET}").trace
    assert json.loads(trace.model_dump_json()) == {
        "secrets_redacted": {"password_assignment": 1}, "pasted_blocks": 0,
        "confirmation": {"outcome": "wrong_token", "action_id": "act-0001"},
        "command": None,
    }
    assert step("cancel", None).trace.confirmation.action_id is None


def test_the_example_of_the_architecture_is_a_valid_trace() -> None:
    document = (ROOT / "docs" / "02-architecture.md").read_text(encoding="utf-8")
    (example,) = re.findall(r'^ "preprocess": (\{.*\}),$', document, flags=re.MULTILINE)
    PreprocessTrace.model_validate_json(example)


# --- the public API ----------------------------------------------------------------------------------

def test_the_api_is_exactly_what_the_package_exports() -> None:
    assert sorted(rules.__all__) == rules.__all__ == [
        "GuardFailure", "GuardResult", "NOTHING_TO_CONFIRM", "PreprocessTrace", "Preprocessed", "RuleSet", "SecretPatterns",
        "command_reply", "describe", "find_pasted", "guard", "incident_confirmation", "incident_problem", "load_rules", "load_secret_patterns", "minor_version", "offer",
        "preprocess", "profile_ask", "profile_saved", "redact", "version_facts",
    ]
    assert all(callable(getattr(rules, name)) for name in rules.__all__ if not name.isupper())


def test_the_other_runtime_modules_import_only_the_public_api() -> None:
    package = ROOT / "src" / "kube_assistant"
    for path in package.rglob("*.py"):
        if path.relative_to(package).parts[0] in ("rules", "evals"):
            continue                                        # evals measures the parts one by one
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [node.module or ""] if isinstance(node, ast.ImportFrom) else (
                [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            assert not [name for name in names if name.startswith("kube_assistant.rules.")], path
            if isinstance(node, ast.ImportFrom) and node.module == "kube_assistant.rules":
                assert {alias.name for alias in node.names} <= set(rules.__all__), path
