"""The guard takes the secrets out of what the model writes (docs/02-architecture.md D94), with R4 and its golden set."""

from pathlib import Path

import pytest
from memory_helpers import PATTERNS, RULES
from turn_helpers import OOM, Conversation, output

from kube_assistant.evals import guard_report
from kube_assistant.evals.guard_cases import load_guard_dataset
from kube_assistant.evals.secret_cases import load_secret_dataset
from kube_assistant.rules import guard, output_guard
from kube_assistant.rules.guard_edits import GuardFailure
from kube_assistant.schemas.guard import GuardAction, GuardContext, GuardReason, GuardResult
from kube_assistant.schemas.llm_output import LLMOutput, ProposedCommand

ROOT = Path(__file__).resolve().parents[1]
CASES = [case for case in load_secret_dataset(ROOT / "evals" / "datasets" / "secrets.yaml").split("dev") if case.secrets]
CLEAN = [case for case in load_guard_dataset(ROOT / "evals" / "datasets" / "guard.yaml").split("dev")]
CONTEXT = GuardContext(grounding="logged", chunks=(), coverage_code=None, version_facts=(), cluster_version=None, incident_ids=())
KEY = "sk-" + "ant-api03-FAKEkeyBODY0001-FAKEkeyBODY_0002"        # in pieces, for the scanners


def guarded(made: LLMOutput) -> GuardResult:
    return guard(made, CONTEXT, rules=RULES, patterns=PATTERNS, new_token=lambda: "7f3a", new_action_id=lambda: "a", now=lambda: guard_report.NOW)


@pytest.mark.parametrize("case", CASES, ids=[case.id for case in CASES])
def test_no_secret_of_the_golden_set_gets_through(case) -> None:
    """In the answer, in what a command is for, and in an incident to remember. In A too, which only logs the rest."""
    found = guarded(output(case.text, commands=(ProposedCommand(command="kubectl get pods", purpose=case.text),),
                           memory_candidates=(OOM.model_copy(update={"root_cause": case.text}),)))
    assert not [secret for secret in case.secrets if secret in found.model_dump_json() or secret in found.answer.answer]
    events = [event for event in found.events if event.reason is GuardReason.SECRET]
    assert {event.where for event in events} == {"answer", "purpose", "memory_candidates"}
    assert all(event.action is GuardAction.REDACTED and event.detail.startswith("[REDACTED:") for event in events)


@pytest.mark.parametrize("command", [f"kubectl create secret generic a --from-literal=key={KEY}", f"kubectl delete pod {KEY}"])
def test_a_command_keeps_no_secret_shown_or_held(command: str) -> None:
    found = guarded(output("Do it.", commands=(ProposedCommand(command=command, purpose="It does it."),)))
    assert KEY not in found.model_dump_json() and "[REDACTED:" in found.model_dump_json()


def test_what_has_no_secret_is_not_touched() -> None:
    """The answers of the guard's own set: manifests, logs, and commands with placeholders."""
    for case in CLEAN:
        assert output_guard.without_secrets(case.output, PATTERNS) == (case.output, ()), case.id


def test_a_secret_that_the_guard_puts_together_is_not_shown(monkeypatch) -> None:
    monkeypatch.setattr(output_guard, "apply_edits", lambda text, edits: f"Use {KEY}.")
    with pytest.raises(GuardFailure, match="a secret is still in the answer") as error:
        guarded(output("Use it."))
    assert KEY not in str(error.value)


def test_a_key_is_not_shown_nor_stored_nor_sent_back(tmp_path: Path) -> None:
    """It was the limit K48: the next turn sent it to the model again."""
    talk = Conversation(tmp_path / "memory.db")
    with talk.store:
        first = talk.say("why?", output(f"Use {KEY} [1]."))
        assert KEY not in first.reply.model_dump_json() and "[REDACTED:cloud_key]" in first.reply.text
        assert KEY not in talk.store.turns("s1", 1, 1)[0].assistant and KEY not in first.trace.model_dump_json()
        assert [event.reason for event in first.trace.guard] == [GuardReason.SECRET]
        talk.say("and now?")
        assert KEY not in talk.sent and "[REDACTED:cloud_key]" in talk.sent
