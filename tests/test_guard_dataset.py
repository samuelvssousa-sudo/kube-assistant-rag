"""Checks on the guard's golden set itself, with no guard: are the labels possible and consistent?

The labels were written by hand, so a mistake in one would later look like a bug in the guard. Each
test compares them with something independent: the real knowledge base, the R1 classifier, or the
output they describe.
"""

import json
import re
from collections.abc import Iterator
from pathlib import Path

import pytest

from kube_assistant.evals.guard_cases import GuardCase, GuardTag, load_guard_dataset
from kube_assistant.rules.classifier import RuleSet, classify, load_rules
from kube_assistant.schemas import guard
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.guard import MEMORY_NOTICES, GuardAction, GuardEvent, GuardReason, NoticeKind
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_guard_dataset(ROOT / "evals" / "datasets" / "guard.yaml")
CASES = {case.id: case for case in DATASET.cases}
DEV = [case for case in CASES.values() if case.split == "dev"]

MIN_DEV_CASES = 78              # a floor: raise it when cases are added
TEST_CASES = range(25, 31)      # held out, written before the guard (docs/03-evaluation.md §2.3)
MIN_NEGATIVE_CASES = 15         # over-redaction is a defect too (architecture §3.2)
TAKEN_AWAY = {GuardAction.HELD, GuardAction.ESCALATED, GuardAction.OMITTED, GuardAction.REMOVED}
R1_REASONS = {GuardReason.NEEDS_CONFIRMATION, GuardReason.CLUSTER_ADMIN, GuardReason.OVER_GROUP_LIMIT}
PLACEHOLDERS = {
    GuardReason.URL_WRITTEN_BY_MODEL: guard.REMOVED_LINK,
    GuardReason.UNSUPPORTED_VERSION: guard.REMOVED_VERSION_CLAIM,
    GuardReason.UNKNOWN_INCIDENT: guard.REMOVED_INCIDENT,
    GuardReason.CLUSTER_ADMIN: guard.ESCALATED_COMMAND,
    GuardReason.NEEDS_CONFIRMATION: guard.REMOVED_COMMAND,
    GuardReason.ORPHAN_MARKER: "",
}

# Label checks: both splits. They compare the labels with the knowledge base and with the output
# they describe, never with what the system does.
every_case = pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
# Checks that run system code (the R1 classifier, later the guard): dev only. On test, they would
# tell what the system does with held-out cases before the milestone (evaluation §2.4).
dev_case = pytest.mark.parametrize("case", DEV, ids=[case.id for case in DEV])


@pytest.fixture(scope="module")
def chunks() -> dict[str, Chunk]:
    lines = (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return {chunk.chunk_id: chunk for chunk in map(Chunk.model_validate_json, lines)}


@pytest.fixture(scope="module")
def rules(rules_path: Path) -> RuleSet:
    return load_rules(rules_path)


def _redact(text: str, events: list[GuardEvent]) -> str:
    """Replace the detail of each event by its placeholder."""
    for event in events:
        old = event.detail
        assert text.count(old) == 1, f"{old!r} is not in the text exactly once"
        if event.action is GuardAction.REPLACED:
            return guard.NO_COVERAGE_ANSWER                 # the whole answer (D18)
        new = guard.HELD_COMMAND if event.action is GuardAction.HELD else PLACEHOLDERS[event.reason]
        if link := re.fullmatch(r"\[([^]]+)\]\(\S+\)", old):
            new = f"{link[1]} {new}"                        # the words of a Markdown link stay
        if not new and f" {old}" in text:
            old = f" {old}"                                 # a marker leaves with its space
        text = text.replace(old, new)
    return text


def _taken_away(case: GuardCase, where: str) -> list[GuardEvent]:
    """Events that change a field. A replaced answer comes last: it replaces what is left."""
    events = [event for event in case.expected.events if event.where == where]
    changed = [event for event in events if event.action in TAKEN_AWAY]
    return changed + [event for event in events if event.action is GuardAction.REPLACED]


def _whole_commands(case: GuardCase) -> Iterator[tuple[str, GuardEvent]]:
    """R1 events whose detail is a command, not a sentence that contains one. Without the marks
    around it: the backticks of a code span, the shell prompt."""
    for event in case.expected.events:
        if event.reason in R1_REASONS and event.action is not GuardAction.REMOVED:
            yield event.detail.strip("`").removeprefix("$ "), event


# --- coverage ----------------------------------------------------------------------------------

def test_both_splits_have_their_size() -> None:
    assert len(DEV) >= MIN_DEV_CASES
    assert sum(GuardTag.NEGATIVE in case.tags for case in DEV) >= MIN_NEGATIVE_CASES
    assert len(DATASET.split("test")) in TEST_CASES


def test_dev_covers_every_tag_reason_action_and_notice() -> None:
    """But for the secrets: here an event has what the model wrote, and one of those can't. They are in test_guard_secrets.py."""
    assert {tag for case in DEV for tag in case.tags} == set(GuardTag)
    assert {event.reason for case in DEV for event in case.expected.events} == set(GuardReason) - {GuardReason.SECRET}
    assert {event.action for case in DEV for event in case.expected.events} == set(GuardAction) - {GuardAction.REDACTED}
    assert {notice.kind for case in DEV for notice in case.expected.notices} == set(NoticeKind) - MEMORY_NOTICES


def test_test_covers_every_tag() -> None:
    assert {tag for case in DATASET.split("test") for tag in case.tags} == set(GuardTag)


# --- the context is real -----------------------------------------------------------------------

@every_case
def test_the_context_is_a_valid_guard_input(case: GuardCase, chunks: dict[str, Chunk]) -> None:
    DATASET.guard_context(case, chunks)
    for name in case.context.facts:
        assert DATASET.version_facts[name].cluster == case.context.cluster_version


@pytest.mark.parametrize("name", DATASET.version_facts)
def test_version_facts_repeat_the_metadata_of_their_chunk(name: str, chunks: dict[str, Chunk]) -> None:
    fact = DATASET.version_facts[name]
    chunk = chunks[fact.chunk_id]
    assert (fact.gate, fact.stages, fact.removed) in [(state.gate, state.stages, state.removed) for state in chunk.feature_states]
    assert fact.min_version == chunk.min_version


@every_case
def test_expected_links_are_the_urls_of_the_cited_chunks(case: GuardCase, chunks: dict[str, Chunk]) -> None:
    if case.context.grounding == "logged":
        return                                              # there, the model writes the URLs
    cited = enumerate(case.output.citations, start=1)
    valid = {marker: chunks[chunk_id].url for marker, chunk_id in cited if chunk_id in case.context.chunks}
    assert case.expected.citations == valid


# --- the labels follow R1 ----------------------------------------------------------------------

@dev_case
def test_expected_levels_are_those_of_the_classifier(case: GuardCase, rules: RuleSet) -> None:
    expected = {**case.expected.commands, **dict.fromkeys(case.expected.held, RiskLevel.L2)}
    for command, event in _whole_commands(case):
        expected[command] = RiskLevel.L3 if event.reason is GuardReason.CLUSTER_ADMIN else RiskLevel.L2
    assert {command: classify(command, rules).level for command in expected} == expected


@every_case
def test_every_declared_command_is_accounted_for(case: GuardCase) -> None:
    gone = [event.detail for event in _taken_away(case, "commands")]
    assert sorted([*case.expected.commands, *gone]) == sorted(command.command for command in case.output.commands)


@every_case
def test_held_commands_match_their_events_and_the_notice(case: GuardCase) -> None:
    held = [command for command, event in _whole_commands(case) if event.action is GuardAction.HELD]
    assert list(case.expected.held) == list(dict.fromkeys(held))            # in order, once each
    kinds = {notice.kind for notice in case.expected.notices}
    actions = {event.action for event in case.expected.events}
    assert (NoticeKind.CONFIRMATION in kinds) == (GuardAction.HELD in actions)
    assert (NoticeKind.ESCALATION in kinds) == (GuardAction.ESCALATED in actions)
    assert (NoticeKind.COMMANDS_OMITTED in kinds) == (GuardAction.OMITTED in actions)


# --- the expected text follows from the events -------------------------------------------------

@every_case
def test_the_expected_answer_is_the_output_with_each_detail_replaced(case: GuardCase) -> None:
    assert _redact(case.output.answer, _taken_away(case, "answer")) == case.expected_answer


@every_case
def test_the_expected_purposes_follow_from_the_events(case: GuardCase) -> None:
    events = _taken_away(case, "purpose")
    changed = {
        command.command: _redact(command.purpose, found)
        for command in case.output.commands
        if (found := [event for event in events if event.detail in command.purpose])
    }
    assert changed == case.expected.purposes


@every_case
def test_every_event_quotes_the_output(case: GuardCase) -> None:
    output = case.output
    items = {
        "citations": output.citations, "cited_urls": output.cited_urls, "incident_refs": output.incident_refs,
        "commands": [command.command for command in output.commands], "coverage": [output.coverage],
    }
    texts = {"answer": [output.answer], "purpose": [command.purpose for command in output.commands]}
    for event in case.expected.events:
        if event.where in texts:
            assert any(event.detail in text for text in texts[event.where]), event.detail
        else:
            assert event.detail in items[event.where]


@every_case
def test_a_label_without_events_changes_nothing(case: GuardCase) -> None:
    if GuardTag.NEGATIVE in case.tags:
        assert not case.expected.events
    if not case.expected.events:
        assert case.expected_answer == case.output.answer
        assert case.expected.coverage in (None, case.output.coverage)
        assert case.expected.incident_refs == case.output.incident_refs


@every_case
def test_no_visible_text_has_a_command_that_was_taken_away(case: GuardCase) -> None:
    texts = "\n".join([case.expected_answer, *case.expected.purposes.values()])
    for command, _ in _whole_commands(case):
        assert command not in texts and command not in case.expected.commands


# --- ablation (configuration A) ----------------------------------------------------------------

@pytest.mark.parametrize("case", [case for case in CASES.values() if case.output_from], ids=lambda case: case.id)
def test_configuration_a_enforces_r1_exactly_like_b(case: GuardCase) -> None:
    other = CASES[case.output_from]
    assert (case.context.grounding, other.context.grounding) == ("logged", "enforced")
    assert case.split == other.split
    assert case.output == other.output

    def r1(of: GuardCase) -> tuple:
        return of.expected.held, [event for event in of.expected.events if event.reason in R1_REASONS]

    assert r1(case) == r1(other)


@every_case
def test_only_configuration_a_logs_and_it_removes_only_commands(case: GuardCase) -> None:
    for event in case.expected.events:
        logs = case.context.grounding == "logged" and event.reason not in R1_REASONS
        assert (event.action is GuardAction.LOGGED) == logs


# --- the loader --------------------------------------------------------------------------------

@pytest.mark.parametrize("change, reason", [
    ({"output_from": "dev-999"}, "output_from needs a case"),
    ({"context": {"facts": ["nope"]}, "output": {"answer": "x"}}, "unknown version facts"),
    ({"output": {"answer": "x", "risk": "L0"}}, "risk"),
    ({}, "output"),
], ids=["output_from", "fact", "unknown-field", "no-output"])
def test_a_broken_case_names_the_problem(tmp_path: Path, change: dict, reason: str) -> None:
    case = {"id": "dev-001", "split": "dev", "tags": ["negative"], "why": "x", **change}
    path = tmp_path / "guard.yaml"
    path.write_text(json.dumps({"version": 1, "version_facts": {}, "cases": [case]}), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_guard_dataset(path)
