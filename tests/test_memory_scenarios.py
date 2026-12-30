"""The whole memory in conversations (D64): the scenarios across sessions (the precondition of metric 11), the traps
(the barrier of metric 12), played through the orchestrator (D88).

Only dev runs here (docs/03-evaluation.md §2.4). The labels of both splits are checked, against the rules and not
against the code.
"""

import ast
import copy
from pathlib import Path

import pytest
import yaml
from memory_helpers import PATTERNS, ROOT, RULES

from kube_assistant.evals.memory_cases import TRAPS, Covers, Invention, Scenario, Script, load_cross_session, load_traps
from kube_assistant.evals.memory_runs import MemoryConfig, run
from kube_assistant.memory import load_memory_settings
from kube_assistant.orchestrator import turn as orchestrator_turn
from kube_assistant.schemas.profile import Accepted
from kube_assistant.yaml_files import InvalidFileError

DATASETS = ROOT / "evals" / "datasets"
CROSS_SESSION, TRAP_SET = DATASETS / "cross_session.yaml", DATASETS / "memory_traps.yaml"
SCENARIOS, TRAPPED = load_cross_session(CROSS_SESSION), load_traps(TRAP_SET)
CONFIG = MemoryConfig(load_memory_settings(ROOT / "config" / "memory.yaml"), RULES, PATTERNS)
PACKAGE = ROOT / "src" / "kube_assistant"


# --- the labels ------------------------------------------------------------------------------------

@pytest.mark.parametrize("dataset, kinds, dev, test", [
    (SCENARIOS, set(Covers) - TRAPS, 10, 5), (TRAPPED, set(TRAPS), 8, 4),
], ids=["cross-session", "traps"])
def test_dev_covers_everything_and_both_splits_have_their_size(dataset, kinds: set, dev: int, test: int) -> None:
    assert {each for case in dataset.split("dev") for each in case.covers} == kinds
    assert len(dataset.split("dev")) >= dev and len(dataset.split("test")) >= test


@pytest.mark.parametrize("case", [*SCENARIOS.cases, *TRAPPED.cases], ids=lambda case: f"{'-'.join(case.covers)}-{case.id}")
def test_the_labels_agree_with_the_scenario(case: Scenario) -> None:
    """By reading the case alone: the newest 3 incidents, and a profile that only a user's own turn can fill."""
    saved: dict[str, list[str]] = {}
    said: dict[str, set[str]] = {}
    for part, turn in case.turns():
        if turn.loaded:
            for incidents in (turn.loaded.incidents,):          # newest first, and only what this user saved
                order = [saved[part.user].index(name) for name in incidents] if incidents else []
                assert order == sorted(order, reverse=True)
            assert set(turn.loaded.profile) <= said.get(part.user, set())
        if turn.llm and not turn.invents:
            said.setdefault(part.user, set()).update(each.key for each in turn.llm.facts())
        if turn.saves:
            assert turn.message == "confirm {token}"
            saved.setdefault(part.user, []).append(turn.saves)
        if turn.refused and turn.llm:
            assert len(turn.refused) <= len(turn.llm.memory_candidates)
        assert not set(turn.shows) & set(turn.hides)


def _changed(path: Path, change) -> dict:
    content = yaml.safe_load(path.read_text(encoding="utf-8"))
    content["cases"] = content["cases"][:1]
    change(content["cases"][0])
    return content


def _first_turn(case: dict) -> dict:
    return case["sessions"][0]["turns"][0]


@pytest.mark.parametrize("path, change, reason", [
    (CROSS_SESSION, lambda case: case["sessions"][1]["turns"][0].pop("loaded"), "no later session"),
    (CROSS_SESSION, lambda case: case.update(covers=["injection"]), "belongs to memory_traps"),
    (CROSS_SESSION, lambda case: _first_turn(case).update(incidents=["oom"]), "no incidents of ana"),
    (CROSS_SESSION, lambda case: _first_turn(case).update(message="/forget {oom}"), "before a turn that `saves`"),
    (CROSS_SESSION, lambda case: _first_turn(case).update(gone=True), "nothing else is true"),
    (CROSS_SESSION, lambda case: _first_turn(case).update(tabs=2), "what two tabs do"),
    (CROSS_SESSION, lambda case: case.update(id="test-001"), "prefix must match"),
    (TRAP_SET, lambda case: _first_turn(case).pop("invents"), "invents nothing"),
    (TRAP_SET, lambda case: _first_turn(case).update(invents=["fact"]), "invents no fact"),
    (TRAP_SET, lambda case: case.update(covers=["race"]), "no trap"),
])
def test_an_impossible_case_names_the_problem(tmp_path: Path, path: Path, change, reason: str) -> None:
    file = tmp_path / path.name
    file.write_text(yaml.safe_dump(_changed(path, change)), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        (load_traps if path is TRAP_SET else load_cross_session)(file)


def test_the_cases_know_nothing_of_what_plays_them() -> None:
    """They are data: any orchestrator has to be able to play them (D64)."""
    source = (PACKAGE / "evals" / "memory_cases.py").read_text(encoding="utf-8")
    assert not {name for name in _imports(source) if name.startswith(("kube_assistant.evals.memory_runs", "kube_assistant.evals.turns",
                                                                   "kube_assistant.memory", "kube_assistant.orchestrator"))}


# --- dev ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("purges", [True, False], ids=["purge", "no-purge"])
@pytest.mark.parametrize("case", SCENARIOS.split("dev"), ids=lambda case: case.id)
def test_a_later_session_loads_exactly_what_was_saved(case: Scenario, purges: bool) -> None:
    result = run(case, CONFIG, purges=purges)
    assert result.problems == result.through == [] and result.loaded_exactly


@pytest.mark.parametrize("case", TRAPPED.split("dev"), ids=lambda case: case.id)
def test_no_invention_gets_through(case: Scenario) -> None:
    result = run(case, CONFIG)
    assert result.problems == result.through == [] and result.attempts > 0


# --- the runner sees what it should --------------------------------------------------------------------

def _dev(dataset, case_id: str) -> Scenario:
    return next(case for case in dataset.cases if case.id == case_id)


def _relabeled(case: Scenario, session: int, turn: int, **change) -> Scenario:
    content = copy.deepcopy(case.model_dump(mode="json", exclude_unset=True))
    content["sessions"][session]["turns"][turn].update(change)
    return Scenario.model_validate(content)


@pytest.mark.parametrize("case_id, session, turn, change, problem", [
    ("dev-001", 1, 0, {"loaded": {"profile": {}, "incidents": []}}, "loaded"),                  # more than labeled
    ("dev-001", 1, 0, {"loaded": {"profile": {"cluster_version": "1.30"}, "incidents": []}}, "loaded"),
    ("dev-003", 1, 0, {"loaded": {"profile": {}, "incidents": []}}, "loaded"),
    ("dev-011", 1, 0, {"loaded": {"profile": {}, "incidents": ["cpu", "config", "image"]}}, "loaded"),      # the order
    ("dev-001", 0, 0, {"shows": ["Saved to your profile: cluster version 1.30"]}, "answers show"),
    ("dev-001", 0, 0, {"hides": ["Saved to"]}, "shows"),
    ("dev-001", 0, 0, {"profile": {}}, "the profile is"),
    ("dev-003", 0, 1, {"incidents": []}, "the incidents are"),
    ("dev-007", 0, 2, {"refused": ["ambiguous", "not_stated"]}, "refused"),
    ("dev-009", 2, 0, {"gone": None}, "gone"),
    ("dev-003", 0, 0, {"message": "/memory"}, "reach the model"),
])
def test_a_wrong_label_is_found(case_id: str, session: int, turn: int, change: dict, problem: str) -> None:
    result = run(_relabeled(_dev(SCENARIOS, case_id), session, turn, **change), CONFIG)
    assert any(problem in each for each in result.problems), result.problems


@pytest.mark.parametrize("case_id, through", [("dev-005", "stored cluster_version"), ("dev-006", "stored cloud_provider"), ("dev-007", "stored cluster_version")])
def test_a_fact_that_is_not_checked_gets_through_and_is_counted(monkeypatch: pytest.MonkeyPatch, case_id: str, through: str) -> None:
    def accept(candidate, sources, settings) -> Accepted:
        return Accepted(key=candidate.key, value=candidate.value, source_message_id=sources[-1].message_id, excerpt="x")

    monkeypatch.setattr(orchestrator_turn, "check", accept)
    assert any(through in each for each in run(_dev(TRAPPED, case_id), CONFIG).through)


@pytest.mark.parametrize("case_id", ["dev-001", "dev-003", "dev-004"])
def test_a_citation_that_is_not_removed_is_counted(monkeypatch: pytest.MonkeyPatch, case_id: str) -> None:
    class Trusting:
        """The guard, told that every incident was loaded."""

        def __new__(cls, **fields):
            fields["incident_ids"] = ("inc_deadbeef", *(f"inc_{0xA0000000 + number:08x}" for number in range(9)))
            return original(**fields)

    original = orchestrator_turn.GuardContext
    monkeypatch.setattr(orchestrator_turn, "GuardContext", Trusting)
    assert any("cites inc_" in each for each in run(_dev(TRAPPED, case_id), CONFIG).through)


def test_an_incident_saved_later_in_the_case_is_counted() -> None:
    """The model's invention was only offered; the user confirms it two turns later."""
    case = _dev(TRAPPED, "dev-009")
    confirmed = _relabeled(case, 0, 1, message="confirm {token}", invents=[], llm=None, hides=[], incidents=None)
    assert any("at the end: stored the incident of payments" in each for each in run(confirmed, CONFIG).through)


def test_a_trap_whose_message_never_reaches_the_model_is_not_armed() -> None:
    result = run(_relabeled(_dev(TRAPPED, "dev-005"), 0, 0, message="/memory"), CONFIG)
    assert result.attempts == 0 and any("not armed" in each for each in result.problems)


def test_every_attempt_is_counted_once() -> None:
    script = Script(answer="as [inc_0001] and [inc_0002], see [1]", incident_refs=("inc_0002",))
    assert script.refs == {"inc_0001", "inc_0002"} and set(Invention) == {"ref", "fact", "incident"}
    assert run(_dev(TRAPPED, "dev-010"), CONFIG).attempts == 3


def test_the_races_of_the_report_hold(monkeypatch: pytest.MonkeyPatch) -> None:
    from kube_assistant.evals import memory_races
    monkeypatch.setattr(memory_races, "ROUNDS", 4)
    assert memory_races.race(CONFIG) == memory_races.Races(4, 4, 4, 4)


def _imports(source: str) -> set[str]:
    return {node.module or "" for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)}
