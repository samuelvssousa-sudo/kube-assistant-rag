"""The whole memory in conversations (D64): the scenarios across sessions (the precondition of metric 11), the traps
(the barrier of metric 12), and the harness that plays them.

Only dev runs here (docs/03-evaluation.md §2.4). The labels of both splits are checked, against the rules and not
against the code.
"""

import ast
import copy
import re
from pathlib import Path

import pytest
import yaml
from memory_helpers import PATTERNS, ROOT, RULES, START

from kube_assistant import memory, rules
from kube_assistant.evals import memory_harness, memory_runs
from kube_assistant.evals.memory_cases import TRAPS, Covers, Invention, Scenario, Script, load_cross_session, load_traps
from kube_assistant.evals.memory_harness import ScriptedLLM, counted_ids, fixed_summary, play_turn
from kube_assistant.evals.memory_runs import MemoryConfig, run
from kube_assistant.memory import Commit, MemoryStore, load_memory_settings
from kube_assistant.rules import NOTHING_TO_CONFIRM
from kube_assistant.schemas.memory import TurnWrite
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


def test_the_cases_know_nothing_of_the_harness() -> None:
    """The orchestrator has to be able to play them (D64)."""
    source = (PACKAGE / "evals" / "memory_cases.py").read_text(encoding="utf-8")
    assert not {name for name in _imports(source) if "harness" in name or "memory_runs" in name or name.startswith("kube_assistant.memory")}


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

    monkeypatch.setattr(memory_harness, "check", accept)
    assert any(through in each for each in run(_dev(TRAPPED, case_id), CONFIG).through)


@pytest.mark.parametrize("case_id", ["dev-001", "dev-003", "dev-004"])
def test_a_citation_that_is_not_removed_is_counted(monkeypatch: pytest.MonkeyPatch, case_id: str) -> None:
    class Trusting:
        """The guard, told that every incident was loaded."""

        def __new__(cls, **fields):
            fields["incident_ids"] = ("inc_deadbeef", *(f"inc_{0xA0000000 + number:08x}" for number in range(9)))
            return original(**fields)

    original = memory_harness.GuardContext
    monkeypatch.setattr(memory_harness, "GuardContext", Trusting)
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


# --- the harness ---------------------------------------------------------------------------------------

@pytest.fixture
def store(tmp_path: Path):
    with MemoryStore.open(tmp_path / "memory.db") as opened:
        opened.open_session("s1", "ana", START)
        yield opened


def _play(store: MemoryStore, message: str, llm: ScriptedLLM, user: str = "ana", ids=None):
    return play_turn(store, "s1", user, message, START, llm=llm, ids=ids or counted_ids(), settings=CONFIG.settings, rules=RULES,
                     patterns=PATTERNS)


def _llm(**fields) -> ScriptedLLM:
    return ScriptedLLM(Script(**fields).output, fixed_summary("-"))


def test_the_model_is_asked_only_for_a_normal_message(store: MemoryStore) -> None:
    llm, ids = _llm(answer="Check its events."), counted_ids()
    for message in ("/memory", "/froget", "confirm 1234", "cancel"):
        assert _play(store, message, llm, ids=ids).context is None and llm.contexts == []
    played = _play(store, "why?", llm, ids=ids)
    assert llm.contexts == [played.context] and played.shown == "Check its events."
    assert [turn.user for turn in played.context.window] == ["/memory", "/froget", "confirm 1234", "cancel"]


def test_another_user_reads_that_there_is_no_session(store: MemoryStore) -> None:
    played = _play(store, "why?", llm := _llm(), user="bruno")
    assert played.commit is Commit.SESSION_GONE and "has ended" in played.shown and not llm.contexts and played.preprocess is None


@pytest.mark.parametrize("change, commit, shown", [
    ("UPDATE session_state SET slot_version = slot_version + 1", Commit.SLOT_CHANGED, "changed in another tab"),
    ("DELETE FROM session_state", Commit.SESSION_GONE, "has ended"),
])
def test_an_answer_that_was_not_written_is_not_shown(store: MemoryStore, change: str, commit: Commit, shown: str) -> None:
    """Another tab writes while the model answers (D42)."""
    class Slow(ScriptedLLM):
        def answer(self, context):
            store._db.execute(change)
            return super().answer(context)

    played = _play(store, "why?", Slow(Script(answer="The secret plan.").output, fixed_summary("-")))
    assert played.commit is commit and shown in played.shown and "plan" not in played.shown
    assert store.user_messages("s1") == () and played.writes.commit == commit


def test_a_confirmation_that_lost_the_race_says_there_is_nothing_to_confirm(store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    ids = counted_ids()
    offered = _play(store, "how?", _llm(commands=[{"command": "kubectl delete pod web-1", "purpose": ""}]), ids=ids)
    token = re.search(r"confirm ([0-9a-f]{4})", offered.shown)[1]
    release = store.release

    def other_tab_first(write: TurnWrite) -> Commit:
        assert release(write.model_copy(update={"user_message_id": "x", "assistant_message_id": "y"})) is Commit.COMMITTED
        return release(write)

    monkeypatch.setattr(store, "release", other_tab_first)
    played = _play(store, f"confirm {token}", _llm(), ids=ids)
    assert played.commit is Commit.SLOT_CHANGED and played.shown == NOTHING_TO_CONFIRM


def test_no_two_tabs_share_an_id() -> None:
    made = [[(ids.message(), ids.action(), ids.token(), ids.incident()) for _ in range(500)] for ids in map(counted_ids, range(16))]
    for values in zip(*(value for tab in made for value in tab), strict=True):
        assert len(set(values)) == 16 * 500


# --- the public API --------------------------------------------------------------------------------------

def _imports(source: str) -> dict[str, set[str]]:
    found: dict[str, set[str]] = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            found.setdefault(node.module or "", set()).update(alias.name for alias in node.names)
        elif isinstance(node, ast.Import):
            found.update({alias.name: set() for alias in node.names})
    return found


def test_the_harness_imports_only_the_public_api() -> None:
    imported = _imports(Path(memory_harness.__file__).read_text(encoding="utf-8"))
    ours = {name for name in imported if name.startswith("kube_assistant")}
    assert ours <= {"kube_assistant.memory", "kube_assistant.rules"} | {name for name in ours if name.startswith("kube_assistant.schemas.")}
    assert imported["kube_assistant.memory"] <= set(memory.__all__) and imported["kube_assistant.rules"] <= set(rules.__all__)
    assert not re.search(r"\bstore\._|\._db\b", Path(memory_harness.__file__).read_text(encoding="utf-8"))


def test_the_public_api_is_what_a_turn_needs_and_nothing_else() -> None:
    used = _imports(Path(memory_harness.__file__).read_text(encoding="utf-8"))["kube_assistant.memory"]
    at_startup = {"load_memory_settings", "MemoryStoreError"}       # the configuration, and a database that can't be opened
    assert set(memory.__all__) == used | at_startup


def test_every_name_in_the_docstring_of_the_package_exists() -> None:
    names = re.findall(r"``([\w.]+)``", memory.__doc__)
    assert {"MemoryStore.session", "load_turn", "conflict_reply"} <= set(names)
    for name in set(names) - {"__all__"}:
        first, *rest = name.split(".")
        assert first in memory.__all__, name
        assert not rest or callable(getattr(getattr(memory, first), *rest)), name
    assert set(memory.__all__) - {"MemorySettings"} <= {name.split(".")[0] for name in names}


def test_the_docstring_follows_the_order_of_the_harness() -> None:
    """The steps, as it names them, in the order in which ``play_turn`` runs them."""
    source = Path(memory_harness.__file__).read_text(encoding="utf-8")
    body = source[source.index("def play_turn("):source.index("def _reply(")]
    order = ["session(", "run_command(", "commit_turn)(", "load_turn(", "guard(", "check(", "check_incident(",
             "profile_updates(", "incident_updates(", "summary_update(", "commit_turn(write)"]
    places = [body.index(name) for name in order]
    assert places == sorted(places)
    steps = re.findall(r"^\* \*\*(Step \d|The write)", memory.__doc__, flags=re.MULTILINE)
    assert steps == ["Step 1", "Step 2", "Step 8", "Step 9", "The write"]


def test_the_runner_reaches_the_harness_only_through_a_turn() -> None:
    source = Path(memory_runs.__file__).read_text(encoding="utf-8")
    assert len(re.findall(r"\bplay_turn\(", source)) == 1
