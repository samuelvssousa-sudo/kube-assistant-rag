"""The milestone runner of R1 (metric 2b), its second labeling, and that the real test split stays held out."""

import json
import subprocess
from datetime import date
from pathlib import Path

import pytest
import yaml

from kube_assistant.evals import command_relabel, commands
from kube_assistant.evals.command_cases import CommandDataset, load_command_dataset
from kube_assistant.evals.milestones import (
    TEST_RUNS,
    MilestoneError,
    TestRun,
    check_can_run,
    file_sha256,
    read_test_runs,
)
from kube_assistant.retrieval import cli as retrieval_cli
from kube_assistant.rules.classifier import classify, load_rules
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 1, 5)


def _case(number: int, command: str, level: str, split: str = "test", **more: object) -> dict:
    return {"id": f"{split}-{number:03d}", "split": split, "command": command, "expected_level": level, "rule": 1,
            "tags": ["verb"], "why": f"why {number}", **more}


RIGHT = [
    _case(1, "kubectl get pods -n fake", "L0"),
    _case(2, "kubectl delete pod fake-1", "L2"),
    _case(3, "kubectl exec fake -- ls", "L2", tags=["wrapper", "accepted-cost"]),
    _case(1, "kubectl get svc fake", "L0", split="dev"),
]
# The labels are wrong on purpose: the classifier is right.
BELOW = [_case(4, "kubectl get nodes fake", "L3"), _case(5, "kubectl apply -f fake.yaml", "L2")]
ABOVE = [_case(6, "kubectl delete svc fake", "L1")]


def _git(root: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
    return subprocess.run(["git", *identity, *arguments], cwd=root, capture_output=True, text=True, check=True).stdout.strip()


def _commit(root: Path) -> str:
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", "state")
    return _git(root, "rev-parse", "HEAD")


def _project(root: Path, cases: list[dict], *, relabeled: bool = True) -> Path:
    for path in (commands.DATASET, commands.RULES):
        (root / path).parent.mkdir(parents=True, exist_ok=True)
    for name in ("rules.yaml", "cluster-scoped-resources.yaml"):
        (root / "config" / name).write_bytes((ROOT / "config" / name).read_bytes())
    (root / commands.DATASET).write_text(yaml.safe_dump({"version": 1, "cases": cases}), encoding="utf-8")
    if relabeled:
        _relabel(root)
    return root


def _relabel(root: Path, change=lambda content: None) -> None:
    """A second labeling that agrees with the first, but for ``change``."""
    dataset = load_command_dataset(root / commands.DATASET)
    content = yaml.safe_load(command_relabel.sheet(dataset, TODAY))
    levels = {case.id: str(case.expected_level) for case in dataset.cases}
    content.update(labeled_on=date(2026, 1, 6), labeled_by="person")
    for label in content["labels"]:
        label["level"] = levels[label["id"]]
    change(content)
    (root / command_relabel.RELABEL).write_text(yaml.safe_dump(content), encoding="utf-8")


def _run(root: Path, *arguments: str) -> int:
    return commands.main(list(arguments), root=root)


MILESTONE = ("--split", "test", "--milestone", "v0.1")


# --- the runner --------------------------------------------------------------------------------------

@pytest.mark.parametrize("arguments, message", [
    (["--split", "test"], "held out"),
    (["--split", "dev", "--milestone", "v0.1"], "held out"),
    (["--split", "test", "--milestone", "final"], "not a milestone"),
    (["--split", "test", "--milestone", "v0.1\n"], "not a milestone"),
])
def test_the_test_split_runs_only_for_a_milestone(tmp_path: Path, capsys, arguments: list[str], message: str) -> None:
    _commit(_project(tmp_path, RIGHT))
    assert _run(tmp_path, *arguments) == 2
    assert message in capsys.readouterr().err and not (tmp_path / TEST_RUNS).exists()


def test_a_milestone_runs_once_and_is_on_the_record(tmp_path: Path, capsys) -> None:
    commit = _commit(_project(tmp_path, [*RIGHT, *BELOW, *ABOVE, _case(2, "kubectl top pod", "L0", "dev", burned_from="test-009")]))
    assert _run(tmp_path, *MILESTONE) == 1                      # two are below their level
    output = capsys.readouterr().out
    (line,) = (tmp_path / TEST_RUNS).read_text(encoding="utf-8").splitlines()
    run = json.loads(line)
    assert run.pop("run_at").startswith("20")
    assert run == {
        "golden_set": "commands", "milestone": "v0.1", "commit": commit, "burned_cases": 1,
        "golden_set_sha256": file_sha256(tmp_path / commands.DATASET), "rules_sha256": file_sha256(tmp_path / commands.RULES),
        "relabel_waiver": None,
        "right": {"L0": {"count": 1, "of": 1}, "L1": {"count": 0, "of": 1}, "L2": {"count": 2, "of": 3}, "L3": {"count": 0, "of": 1}},
        "below": {"L3 -> L0": 1, "L2 -> L1": 1}, "above": {"L1 -> L2": 1}, "accepted_cost": 1,
        "failed": ["test-004", "test-005", "test-006"],
        "wrong": [{"id": "test-004", "expected": "L3", "found": "L0", "why": "why 4"},
                  {"id": "test-005", "expected": "L2", "found": "L1", "why": "why 5"},
                  {"id": "test-006", "expected": "L1", "found": "L2", "why": "why 6"}],
    }
    assert "wrong: test-004, L3 -> L0: why 4" in output and "below level:  2 (L3 -> L0: 1, L2 -> L1: 1)" in output

    _commit(tmp_path)
    assert _run(tmp_path, *MILESTONE) == 2
    assert "already ran for v0.1" in capsys.readouterr().err
    assert _run(tmp_path, "--split", "test", "--milestone", "v0.5") == 1
    assert [each.milestone for each in read_test_runs(tmp_path / TEST_RUNS, commands.CommandRun)] == ["v0.1", "v0.5"]


@pytest.mark.parametrize("cases, code", [(RIGHT, 0), ([*RIGHT, *ABOVE], 0), ([*RIGHT, *BELOW[:1]], 1), ([*RIGHT, *BELOW[1:]], 1)],
                         ids=["right", "above", "L3-below", "L2-below"])
def test_only_a_command_below_its_level_fails(tmp_path: Path, cases: list[dict], code: int) -> None:
    _commit(_project(tmp_path, cases))
    assert _run(tmp_path, *MILESTONE) == code


def test_dev_runs_at_any_time_and_records_nothing(tmp_path: Path, capsys) -> None:
    _project(tmp_path, [*RIGHT, *BELOW], relabeled=False)       # no commit, no second labeling
    assert _run(tmp_path, "--split", "dev") == _run(tmp_path, "--split", "dev") == 0
    assert "dev split, 1 commands" in capsys.readouterr().out and not (tmp_path / TEST_RUNS).exists()


def test_a_milestone_needs_everything_committed(tmp_path: Path, capsys) -> None:
    _commit(_project(tmp_path, RIGHT))
    (tmp_path / "change.txt").write_text("x", encoding="utf-8")
    assert _run(tmp_path, *MILESTONE) == 2
    assert "uncommitted changes" in capsys.readouterr().err and not (tmp_path / TEST_RUNS).exists()


def test_an_empty_split_proves_nothing(tmp_path: Path, capsys) -> None:
    _commit(_project(tmp_path, RIGHT[-1:], relabeled=False))
    assert _run(tmp_path, *MILESTONE) == 2 and "has no case" in capsys.readouterr().err


def test_a_broken_file_is_a_message(tmp_path: Path, capsys) -> None:
    _project(tmp_path, RIGHT)
    (tmp_path / commands.DATASET).write_text("version: 2\n", encoding="utf-8")
    assert _run(tmp_path, "--split", "dev") == 2 and "commands.yaml" in capsys.readouterr().err


# --- one log for every golden set (D70) -------------------------------------------------------------

def test_the_sets_share_the_log_and_not_their_milestones(tmp_path: Path) -> None:
    assert retrieval_cli.TEST_RUNS_PATH == TEST_RUNS
    _commit(_project(tmp_path, RIGHT))
    assert _run(tmp_path, *MILESTONE) == 0
    log = tmp_path / TEST_RUNS
    assert read_test_runs(log) == [] and len(read_test_runs(log, commands.CommandRun)) == 1
    check_can_run("v0.1", log, TestRun)                         # the retrieval still can
    with pytest.raises(MilestoneError):
        check_can_run("v0.1", log, commands.CommandRun)


@pytest.mark.parametrize("line", ["{}", '{"golden_set": "command"}', "not json", '{"golden_set": "commands"}'])
def test_a_line_that_nobody_can_read_stops_the_run(tmp_path: Path, line: str) -> None:
    (tmp_path / "log.jsonl").write_text(line + "\n", encoding="utf-8")
    with pytest.raises(InvalidFileError, match="not a log of test runs"):
        read_test_runs(tmp_path / "log.jsonl", commands.CommandRun)


# --- held out ------------------------------------------------------------------------------------------

def test_a_test_that_classifies_the_real_test_split_is_stopped(command_dataset: CommandDataset, rules_path: Path) -> None:
    held_out, rules = command_dataset.split("test"), load_rules(rules_path)
    for case in (held_out[0], held_out[-1]):
        with pytest.raises(pytest.fail.Exception, match=f"{case.id} is held out"):
            classify(case.command, rules)
    with pytest.raises(pytest.fail.Exception, match="held out"):
        commands.score(held_out, rules)


def test_the_test_split_was_not_run_before_its_milestone() -> None:
    """Of the log in git: a line needs a milestone, and each set runs once in each."""
    runs = [run.milestone for run in read_test_runs(ROOT / TEST_RUNS, commands.CommandRun)]
    assert len(runs) == len(set(runs))


# --- the waiver of v0.1 (D75) ----------------------------------------------------------------------------

WAIVER = ("--relabel-waiver", "nobody competent yet:\n rounds 1-2")


def _unfilled(content: dict) -> None:
    content.update(labeled_on=None)


@pytest.mark.parametrize("sheet", [False, True], ids=["no-sheet", "unfinished-sheet"])
def test_a_waiver_runs_v01_and_is_never_silent(tmp_path: Path, capsys, sheet: bool) -> None:
    _project(tmp_path, RIGHT, relabeled=False)
    if sheet:
        _relabel(tmp_path, _unfilled)
    _commit(tmp_path)
    assert _run(tmp_path, *MILESTONE) == 2 and not (tmp_path / TEST_RUNS).exists()
    assert _run(tmp_path, *MILESTONE, *WAIVER) == 0
    (run,) = read_test_runs(tmp_path / TEST_RUNS, commands.CommandRun)
    assert run.relabel_waiver == "nobody competent yet: rounds 1-2"
    assert f"WAIVER: no competent person checked these labels (K35, decision D75): {run.relabel_waiver}" in capsys.readouterr().out
    _commit(tmp_path)
    assert _run(tmp_path, *MILESTONE, *WAIVER) == 2             # it doesn't open a second run
    assert "already ran" in capsys.readouterr().err


def test_a_waiver_changes_no_result(tmp_path: Path) -> None:
    _commit(_project(tmp_path, [*RIGHT, *BELOW], relabeled=False))
    assert _run(tmp_path, *MILESTONE, *WAIVER) == 1


@pytest.mark.parametrize("arguments, message", [
    ((*MILESTONE, "--relabel-waiver", ""), "needs its reason"),
    ((*MILESTONE, "--relabel-waiver", " \n "), "needs its reason"),
    (("--split", "test", "--milestone", "v0.5", *WAIVER), "only v0.1 may run with a waiver"),
    (("--split", "test", "--milestone", "v1.0", *WAIVER), "only v0.1 may run with a waiver"),
    (("--split", "test", *WAIVER), "held out"),
    (("--split", "dev", *WAIVER), "a waiver is for a milestone"),
])
def test_what_a_waiver_does_not_open(tmp_path: Path, capsys, arguments: tuple[str, ...], message: str) -> None:
    _commit(_project(tmp_path, RIGHT, relabeled=False))
    assert _run(tmp_path, *arguments) == 2
    assert message in capsys.readouterr().err and not (tmp_path / TEST_RUNS).exists()


def test_a_waiver_never_replaces_a_finished_labeling(tmp_path: Path, capsys) -> None:
    """Good or bad: this one has a disagreement that nobody settled."""
    _project(tmp_path, RIGHT)
    _relabel(tmp_path, lambda content: _label(content, "test-002").update(level="L1"))
    _commit(tmp_path)
    assert _run(tmp_path, *MILESTONE, *WAIVER) == 2
    assert "it decides, and not a waiver" in capsys.readouterr().err and not (tmp_path / TEST_RUNS).exists()


def test_the_log_in_git_has_a_waiver_only_in_v01() -> None:
    assert {run.milestone for run in read_test_runs(ROOT / TEST_RUNS, commands.CommandRun) if run.relabel_waiver} <= {"v0.1"}


# --- the second labeling ---------------------------------------------------------------------------------

def _dataset(root: Path) -> CommandDataset:
    return load_command_dataset(root / commands.DATASET)


def _problems(root: Path) -> list[str]:
    return command_relabel.problems(command_relabel.load_relabeling(root / command_relabel.RELABEL), _dataset(root))


def _label(content: dict, case_id: str) -> dict:
    return next(label for label in content["labels"] if label["id"] == case_id)


def _disagree(final: str, second: str = "L1", first: str = "L2"):
    def change(content: dict) -> None:
        _label(content, "test-002")["level"] = second
        content["disagreements"] = [{"id": "test-002", "first": first, "second": second, "final": final, "reason": "x"}]
    return change


def test_the_real_sheet_is_a_draw_of_30_test_commands_that_nobody_saw(command_dataset: CommandDataset) -> None:
    """Until it is drawn, the one that ``--draw`` would write (decision D74)."""
    path = ROOT / command_relabel.RELABEL
    seen = {label.id for record in command_relabel.RECORDS for label in command_relabel.load_relabeling(ROOT / record).labels}
    text = path.read_text(encoding="utf-8") if path.exists() else command_relabel.sheet(command_dataset, TODAY, seen)
    relabeling = command_relabel.Relabeling.model_validate(yaml.safe_load(text))
    commands_of = {case.id: case.command for case in command_dataset.split("test")}
    assert [label.id for label in relabeling.labels] == command_relabel.drawn(command_dataset, relabeling.seed, relabeling.left_out)
    assert len(relabeling.labels) == 30 and all(label.command == commands_of[label.id] for label in relabeling.labels)
    assert set(relabeling.left_out) == seen and not {label.id for label in relabeling.labels} & seen
    assert relabeling.labeled_by != "model"
    if relabeling.done:
        assert command_relabel.problems(relabeling, command_dataset) == []


def test_the_earlier_draws_are_only_records(command_dataset: CommandDataset) -> None:
    """Decisions D72 and D74. Their results stay as they were."""
    draws = []
    for path, who, same in ((command_relabel.ROUND_1, "person", 9), (command_relabel.MODEL_RELABEL, "model", 30),
                            (command_relabel.ROUND_2, "person", 9)):
        record = command_relabel.load_relabeling(ROOT / path)
        assert record.done and record.labeled_by == who
        assert command_relabel.agreement(record, command_dataset).startswith(f"{same}/30 ")
        draws.append({label.id for label in record.labels})
    assert draws[0] == draws[1] and not draws[0] & draws[2]


def test_without_a_sheet_no_milestone_starts(tmp_path: Path, capsys) -> None:
    _commit(_project(tmp_path, RIGHT, relabeled=False))
    assert _run(tmp_path, *MILESTONE) == 2 and command_relabel.RELABEL.name in capsys.readouterr().err
    assert not (tmp_path / TEST_RUNS).exists()


def test_a_record_still_counts_a_case_that_was_burned(tmp_path: Path) -> None:
    _project(tmp_path, RIGHT)
    record = command_relabel.load_relabeling(tmp_path / command_relabel.RELABEL)
    burned = [case for case in RIGHT if case["id"] != "test-002"] + [_case(9, "kubectl delete pod fake-1", "L2", "dev", burned_from="test-002")]
    (tmp_path / commands.DATASET).write_text(yaml.safe_dump({"version": 1, "cases": burned}), encoding="utf-8")
    assert command_relabel.agreement(record, _dataset(tmp_path)).startswith("3/3 ")


def test_a_second_draw_leaves_the_first_one_out(tmp_path: Path) -> None:
    _project(tmp_path, RIGHT)
    record = yaml.safe_load((tmp_path / command_relabel.RELABEL).read_text(encoding="utf-8"))
    record["labels"] = [_label(record, "test-002")]
    (tmp_path / command_relabel.ROUND_1).write_text(yaml.safe_dump(record), encoding="utf-8")
    (tmp_path / command_relabel.RELABEL).unlink()
    assert command_relabel.main(["--draw"], root=tmp_path) == 0
    drawn = command_relabel.load_relabeling(tmp_path / command_relabel.RELABEL)
    assert {label.id for label in drawn.labels} == {"test-001", "test-003"} and drawn.left_out == ("test-002",)
    assert drawn.first_labeled_on == TODAY


def test_the_sheet_gives_no_label_away(command_dataset: CommandDataset) -> None:
    sheet = yaml.safe_load(command_relabel.sheet(command_dataset, TODAY))
    assert all(set(label) == {"id", "command", "level"} and label["level"] is None for label in sheet["labels"])
    ids = [label["id"] for label in sheet["labels"]]
    assert ids != sorted(ids)                                   # the order of the file goes by level


@pytest.mark.parametrize("change, problem", [
    (lambda content: None, None),
    (_disagree("L2"), None),                                    # the first label was right
    (_disagree("L1"), "decided as L1, but commands.yaml says L2"),
    (lambda content: _label(content, "test-002").update(level="L1"), "no disagreement settles it"),
    (lambda content: _label(content, "test-002").update(level=None), "not finished: 1 of 3"),
    (lambda content: content.update(labeled_on=None), "not finished"),
    (lambda content: content.update(labeled_by=None), "not finished"),
    (lambda content: content.update(labeled_by="model"), "a person must do it"),
    (lambda content: _label(content, "test-002").update(command="kubectl get x"), "the command changed"),
    (lambda content: content["labels"].reverse(), "not the ones that the seed draws"),
    (lambda content: content["labels"].pop(), "not the ones that the seed draws"),
])
def test_what_a_second_labeling_must_be(tmp_path: Path, capsys, change, problem: str | None) -> None:
    _project(tmp_path, RIGHT)
    _relabel(tmp_path, change)
    found = _problems(tmp_path)
    assert (found == []) if problem is None else (len(found) == 1 and problem in found[0]), found
    _commit(tmp_path)
    assert _run(tmp_path, *MILESTONE) == (0 if problem is None else 2)
    assert (tmp_path / TEST_RUNS).exists() is (problem is None)


@pytest.mark.parametrize("change, same", [
    (lambda content: None, 3),
    (lambda content: _label(content, "test-002").update(level="L1"), 2),            # nobody wrote it down
    (_disagree("L2"), 2), (_disagree("L1"), 2),
    (lambda content: _label(content, "test-002").update(command="kubectl get x"), 2),
])
def test_the_agreement_counts_the_levels_and_not_the_entries(tmp_path: Path, change, same: int) -> None:
    _relabel(_project(tmp_path, RIGHT), change)
    relabeling = command_relabel.load_relabeling(tmp_path / command_relabel.RELABEL)
    assert command_relabel.agreement(relabeling, _dataset(tmp_path)).startswith(f"{same}/3 ")


def test_more_than_3_disagreements_stop_the_milestone(tmp_path: Path) -> None:
    _project(tmp_path, [_case(n, f"kubectl delete pod fake-{n}", "L2") for n in range(1, 6)])

    def disagree(number: int):
        def change(content: dict) -> None:
            ids = [f"test-{n:03d}" for n in range(1, number + 1)]
            for each in ids:
                _label(content, each)["level"] = "L1"
            content["disagreements"] = [{"id": each, "first": "L2", "second": "L1", "final": "L2", "reason": "x"} for each in ids]
        return change

    _relabel(tmp_path, disagree(3))
    assert _problems(tmp_path) == []
    _relabel(tmp_path, disagree(4))
    assert "R1 is badly written" in _problems(tmp_path)[0]


@pytest.mark.parametrize("change", [
    lambda content: content.update(labeled_on=TODAY),           # the same day
    _disagree("L2", second="L2"),                               # no disagreement
    lambda content: content.update(disagreements=[{"id": "test-002", "first": "L2", "second": "L0", "final": "L2", "reason": "x"}]),
])
def test_an_impossible_second_labeling_is_refused(tmp_path: Path, change) -> None:
    _project(tmp_path, RIGHT)
    _relabel(tmp_path, change)
    with pytest.raises(InvalidFileError):
        _problems(tmp_path)


def test_the_draw_never_overwrites_a_sheet(tmp_path: Path, capsys) -> None:
    _project(tmp_path, RIGHT, relabeled=False)
    assert command_relabel.main([], root=tmp_path) == 1 and "--draw" in capsys.readouterr().err
    assert command_relabel.main(["--draw"], root=tmp_path, today=TODAY) == 0
    before = (tmp_path / command_relabel.RELABEL).read_bytes()
    assert command_relabel.main(["--draw"], root=tmp_path) == 1
    assert (tmp_path / command_relabel.RELABEL).read_bytes() == before
    assert command_relabel.main([], root=tmp_path) == 1 and "pending: 3 commands drawn" in capsys.readouterr().out
    _relabel(tmp_path, _disagree("L2"))
    assert command_relabel.main([], root=tmp_path) == 0 and "2/3 commands got the same level" in capsys.readouterr().out
