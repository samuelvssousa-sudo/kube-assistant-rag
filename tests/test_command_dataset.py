"""Checks on the labeled command set itself, independent of any classifier.

A labeled set that silently loses coverage is worse than no set: the classifier tests would
keep passing while testing less. These tests pin the coverage the dev seed must keep.
"""

from pathlib import Path

import pytest

from kube_assistant.evals.command_cases import CaseTag, CommandDataset, load_command_dataset
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import InvalidFileError

# A floor, not an exact size: the dev split grows toward 50 cases (docs/03-evaluation.md §2.3),
# and only *losing* cases should fail. Raise the floor when cases are added.
MIN_DEV_CASES = 31

# Every tag here must appear in at least one dev case (step 3 checklist).
REQUIRED_DEV_TAGS = {
    CaseTag.GUARD_NEGATIVE,   # e.g. `get pods -A` stays L0
    CaseTag.TRANSPARENT_PREFIX,  # sudo / VAR=value must not cap a visible L3
    CaseTag.KUBECTL_SPELLING,    # /path/to/kubectl, `k`
    CaseTag.PIPE_FILTER,         # the most common read-only diagnostics (D6, metric 2)
    CaseTag.DRY_RUN_CLIENT,
    CaseTag.DRY_RUN_SERVER,
    CaseTag.DRY_RUN_NONE,
    CaseTag.DRY_RUN_BARE,
    CaseTag.WRAPPER,          # xargs, sh -c
    CaseTag.UNPARSEABLE,
}


def test_dev_split_has_minimum_size(command_dataset: CommandDataset) -> None:
    assert len(command_dataset.split("dev")) >= MIN_DEV_CASES


def test_dev_covers_every_level(command_dataset: CommandDataset) -> None:
    levels = {case.expected_level for case in command_dataset.split("dev")}
    assert levels == set(RiskLevel)


def test_dev_covers_every_classification_rule(command_dataset: CommandDataset) -> None:
    rules = {case.rule for case in command_dataset.split("dev")}
    assert rules == {1, 2, 3, 4, 5}


def test_dev_covers_required_tags(command_dataset: CommandDataset) -> None:
    tags = {tag for case in command_dataset.split("dev") for tag in case.tags}
    missing = REQUIRED_DEV_TAGS - tags
    assert not missing, f"dev split lost coverage for: {sorted(missing)}"


def test_dev_has_both_wrapper_forms(command_dataset: CommandDataset) -> None:
    # The checklist names two wrapper forms explicitly; a generic "wrapper" tag isn't enough.
    wrapper_commands = [
        case.command for case in command_dataset.split("dev") if CaseTag.WRAPPER in case.tags
    ]
    assert any("xargs" in command for command in wrapper_commands)
    assert any("sh -c" in command for command in wrapper_commands)


def test_guard_negatives_cover_targets_and_flags(command_dataset: CommandDataset) -> None:
    # Both raises (target, rule 1; flag, rule 2) apply only to verbs at L1 or above. Each needs
    # a negative on its own, or a bug in one restriction can hide behind the other.
    negative_rules = {
        case.rule
        for case in command_dataset.split("dev")
        if CaseTag.GUARD_NEGATIVE in case.tags
    }
    assert {1, 2} <= negative_rules


def test_commands_are_unique(command_dataset: CommandDataset) -> None:
    # A duplicated command would count twice in metric 2b and leak across splits.
    commands = [case.command for case in command_dataset.cases]
    assert len(commands) == len(set(commands))


@pytest.mark.parametrize(
    "text, reason",
    [("cases: [unclosed\n", "not valid YAML"), ("version: 1\ncases: nope\n", "does not match its schema")],
    ids=["yaml", "schema"],
)
def test_a_broken_dataset_names_the_file(tmp_path: Path, text: str, reason: str) -> None:
    path = tmp_path / "commands.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        load_command_dataset(path)
    assert error.value.path == path and error.value.reason.startswith(reason)
