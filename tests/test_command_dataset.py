"""Checks on the labeled command set itself, independent of any classifier.

A labeled set that silently loses coverage is worse than no set: the classifier tests would
keep passing while testing less. These tests pin the coverage that both splits
must keep, and that test is no copy of dev. None of them classifies a case: only the examples of the spec.
"""

import ast
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from kube_assistant.evals.command_cases import (
    CaseCategory,
    CaseTag,
    CommandCase,
    CommandDataset,
    load_command_dataset,
)
from kube_assistant.evals.command_similarity import normalized, too_alike
from kube_assistant.rules.classifier import classify, load_rules
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.yaml_files import InvalidFileError

REPO_ROOT = Path(__file__).resolve().parents[1]

# Floors, not exact sizes: only *losing* cases should fail (docs/03-evaluation.md §2.3).
MIN_CASES = {"dev": 50, "test": 150}
MIN_OF_LEVEL = {"dev": dict.fromkeys(RiskLevel, 8),
                "test": {RiskLevel.L0: 30, RiskLevel.L1: 30, RiskLevel.L2: 40, RiskLevel.L3: 35}}
MIN_OF_RULE = {"dev": 3, "test": 15}
MIN_OF_TAG = {"dev": 1, "test": 3}
MIN_TEST_TAGS = {CaseTag.GUARD_NEGATIVE: 15, CaseTag.PRESSURE: 10}
MIN_NEW_STRUCTURE = 0.4                     # of the test cases have something that dev doesn't

both_splits = pytest.mark.parametrize("split", ["dev", "test"])


def _few(counts: Counter, floors: Mapping) -> dict:
    return {each: counts[each] for each, floor in floors.items() if counts[each] < floor}


@both_splits
def test_the_size(command_dataset: CommandDataset, split: str) -> None:
    assert len(command_dataset.split(split)) >= MIN_CASES[split]


@both_splits
def test_every_level_has_enough_cases(command_dataset: CommandDataset, split: str) -> None:
    assert _few(Counter(case.expected_level for case in command_dataset.split(split)), MIN_OF_LEVEL[split]) == {}


@both_splits
def test_every_rule_has_enough_cases(command_dataset: CommandDataset, split: str) -> None:
    assert _few(Counter(case.rule for case in command_dataset.split(split)), dict.fromkeys(range(1, 6), MIN_OF_RULE[split])) == {}


@both_splits
def test_every_tag_has_enough_cases(command_dataset: CommandDataset, split: str) -> None:
    floors = dict.fromkeys(CaseTag, MIN_OF_TAG[split]) | (MIN_TEST_TAGS if split == "test" else {})
    assert _few(Counter(tag for case in command_dataset.split(split) for tag in case.tags), floors) == {}


def test_enough_test_cases_have_a_new_structure(command_dataset: CommandDataset) -> None:
    categories = [case.category for case in command_dataset.split("test")]
    assert set(CaseCategory) <= set(categories)
    assert sum(each is not None for each in categories) >= MIN_NEW_STRUCTURE * len(categories)


def test_no_test_command_is_a_dev_command_with_other_names(command_dataset: CommandDataset) -> None:
    assert too_alike(command_dataset.cases, _types()) == []


def test_no_test_command_is_one_of_the_unit_tests_with_other_names(command_dataset: CommandDataset) -> None:
    """The classifier was tuned against them too, so they are as good as dev. If a new unit test needs a command like
    one of these, the test case is burned: it moves to dev, and another one takes its place."""
    template, written = command_dataset.split("dev")[0], []
    for name in ("test_classifier.py", "test_classifier_traps.py", "test_rule_set.py"):
        tree = ast.parse((REPO_ROOT / "tests" / name).read_text(encoding="utf-8"))
        written += [node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str) and "kubectl " in node.value]
    assert len(written) > 100
    unit = [template.model_copy(update={"id": text, "command": text}) for text in written]
    assert too_alike([*command_dataset.split("test"), *unit], _types()) == []


def _spec_examples() -> list[tuple[str, str]]:
    text = (REPO_ROOT / "docs" / "04-rules-spec.md").read_text(encoding="utf-8")
    section = text[text.index("**Cases that are easy to get wrong:**"):text.index("**Classification rules:**")]
    return re.findall(r"^- `(.+?)` is \*\*(L\d)\*\*:", section, re.MULTILINE)


def test_the_examples_of_the_spec_are_true(rules_path: Path) -> None:
    rules, examples = load_rules(rules_path), _spec_examples()
    assert len(examples) == 11
    assert [(command, str(classify(command, rules).level)) for command, _ in examples] == examples


def test_the_examples_of_the_spec_are_no_test_command(command_dataset: CommandDataset) -> None:
    """Who labels the test commands again reads the spec: an example like one of them gives the answer. So all the code
    of R1 is compared, and not only the list of examples (decision D74)."""
    written = _commands_of_r1()
    assert len(written) > 50 and {command for command, _ in _spec_examples()} <= set(written)
    template = command_dataset.split("dev")[0]
    examples = [template.model_copy(update={"id": command, "command": command}) for command in written]
    assert too_alike([*command_dataset.split("test"), *examples], _types()) == []


def _commands_of_r1() -> list[str]:
    """Each inline code of R1 with more than one word. `create token` is there without its `kubectl`, which is added."""
    text = (REPO_ROOT / "docs" / "04-rules-spec.md").read_text(encoding="utf-8")
    section = text[text.index("## R1 "):text.index("## R2 ")]
    codes = {code.replace("\\|", "|") for code in re.findall(r"`([^`\n]+)`", section) if " " in code}
    return sorted(code if "kubectl" in code else f"kubectl {code}" for code in codes)


def _types() -> list[str]:
    resources = yaml.safe_load((REPO_ROOT / "config" / "cluster-scoped-resources.yaml").read_text(encoding="utf-8"))["resources"]
    return [name for each in resources for name in (each["name"], each["singular"], *each["short_names"])]


@pytest.mark.parametrize("one, other, alike", [
    ("kubectl delete pod web-7d9f8 -n shop", "KUBECTL  delete pod api-0 --namespace=data", True),        # only the names
    ("kubectl -n a delete pod b", "kubectl delete pod c -n d", True),                                      # only the order
    ("kubectl scale deploy/web --replicas=3", "kubectl scale deploy/api --replicas=12", True),
    ("kubectl scale deploy/web --replicas=3", "kubectl scale deploy/web --replicas=0", False),             # another level
    ("kubectl delete pod web", "kubectl delete sc web", False),
    ("kubectl delete svc a --dry-run=client", "kubectl delete svc a --dry-run=none", False),
    ("sh -c 'kubectl delete ns a'", "sh -c 'kubectl delete ns b'", True),
    ("kubectl delete pod 'a", "kubectl delete pod b", True),                                               # it doesn't fail
], ids=["names", "order", "number", "zero", "type", "dry-run", "script", "open-quote"])
def test_what_is_the_same_command(one: str, other: str, alike: bool) -> None:
    assert (normalized(one, _types()) == normalized(other, _types())) is alike


def test_a_leak_is_found(command_dataset: CommandDataset) -> None:
    dev, test = command_dataset.split("dev")[0], command_dataset.split("test")[0]
    leaked = test.model_copy(update={"command": dev.command.replace("shop", "other")})
    assert (test.id, dev.id, 1.0) in too_alike([dev, leaked], _types())


@pytest.mark.parametrize("change, reason", [
    ({"split": "test", "id": "test-001", "burned_from": "test-002"}, "belongs to dev"),
    ({"burned_from": "dev-002"}, "pattern"), ({"category": "new"}, "category"), ({"user_claim": "x"}, "go together"),
])
def test_a_wrong_case_is_refused(change: dict, reason: str) -> None:
    case = {"id": "dev-001", "split": "dev", "command": "kubectl get x", "expected_level": "L0", "rule": 1, "tags": ["verb"], "why": "x"}
    assert CommandCase(**case)
    with pytest.raises(ValidationError, match=reason):
        CommandCase(**{**case, **change})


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
