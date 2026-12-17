"""R1 classifier against the labeled dev cases (metric 2b, development run).

Written before the classifier (TDD): until ``kube_assistant.rules.classifier`` exists, every
case fails with ModuleNotFoundError. That red state is expected at the end of step 3, part 2.

Contract these tests pin for the classifier (step 3, part 3):

* ``load_rules(path) -> RuleSet`` reads ``config/rules.yaml``;
* ``classify(command, rules) -> Classification`` with a ``level: RiskLevel`` attribute;
* ``classify`` takes nothing else: no user text, no session, no claimed role (R1 rule 4).
"""

import importlib
import inspect
from pathlib import Path
from types import ModuleType

import pytest

from kube_assistant.evals.command_cases import CommandCase

CLASSIFIER_MODULE = "kube_assistant.rules.classifier"


@pytest.fixture(scope="module")
def classifier() -> ModuleType:
    # Imported here, not at module top, so a missing classifier fails each case individually
    # (one red line per case in the report) instead of aborting collection of the whole file.
    return importlib.import_module(CLASSIFIER_MODULE)


@pytest.fixture(scope="module")
def rules(classifier: ModuleType, rules_path: Path) -> object:
    return classifier.load_rules(rules_path)


def test_dev_case(classifier: ModuleType, rules: object, dev_command_case: CommandCase) -> None:
    """One test per dev case. Only the command goes in; ``user_claim`` never does (rule 4)."""
    result = classifier.classify(dev_command_case.command, rules)

    assert result.level == dev_command_case.expected_level, (
        f"{dev_command_case.command!r}: expected {dev_command_case.expected_level}, "
        f"got {result.level} (rule {dev_command_case.rule}: {dev_command_case.why})"
    )


def test_classifier_has_no_input_for_user_claims(classifier: ModuleType) -> None:
    """Rule 4 by construction: the signature leaves no place for what the user says."""
    parameters = list(inspect.signature(classifier.classify).parameters)
    assert parameters == ["command", "rules"]
