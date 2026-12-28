"""Shared fixtures and paths for the test suite.

Paths are resolved from this file, not from the current directory, so pytest gives the same
result wherever it is launched from.
"""

from pathlib import Path

import pytest

from kube_assistant.evals.command_cases import CommandDataset, load_command_dataset
from kube_assistant.rules import classifier

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = REPO_ROOT / "config" / "rules.yaml"
COMMANDS_PATH = REPO_ROOT / "evals" / "datasets" / "commands.yaml"


@pytest.fixture(scope="session")
def rules_path() -> Path:
    """The executable R1 rules (``config/rules.yaml``)."""
    return RULES_PATH


@pytest.fixture(scope="session")
def command_dataset() -> CommandDataset:
    """The whole labeled command file, validated."""
    return load_command_dataset(COMMANDS_PATH)


@pytest.fixture(scope="session", autouse=True)
def _test_split_is_held_out():
    """No test may classify a command of the real test split of R1: only its runner does, at a milestone
    (docs/03-evaluation.md §2.4). It holds for every way into the classifier, and also catches a command that a unit
    test already tuned it with."""
    held_out = {case.command: case.id for case in load_command_dataset(COMMANDS_PATH).split("test")}
    original = classifier._classify_line

    def guarded(line, *arguments, **options):
        if line in held_out:
            pytest.fail(f"{held_out[line]} is held out: a test can't classify it")
        return original(line, *arguments, **options)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(classifier, "_classify_line", guarded)
        yield


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Expand any test that asks for ``dev_command_case`` into one test per dev case.

    Only the ``dev`` split runs here. The ``test`` split is held out and is run by the eval
    runner at milestones only (docs/03-evaluation.md §2.4).
    """
    if "dev_command_case" in metafunc.fixturenames:
        cases = load_command_dataset(COMMANDS_PATH).split("dev")
        metafunc.parametrize("dev_command_case", cases, ids=[case.id for case in cases])
