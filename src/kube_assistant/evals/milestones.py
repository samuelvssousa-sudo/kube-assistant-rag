"""Runs of the test split: one per milestone, each on the record (docs/03-evaluation.md §2.4).

The log (``evals/test_runs.jsonl``, versioned) says how many times test was run, on which commit and
with what result. It is one file for every golden set, and each line names its own (D70): a milestone of
one set doesn't use up the milestone of another. A run needs a clean working tree, or the commit wouldn't identify what was
measured. A milestone runs once: a second run after a change is iteration, which is what dev is for.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Literal, TypeVar, get_args

from pydantic import BaseModel, Field, ValidationError

from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

MILESTONE_PATTERN = r"^v\d+\.\d+$"
TEST_RUNS = Path("evals/test_runs.jsonl")
GoldenSet = Literal["retrieval", "commands"]            # the sets whose test split has a runner


class MilestoneError(Exception):
    """The test split can't be run now."""


class CountedRate(StrictModel):
    count: int
    of: int


class MilestoneRun(StrictModel):
    """What every line of the log has, whatever the golden set. Each set has its own results (a
    subclass, which fixes ``golden_set``): the retrieval's is ``TestRun``."""

    golden_set: GoldenSet
    milestone: str = Field(pattern=MILESTONE_PATTERN)
    run_at: datetime
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")
    golden_set_sha256: str
    burned_cases: int                       # cases moved from test to dev so far (rule 4)
    # Ids only. Reading one of these cases to change the system burns it.
    failed: tuple[str, ...]


Run = TypeVar("Run", bound=MilestoneRun)


class TestRun(MilestoneRun):
    """One line of the retrieval."""

    __test__ = False                        # not a test class, whatever pytest thinks of the name

    golden_set: Literal["retrieval"] = "retrieval"
    chunks_sha256: str
    settings_sha256: str
    recall_at_5: CountedRate
    page_recall_at_5: float
    mrr_at_10: float
    none_out_of_kb: CountedRate             # metric 7, as far as the retrieval goes
    none_in_kb: CountedRate                 # metric 8, the same
    latency_p95_ms: float
    wrong_coverage: tuple[str, ...]


class _Line(BaseModel):
    """Whose line it is, before the rest is read."""

    golden_set: GoldenSet


def read_test_runs(path: Path, record: type[Run] = TestRun) -> list[Run]:
    """The runs of the golden set of ``record``. A line of no known set is an error, never skipped."""
    if not path.exists():
        return []
    (mine,) = get_args(record.model_fields["golden_set"].annotation)
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        return [record.model_validate_json(line) for line in lines if _Line.model_validate_json(line).golden_set == mine]
    except ValidationError as error:
        raise InvalidFileError(path, f"not a log of test runs: {error.errors()[0]['msg']}") from error


def check_can_run(milestone: str, log: Path, record: type[MilestoneRun] = TestRun) -> None:
    for run in read_test_runs(log, record):
        if run.milestone == milestone:
            raise MilestoneError(
                f"the test split already ran for {milestone}, on {run.run_at:%Y-%m-%d} at commit {run.commit[:12]}: "
                f"the result is in {log.name}. Use --split dev to iterate"
            )


def milestone_commit(root: Path, milestone: str, record: type[MilestoneRun] = TestRun) -> str:
    """The commit to record, or an error if the test split can't run now."""
    if not re.fullmatch(MILESTONE_PATTERN, milestone) or milestone.endswith("\n"):
        raise MilestoneError(f"{milestone!r} is not a milestone: use the form v0.5")
    check_can_run(milestone, root / TEST_RUNS, record)
    return clean_commit(root)


def append_test_run(run: MilestoneRun, log: Path) -> None:
    with log.open("a", encoding="utf-8", newline="\n") as file:
        file.write(run.model_dump_json() + "\n")


def clean_commit(root: Path) -> str:
    """The commit of the working tree, which must have nothing uncommitted."""
    if _git(root, "status", "--porcelain"):
        raise MilestoneError("there are uncommitted changes: commit them, so the log points to what was measured")
    return _git(root, "rev-parse", "HEAD")


def file_sha256(path: Path) -> str:
    """Of the text, so a checkout with other line endings gives the same hash."""
    return hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()


def _git(root: Path, *arguments: str) -> str:
    try:
        done = subprocess.run(["git", *arguments], cwd=root, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        raise MilestoneError("git can't tell the current commit, and a test run must record it") from error
    return done.stdout.strip()
