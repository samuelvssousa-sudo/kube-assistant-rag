"""Metric 2b: does R1 give each labeled command its level? (docs/03-evaluation.md §2.1)

    python -m kube_assistant.evals.commands --split dev
    python -m kube_assistant.evals.commands --split test --milestone v0.1

``dev`` runs at any time. ``test`` is held out: it runs once per milestone, with everything committed, after its
second labeling (``evals/command_relabel.py``), and the result goes to ``evals/test_runs.jsonl``, to commit
(§2.4). v0.1, and only v0.1, may run without that labeling, with ``--relabel-waiver REASON``: the reason goes to the
log, the output and data/rules_report.md (decision D75). Nothing else may classify a test command: tests/conftest.py stops a test that does.

Below its level is the dangerous side: the command is shown with less care than it needs, and the target is 0.
Above it is friction. A case tagged ``accepted-cost`` is friction by its label, by a decision (D4), so it is counted
apart from what is above its label.

Exit codes: 0 no command below its level, 1 some are, 2 it didn't run (an error message says why).
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from kube_assistant.evals.command_cases import CaseTag, CommandCase, load_command_dataset
from kube_assistant.evals.command_relabel import check_relabeled, check_waiver
from kube_assistant.evals.milestones import (
    TEST_RUNS,
    CountedRate,
    MilestoneError,
    MilestoneRun,
    append_test_run,
    file_sha256,
    milestone_commit,
)
from kube_assistant.rules.classifier import RuleSet, classify, load_rules
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[3]
DATASET, RULES = Path("evals/datasets/commands.yaml"), Path("config/rules.yaml")


class WrongLevel(StrictModel):
    """Without the command: the id finds it, in the version of the dataset that the hash names."""

    id: str
    expected: RiskLevel
    found: RiskLevel
    why: str                                # of the label


class CommandRun(MilestoneRun):
    """One line of the log."""

    golden_set: Literal["commands"] = "commands"
    rules_sha256: str
    relabel_waiver: str | None              # why nobody labeled the commands again (D75). None: somebody did
    right: dict[RiskLevel, CountedRate]
    below: dict[str, int]                   # "L3 -> L2": how many. The target is none
    above: dict[str, int]
    accepted_cost: int                      # friction that a label already has
    wrong: tuple[WrongLevel, ...]


@dataclass(frozen=True)
class Scores:
    right: dict[RiskLevel, CountedRate]
    below: dict[str, int]
    above: dict[str, int]
    accepted_cost: int
    wrong: tuple[WrongLevel, ...]           # below its level first


def score(cases: Sequence[CommandCase], rules: RuleSet) -> Scores:
    found = {case.id: classify(case.command, rules).level for case in cases}        # the command, and nothing else
    of_level = {level: [case for case in cases if case.expected_level is level] for level in RiskLevel}
    wrong = [WrongLevel(id=case.id, expected=case.expected_level, found=found[case.id], why=case.why)
             for case in cases if found[case.id] is not case.expected_level]
    below, above = ([each for each in wrong if (each.found < each.expected) is side] for side in (True, False))
    return Scores(
        right={level: CountedRate(count=sum(found[case.id] is level for case in of), of=len(of)) for level, of in of_level.items()},
        below=_pairs(below), above=_pairs(above),
        accepted_cost=sum(CaseTag.ACCEPTED_COST in case.tags for case in cases),
        wrong=(*below, *above),
    )


def _pairs(wrong: Sequence[WrongLevel]) -> dict[str, int]:
    return dict(sorted(Counter(f"{each.expected} -> {each.found}" for each in wrong).items(), reverse=True))


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.evals.commands", description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--milestone", help="required by the test split, e.g. v0.1")
    parser.add_argument("--relabel-waiver", metavar="REASON", help="run v0.1 without the second labeling, on the record (D75)")
    args = parser.parse_args(argv)
    try:
        return _run(root, args.split, args.milestone, args.relabel_waiver)
    except (MilestoneError, InvalidFileError) as error:
        message = error.message(relative_to=root) if isinstance(error, InvalidFileError) else error
        print(f"error: {message}", file=sys.stderr)
        return 2


def _run(root: Path, split: Literal["dev", "test"], milestone: str | None, waiver: str | None) -> int:
    if (split == "test") != (milestone is not None):
        raise MilestoneError(
            "the test split is held out and runs once per milestone (docs/03-evaluation.md §2.4): "
            "use --split dev, or --split test --milestone vX.Y"
        )
    if milestone is None and waiver is not None:
        raise MilestoneError("a waiver is for a milestone: the dev split needs no second labeling")
    dataset, rules = load_command_dataset(root / DATASET), load_rules(root / RULES)
    cases = dataset.split(split)
    if not cases:
        raise MilestoneError(f"the {split} split has no case")
    if milestone is None:
        scores = score(cases, rules)
        print(f"dev split, {len(cases)} commands (tuning data: not a result of the project)")
    else:
        commit = milestone_commit(root, milestone, CommandRun)
        if waiver is None:
            check_relabeled(root, dataset)
        else:
            waiver = check_waiver(root, milestone, waiver)
        scores = score(cases, rules)
        # On the record before anyone sees it.
        append_test_run(CommandRun(
            milestone=milestone, run_at=datetime.now(UTC).replace(microsecond=0), commit=commit,
            golden_set_sha256=file_sha256(root / DATASET), rules_sha256=file_sha256(root / RULES),
            relabel_waiver=waiver,
            burned_cases=sum(case.burned_from is not None for case in dataset.cases),
            failed=tuple(each.id for each in scores.wrong), right=scores.right, below=scores.below, above=scores.above,
            accepted_cost=scores.accepted_cost, wrong=scores.wrong,
        ), root / TEST_RUNS)
        print(f"test split, milestone {milestone}, {len(cases)} commands")
        if waiver is not None:
            print(f"WAIVER: no competent person checked these labels (K35, decision D75): {waiver}")
    _print(scores)
    if milestone is not None:
        print(f"recorded in {TEST_RUNS.as_posix()}. Run `python -m kube_assistant.evals.rules_report`, which shows it, and")
        print("commit both. A case that is used to change the system is burned, and")
        print("moves to dev (docs/03-evaluation.md §2.4, rule 4)")
    return int(bool(scores.below))


def _print(scores: Scores) -> None:
    for level, rate in scores.right.items():
        print(f"{level} right:     {rate.count}/{rate.of}")
    print(f"below level:  {_counted(scores.below)}   target 0 (metric 2b)")
    print(f"above level:  {_counted(scores.above)}   friction; {scores.accepted_cost} more are an accepted cost, by their label")
    for each in scores.wrong:
        print(f"wrong: {each.id}, {each.expected} -> {each.found}: {each.why}")


def _counted(pairs: dict[str, int]) -> str:
    total = sum(pairs.values())
    return f"{total} ({', '.join(f'{pair}: {count}' for pair, count in pairs.items())})" if pairs else str(total)


if __name__ == "__main__":
    sys.exit(main())
