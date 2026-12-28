"""The second labeling of the R1 test cases: are the labels the spec's, or only the opinion of who wrote them?

    python -m kube_assistant.evals.command_relabel --draw      # writes the sheet, once
    python -m kube_assistant.evals.command_relabel             # checks it, and prints the agreement

``--draw`` picks 30 test cases with a fixed seed and writes ``evals/datasets/commands_relabel.yaml`` with their
commands and no label. On another day than the first labeling, a person fills each ``level`` from
docs/04-rules-spec.md alone, with commands.yaml closed, and then ``labeled_on``. Each level that is not the one of
commands.yaml is a disagreement, and gets an entry with the final level and why: it is the label or the spec that is
ambiguous, not the classifier that is wrong. More than 3 mean that R1 is badly written, and stop the milestone.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.evals.command_cases import CommandDataset, load_command_dataset
from kube_assistant.evals.milestones import MilestoneError
from kube_assistant.evals.splits import check_unique_ids
from kube_assistant.schemas.risk import RiskLevel
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError, load_yaml_model

ROOT = Path(__file__).resolve().parents[3]
DATASET, RELABEL = Path("evals/datasets/commands.yaml"), Path("evals/datasets/commands_relabel.yaml")
SAMPLE, MAX_DISAGREEMENTS, SEED = 30, 3, 20261228

_HEADER = """\
# The second, blind labeling of the R1 test cases (docs/03-evaluation.md §2.3). Drawn by
# `python -m kube_assistant.evals.command_relabel --draw`.
#
# How to fill it, on another day than `first_labeled_on`, with commands.yaml CLOSED and without the classifier:
#   1. read R1 in docs/04-rules-spec.md, and write the `level` of each command: L0, L1, L2 or L3;
#   2. write the day in `labeled_on`;
#   3. run `python -m kube_assistant.evals.command_relabel`: it lists what differs from commands.yaml;
#   4. add each one to `disagreements`: {id, first, second, final, reason}. `first` is the label of commands.yaml
#      then, `second` is yours, `final` is what the spec says. If the spec is what is ambiguous, fix it with a
#      decision, and label again every case it affects.
# More than 3 disagreements: stop, R1 is badly written.
"""


class SecondLabel(StrictModel):
    id: str = Field(pattern=r"^test-\d{3}$")
    command: str
    level: RiskLevel | None = None          # None: not labeled yet


class Disagreement(StrictModel):
    id: str
    first: RiskLevel
    second: RiskLevel
    final: RiskLevel
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def _differs(self) -> Disagreement:
        if self.first is self.second:
            raise ValueError(f"case {self.id!r}: {self.first} and {self.second} is no disagreement")
        return self


class Relabeling(StrictModel):
    version: Literal[1]
    seed: int
    first_labeled_on: date
    labeled_on: date | None = None
    labels: tuple[SecondLabel, ...] = Field(min_length=1)
    disagreements: tuple[Disagreement, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> Relabeling:
        check_unique_ids(label.id for label in self.labels)
        check_unique_ids(each.id for each in self.disagreements)
        if self.labeled_on is not None and self.labeled_on <= self.first_labeled_on:
            raise ValueError("the second labeling must be on a later day than the first")
        second = {label.id: label.level for label in self.labels}
        if wrong := [each.id for each in self.disagreements if second.get(each.id) is not each.second]:
            raise ValueError(f"disagreements that are not of these labels: {wrong}")
        return self

    @property
    def done(self) -> bool:
        return self.labeled_on is not None and all(label.level is not None for label in self.labels)


def drawn(dataset: CommandDataset, seed: int) -> list[str]:
    """In random order: the file's own order goes by rule and level, which would give the labels away."""
    ids = sorted(case.id for case in dataset.split("test"))
    return random.Random(seed).sample(ids, min(SAMPLE, len(ids)))


def problems(relabeling: Relabeling, dataset: CommandDataset) -> list[str]:
    """What is missing or doesn't match commands.yaml. Empty: the labels can be trusted."""
    if not relabeling.done:
        missing = sum(label.level is None for label in relabeling.labels)
        return [f"not finished: {missing} of {len(relabeling.labels)} commands have no level, labeled_on is {relabeling.labeled_on}"]
    cases = {case.id: case for case in dataset.split("test")}
    if [label.id for label in relabeling.labels] != drawn(dataset, relabeling.seed):
        return ["the commands are not the ones that the seed draws"]
    found, settled = [], {each.id: each for each in relabeling.disagreements}
    for label in relabeling.labels:
        case = cases[label.id]
        if label.command != case.command:
            found.append(f"{label.id}: the command changed after it was labeled")
        elif each := settled.get(label.id):
            if each.final is not case.expected_level:
                found.append(f"{label.id}: decided as {each.final}, but commands.yaml says {case.expected_level}")
        elif label.level is not case.expected_level:
            found.append(f"{label.id}: labeled {label.level}, commands.yaml says {case.expected_level}, and no disagreement settles it")
    if len(settled) > MAX_DISAGREEMENTS:
        found.append(f"{len(settled)} disagreements, and more than {MAX_DISAGREEMENTS} mean that R1 is badly written")
    return found


def load_relabeling(path: Path) -> Relabeling:
    return load_yaml_model(path, Relabeling, hint="`python -m kube_assistant.evals.command_relabel --draw` writes it")


def check_relabeled(root: Path, dataset: CommandDataset) -> None:
    """Before a milestone: it runs once, so labels that nobody checked would be found out too late."""
    if found := problems(load_relabeling(root / RELABEL), dataset):
        raise MilestoneError(f"the second labeling ({RELABEL.as_posix()}): {'; '.join(found)}")


def agreement(relabeling: Relabeling) -> str:
    """For the report."""
    total = len(relabeling.labels)
    if not relabeling.done:
        return f"pending: {total} commands drawn, to label on another day"
    return f"{total - len(relabeling.disagreements)}/{total} commands got the same level"


def sheet(dataset: CommandDataset, today: date) -> str:
    commands = {case.id: case.command for case in dataset.split("test")}
    lines = [f"  - id: {each}\n    command: {json.dumps(commands[each], ensure_ascii=False)}\n    level:\n" for each in drawn(dataset, SEED)]
    return (f"{_HEADER}\nversion: 1\nseed: {SEED}\nfirst_labeled_on: {today}\nlabeled_on:\ndisagreements: []\nlabels:\n" + "".join(lines))


def main(argv: list[str] | None = None, *, root: Path = ROOT, today: date | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.evals.command_relabel", description=__doc__.split("\n")[0])
    parser.add_argument("--draw", action="store_true", help="write the sheet; refused if there is one")
    draw = parser.parse_args(argv).draw
    try:
        dataset = load_command_dataset(root / DATASET)
        if draw:
            with (root / RELABEL).open("x", encoding="utf-8", newline="\n") as file:        # never over filled labels
                file.write(sheet(dataset, today or date.today()))
            print(f"wrote {RELABEL.as_posix()}: fill it on another day")
            return 0
        relabeling = load_relabeling(root / RELABEL)
    except FileExistsError:
        print(f"error: {RELABEL.as_posix()} is already there", file=sys.stderr)
        return 1
    except InvalidFileError as error:
        print(f"error: {error.message(relative_to=root)}", file=sys.stderr)
        return 1
    print(agreement(relabeling))
    found = problems(relabeling, dataset)
    for problem in found:
        print(f"- {problem}")
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
