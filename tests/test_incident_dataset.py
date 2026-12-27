"""Checks on the incident golden set itself, with no check run: do the labels follow the conventions of
its header? Both splits; no system code runs on the test split here."""

import json
from pathlib import Path

import pytest

from kube_assistant.evals.incident_cases import IncidentTag, load_incident_dataset
from kube_assistant.schemas.incident import IncidentRejection
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_incident_dataset(ROOT / "evals" / "datasets" / "incidents.yaml")


@pytest.mark.parametrize("split, minimum", [("dev", 20), ("test", 12)])
def test_each_split_is_big_enough_and_covers_every_reason_and_tag(split: str, minimum: int) -> None:
    cases = DATASET.split(split)
    rejected = [case for case in cases if case.expected.rejected]
    assert len(cases) >= minimum and 3 * len(rejected) >= len(cases)
    assert {case.expected.rejected for case in rejected} == set(IncidentRejection)
    assert {tag for case in cases for tag in case.tags} == set(IncidentTag)


def test_the_traps_are_in_both_splits() -> None:
    """Evidence only in a reply, and only in the summary: made up as far as the user is concerned."""
    for split in ("dev", "test"):
        invented = [case for case in DATASET.split(split) if case.expected.rejected is IncidentRejection.EVIDENCE_NOT_STATED]
        assert any(case.replies for case in invented) and any(case.summary for case in invented)


@pytest.mark.parametrize("change, reason", [
    ({"expected": {"rejected": "made_up"}}, "rejected"),
    ({"expected": {}}, "exactly one"),
    ({"expected": {"offered": {"service": "a\nb"}}}, "service"),
    ({"expected": {"rejected": "has_link"}}, "`stated` is the tag"),
    ({"replies": ["one", "two"]}, "one reply"),
    ({"summary": "s"}, "needs an earlier turn"),
], ids=["reason", "nothing", "form", "stated", "replies", "summary"])
def test_a_broken_case_names_the_problem(tmp_path: Path, change: dict, reason: str) -> None:
    case = {"id": "dev-001", "split": "dev", "tags": ["stated"], "messages": ["web is OOMKilled"],
            "candidate": {"service": "web", "symptom": "s", "root_cause": "r", "fix": None, "evidence": "OOMKilled"},
            "expected": {"offered": {}}, "why": "x", **change}
    path = tmp_path / "incidents.yaml"
    path.write_text(json.dumps({"version": 1, "cases": [case]}), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_incident_dataset(path)
