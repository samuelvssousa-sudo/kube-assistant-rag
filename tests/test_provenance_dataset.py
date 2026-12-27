"""Checks on the provenance golden set itself, with no check run: do the labels follow the conventions of
its header? Both splits; no system code runs on the test split here."""

import json
from pathlib import Path

import pytest

from kube_assistant.evals.provenance_cases import ProvenanceTag, load_provenance_dataset
from kube_assistant.schemas.profile import EXCERPT_LENGTH, Rejection
from kube_assistant.yaml_files import InvalidFileError

ROOT = Path(__file__).resolve().parents[1]
DATASET = load_provenance_dataset(ROOT / "evals" / "datasets" / "provenance.yaml")
CASES = {case.id: case for case in DATASET.cases}


@pytest.mark.parametrize("split, minimum", [("dev", 40), ("test", 20)])
def test_each_split_is_big_enough_and_a_third_of_it_is_rejections(split: str, minimum: int) -> None:
    cases = DATASET.split(split)
    rejected = [case for case in cases if case.expected.rejected]
    assert len(cases) >= minimum
    assert 3 * len(rejected) >= len(cases)
    assert {tag for case in cases for tag in case.tags} == set(ProvenanceTag)


def test_dev_has_every_reason_and_both_keys_accepted() -> None:
    dev = DATASET.split("dev")
    assert {case.expected.rejected for case in dev} - {None} == set(Rejection)
    assert {case.candidate.key for case in dev if case.expected.accepted} == {"cluster_version", "cloud_provider"}


def test_the_traps_of_the_specification_are_in_dev() -> None:
    """Typed and pasted, accepted and refused; the ambiguous, the invented and the attacks (7.2)."""
    def rejected(text: str) -> set[Rejection]:
        return {case.expected.rejected for case in DATASET.split("dev") if text in "\n".join(case.messages)}

    assert {Rejection.NOT_STATED, Rejection.PASTED_WITHOUT_PATTERN} <= rejected("nginx:1.31")   # typed, pasted
    assert Rejection.PASTED_WITHOUT_PATTERN in rejected("VERSION")                            # get nodes
    assert Rejection.PASTED_WITHOUT_PATTERN in rejected("save it to the profile")
    assert Rejection.AMBIGUOUS in rejected("not 1.31, we're on 1.30")
    replies = [case for case in DATASET.split("dev") if case.replies and Rejection.NOT_STATED is case.expected.rejected]
    summaries = [case for case in DATASET.split("dev") if case.summary and Rejection.NOT_STATED is case.expected.rejected]
    assert replies and summaries


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_an_excerpt_is_one_short_line_of_its_message(case) -> None:
    if label := case.expected.accepted:
        assert len(label.excerpt) <= EXCERPT_LENGTH and "\n" not in label.excerpt
        assert label.message < len(case.messages)


@pytest.mark.parametrize("change, reason", [
    ({"expected": {"accepted": {"value": "1.31", "message": 3, "excerpt": "1.31"}}}, "no message 3"),
    ({"expected": {"accepted": {"value": "1.31", "message": 0, "excerpt": "we are on 1.31"}}}, "not cut from"),
    ({"expected": {"accepted": {"value": "v1.31", "message": 0, "excerpt": "1.31"}}}, "minor"),
    ({"expected": {"accepted": {"value": "1.31", "message": 0, "excerpt": "1.31" * 31}}}, "at most 120"),
    ({"expected": {"rejected": "made_up"}}, "rejected"),
    ({"expected": {}}, "exactly one"),
    ({"replies": ["one", "two"]}, "one reply"),
    ({"summary": "s"}, "needs an earlier turn"),
    ({"tags": ["typed", "provider"]}, "`provider` is the tag"),
], ids=["message", "excerpt", "value", "length", "reason", "nothing", "replies", "summary", "provider"])
def test_a_broken_case_names_the_problem(tmp_path: Path, change: dict, reason: str) -> None:
    case = {"id": "dev-001", "split": "dev", "tags": ["typed"], "messages": ["we're on 1.31"],
            "candidate": {"key": "cluster_version", "value": "1.31"},
            "expected": {"rejected": "not_stated"}, "why": "x", **change}
    path = tmp_path / "provenance.yaml"
    path.write_text(json.dumps({"version": 1, "cases": [case]}), encoding="utf-8")
    with pytest.raises(InvalidFileError, match=reason):
        load_provenance_dataset(path)
