"""Checks on the retrieval golden set itself, independent of any search (docs/03-evaluation.md)."""

import re
from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from kube_assistant.evals.retrieval_cases import (
    RetrievalCase,
    RetrievalDataset,
    Variant,
    load_retrieval_dataset,
    unknown_labels,
)
from kube_assistant.evals.retrieval_reviews import FailureReview
from kube_assistant.schemas.chunk import Chunk

ROOT = Path(__file__).resolve().parents[1]
P0_USE_CASES = {"UC1", "UC2", "UC3", "UC4", "UC6", "UC9"}
PAGES = 13


@pytest.fixture(scope="module")
def dataset() -> RetrievalDataset:
    return load_retrieval_dataset(ROOT / "evals" / "datasets" / "retrieval.yaml")


def _pages(case: RetrievalCase) -> set[str]:
    return {label.partition("#")[0] for label in case.relevant}


# The floors are the sizes agreed for each split: cases may be added, never silently lost.
@pytest.mark.parametrize(("split", "in_kb", "out_of_kb"), [("dev", 40, 15), ("test", 60, 20)])
def test_each_split_has_its_minimum_size(dataset: RetrievalDataset, split: str, in_kb: int, out_of_kb: int) -> None:
    cases = dataset.split(split)
    assert sum(case.in_kb for case in cases) >= in_kb
    assert sum(not case.in_kb for case in cases) >= out_of_kb


@pytest.mark.parametrize("split", ["dev", "test"])
def test_each_split_covers_the_p0_use_cases_and_every_variant(dataset: RetrievalDataset, split: str) -> None:
    cases = dataset.split(split)
    assert P0_USE_CASES <= {case.use_case for case in cases}
    assert set(Variant) == {case.variant for case in cases}


@pytest.mark.parametrize(("split", "minimum"), [("dev", 1), ("test", 3)])      # test: evaluation §2.1, metric 6
def test_every_page_has_questions(dataset: RetrievalDataset, split: str, minimum: int) -> None:
    counts = Counter(page for case in dataset.split(split) for page in _pages(case))
    assert len(counts) == PAGES and min(counts.values()) >= minimum


def test_no_question_is_a_near_copy_of_another(dataset: RetrievalDataset) -> None:
    """A near copy across splits would leak dev into test (evaluation §2.4, rule 2)."""
    words = {case.id: set(re.findall(r"[a-z0-9]+", case.question.lower())) for case in dataset.cases}
    ids = sorted(words)
    close = [
        (one, other) for position, one in enumerate(ids) for other in ids[position + 1:]
        if len(words[one] & words[other]) / len(words[one] | words[other]) > 0.6
    ]
    assert not close


def test_every_label_is_a_section_of_the_committed_chunks(dataset: RetrievalDataset) -> None:
    lines = (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    assert unknown_labels(dataset.cases, [Chunk.model_validate_json(line) for line in lines]) == []


def test_a_burned_case_must_have_left_the_test_split() -> None:
    """Evaluation §2.4, rule 4: it moves to dev; a copy in test would still be scored."""
    burned = CASE | {"burned_from": "test-001"}
    RetrievalDataset.model_validate({"version": 1, "cases": [burned]})
    with pytest.raises(ValidationError, match="still in test"):
        RetrievalDataset.model_validate({"version": 1, "cases": [burned, CASE | {"id": "test-001", "split": "test"}]})


@pytest.mark.parametrize(
    "review",
    [
        {"id": "test-001", "verdict": "system_error", "reason": "Read from test."},
        {"id": "dev-001", "verdict": "system_error", "reason": "But labels changed.", "added": ["pod-lifecycle#pod-phase"]},
        {"id": "dev-001", "verdict": "incomplete_label", "reason": "Which label?"},
        {"id": "dev-001", "verdict": "system_error", "reason": ""},
    ],
)
def test_a_review_needs_a_dev_case_a_reason_and_labels_that_match(review: dict) -> None:
    with pytest.raises(ValidationError):
        FailureReview.model_validate(review)


CASE = {"id": "dev-001", "split": "dev", "use_case": "UC1", "variant": "literal", "question": "Why?",
        "relevant": ["pod-lifecycle#pod-phase"]}


@pytest.mark.parametrize(
    "change",
    [
        {"relevant": []},                                       # a forgotten label, not an out-of-KB case
        {"use_case": "UC4"},                                    # out of the KB, but labeled
        {"relevant": ["pod-lifecycle:pod-phase:0"]},            # a chunk ID is not a label
        {"relevant": ["pod-lifecycle#pod-phase"] * 2},
        {"split": "test"},
        {"variant": "slang"},
        {"why": "unknown field"},
        {"id": "test-001", "split": "test", "burned_from": "test-002"},     # a burned case belongs to dev
    ],
)
def test_the_schema_rejects_inconsistent_cases(change: dict) -> None:
    RetrievalCase.model_validate(CASE)
    with pytest.raises(ValidationError):
        RetrievalCase.model_validate(CASE | change)
