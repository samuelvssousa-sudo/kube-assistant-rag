"""Verdicts on failed dev questions (``evals/datasets/retrieval_reviews.yaml``).

Correcting a label after seeing the search is allowed on dev only, and only on the record: each
correction says why, and the report shows the metric with and without them.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.evals.retrieval_cases import RetrievalCase
from kube_assistant.evals.splits import check_unique_ids
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class Verdict(StrEnum):
    SYSTEM_ERROR = "system_error"
    INCOMPLETE_LABEL = "incomplete_label"


class FailureReview(StrictModel):
    id: str = Field(pattern=r"^dev-\d{3}$")             # never a test case (evaluation §2.4)
    verdict: Verdict
    reason: str = Field(min_length=1)
    added: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _labels_match_the_verdict(self) -> FailureReview:
        if bool(self.added) != (self.verdict is Verdict.INCOMPLETE_LABEL):
            raise ValueError(f"case {self.id!r}: `added` goes with {Verdict.INCOMPLETE_LABEL.value}, and only with it")
        return self


class FailureReviews(StrictModel):
    version: Literal[1]
    reviews: tuple[FailureReview, ...]

    @model_validator(mode="after")
    def _unique_ids(self) -> FailureReviews:
        check_unique_ids(review.id for review in self.reviews)
        return self

    def by_id(self) -> dict[str, FailureReview]:
        return {review.id: review for review in self.reviews}


def load_failure_reviews(path: Path) -> FailureReviews:
    return load_yaml_model(path, FailureReviews)


def unmatched_reviews(reviews: Mapping[str, FailureReview], cases: Iterable[RetrievalCase]) -> list[str]:
    """Reviews that the golden set doesn't reflect: an unknown case, or an added label it doesn't have."""
    relevant = {case.id: set(case.relevant) for case in cases}
    return [
        f"{review.id}: {'unknown case' if review.id not in relevant else 'labels not in the golden set'}"
        for review in reviews.values()
        if not set(review.added) <= relevant.get(review.id, set()) or review.id not in relevant
    ]


def labels_first_written(case: RetrievalCase, reviews: Mapping[str, FailureReview]) -> RetrievalCase:
    """The case without the labels that a review added."""
    added = reviews[case.id].added if case.id in reviews else ()
    return case.model_copy(update={"relevant": tuple(label for label in case.relevant if label not in added)})
