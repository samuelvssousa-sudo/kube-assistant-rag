"""Metrics and threshold tuning, on outcomes written by hand."""

import pytest
from retrieval_fakes import CHUNKS, make_chunk

from kube_assistant.evals.retrieval_cases import RetrievalCase
from kube_assistant.evals.retrieval_metrics import (
    Outcome,
    coverage_metrics,
    leave_one_out,
    ranking_metrics,
    rare_identifiers,
    tune_coverage,
)
from kube_assistant.retrieval.settings import CoverageSettings
from kube_assistant.schemas.retrieval import Evidence, RetrievalResult, RetrievedChunk

CURRENT = CoverageSettings(tuned_on="dev", min_bm25=5, min_dense=0.5, min_bm25_share=0.5)


def _outcome(
    number: int, relevant: list[str], found: list[str], *, bm25: float = 9.0, dense: float = 0.9, split: str = "dev",
    names: tuple[str, ...] = (),
) -> Outcome:
    """``found``: the `page#anchor` of each result, in order."""
    case = RetrievalCase(
        id=f"{split}-{number:03d}", split=split, use_case="UC1" if relevant else "UC4", variant="literal",
        question="Why?", relevant=tuple(relevant),
    )
    hits = tuple(
        RetrievedChunk(chunk=make_chunk(*label.split("#"), text="x"), rank=rank, score=1.0, bm25_score=1.0,
                       bm25_rank=rank, dense_score=0.5, dense_rank=rank)
        for rank, label in enumerate(found, start=1)
    )
    evidence = Evidence(identifiers=names, best_bm25=bm25, best_bm25_share=0.0, best_dense=dense)
    result = RetrievalResult(query="Why?", coverage_code="some", evidence=evidence, chunks=hits)
    return Outcome(case, result)


def test_recall_and_mrr_by_hand() -> None:
    other = [f"other#x{n}" for n in range(8)]
    metrics = ranking_metrics([
        _outcome(1, ["pods#oom"], ["pods#oom"]),                            # 1st: hit, 1/1
        _outcome(2, ["pods#oom", "pods#restarts"], [other[0], "pods#restarts"]),    # any label counts: 1/2
        _outcome(3, ["pods#oom"], [*other[:5], "pods#oom"]),                # 6th: no hit, but 1/6
        _outcome(4, ["pods#oom"], ["pods#ports", *other]),                  # right page, wrong section
        _outcome(5, [], other),                                            # out of the KB: not counted
    ])
    assert (metrics.cases, metrics.hits, metrics.recall, metrics.page_recall) == (4, 2, 0.5, 0.75)
    assert metrics.mrr == pytest.approx((1 + 1 / 2 + 1 / 6) / 4)


def test_coverage_metrics_by_hand() -> None:
    outcomes = [
        _outcome(1, ["pods#oom"], [], bm25=9, dense=0.9),
        _outcome(2, ["pods#oom"], [], bm25=1, dense=0.2),       # in the KB, blocked
        _outcome(3, [], [], bm25=1, dense=0.1),                 # caught
        _outcome(4, [], [], bm25=9, dense=0.1),                 # one good score is enough to pass
    ]
    m = coverage_metrics(outcomes, CURRENT)
    assert (m.false_none_rate, m.none_recall, m.none_precision) == (0.5, 0.5, 0.5)


def test_tuning_separates_what_can_be_separated() -> None:
    inside = [_outcome(n, ["pods#oom"], [], bm25=10 + n, dense=0.8) for n in range(1, 11)]
    outside = [_outcome(n, [], [], bm25=2, dense=0.5) for n in range(11, 15)]
    best = tune_coverage(inside + outside, CURRENT)
    metrics = coverage_metrics(inside + outside, best)
    assert (metrics.true_none, metrics.false_none) == (4, 0)
    assert (best.min_bm25, best.min_dense) == (2.5, 0.51)       # the lowest that catch all 4


def test_tuning_never_blocks_an_in_kb_question_even_to_catch_many() -> None:
    # Catching the 5 outside would cost one inside.
    inside = [_outcome(n, ["pods#oom"], [], bm25=1 if n == 1 else 9, dense=0.3 if n == 1 else 0.9) for n in range(1, 41)]
    outside = [_outcome(n, [], [], bm25=2, dense=0.4) for n in range(41, 46)]
    metrics = coverage_metrics(inside + outside, tune_coverage(inside + outside, CURRENT))
    assert (metrics.false_none, metrics.true_none) == (0, 0)


def test_thresholds_keep_a_step_of_distance_from_in_kb_questions() -> None:
    # 9.0 would catch the one outside without blocking the one inside, by a hair.
    cases = [_outcome(1, ["pods#oom"], [], bm25=9.04, dense=0.6), _outcome(2, [], [], bm25=8.7, dense=0.6)]
    assert coverage_metrics(cases, tune_coverage(cases, CURRENT)).true_none == 0


def test_a_question_with_an_identifier_does_not_limit_the_thresholds() -> None:
    cases = [
        _outcome(1, ["pods#oom"], [], bm25=1, dense=0.3, names=("OOMKilled",)),
        _outcome(2, [], [], bm25=2, dense=0.4),
    ]
    metrics = coverage_metrics(cases, tune_coverage(cases, CURRENT))
    assert (metrics.false_none, metrics.true_none) == (0, 1)


def test_leave_one_out_judges_each_question_without_having_seen_it() -> None:
    # The weakest inside question is safe only while it is one of the questions tuned on.
    cases = [_outcome(1, ["pods#oom"], [], bm25=3, dense=0.5), _outcome(2, ["pods#oom"], [], bm25=9, dense=0.9),
             _outcome(3, [], [], bm25=5, dense=0.6)]
    assert coverage_metrics(cases, tune_coverage(cases, CURRENT)).false_none == 0
    assert leave_one_out(cases, CURRENT).false_none == 1


def test_tuning_refuses_test_cases() -> None:
    with pytest.raises(ValueError, match="dev split only"):
        tune_coverage([_outcome(1, ["pods#oom"], [], split="test")], CURRENT)


def test_rare_identifiers_are_the_compound_names_of_few_chunks() -> None:
    repeated = [make_chunk("x", f"a{n}", "podIP and Service") for n in range(3)]
    assert rare_identifiers([*CHUNKS, *repeated]) == [
        "CrashLoopBackOff", "ImagePullBackOff", "OOMKilled", "targetPort",
    ]
