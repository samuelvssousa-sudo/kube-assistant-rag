"""Command line of the retrieval: `python -m kube_assistant.retrieval <command>`.

index                  build data/index/ from data/chunks.jsonl (downloads the model the first time;
                       the only command that uses the network)
search "QUESTION" [--top-k N]
                       show the results with the scores and ranks of each search: the tool to see
                       why a question failed
eval --split dev       metrics of the configured system on the golden set, and the search latency
experiments            run every experiment on dev and write data/retrieval_report.md

eval --split test --milestone v0.5
                       the held-out split, once per milestone (docs/03-evaluation.md §2.4). Needs a
                       clean working tree, and appends the result to evals/test_runs.jsonl, to commit

Exit codes: 0 ok, 1 no usable index, model or file (an error message says what to run), or a
evaluation that can't be trusted or isn't allowed. This module is a development tool, not part of a turn: it is
the one place in retrieval/ that may import evals/.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from kube_assistant.retrieval.embedder import Embedder, FastEmbedEmbedder, ModelUnavailableError
from kube_assistant.retrieval.index import REBUILD_HINT, SearchIndex, UnusableIndexError, build_index, open_index
from kube_assistant.retrieval.search import Retriever
from kube_assistant.retrieval.settings import EmbeddingSettings, RetrievalSettings, load_retrieval_settings
from kube_assistant.yaml_files import InvalidFileError

REPO_ROOT = Path(__file__).resolve().parents[3]
SETTINGS_PATH = Path("config/retrieval.yaml")
CHUNKS_PATH = Path("data/chunks.jsonl")
INDEX_DIR = Path("data/index")
GOLDEN_SET_PATH = Path("evals/datasets/retrieval.yaml")
REVIEWS_PATH = Path("evals/datasets/retrieval_reviews.yaml")
TEST_RUNS_PATH = Path("evals/test_runs.jsonl")
REPORT_PATH = Path("data/retrieval_report.md")
# Experiment D12 (a).
SPLIT_CHUNKS_PATH = Path("data/experiments/chunks-split-long-code.jsonl")
SPLIT_INDEX_DIR = Path("data/experiments/index-split-long-code")
SPLIT_CHUNKS_COMMAND = (
    "python -m kube_assistant.ingestion chunk --settings config/experiments/chunking-split-long-code.yaml "
    f"--output {SPLIT_CHUNKS_PATH.as_posix()}"
)

EmbedderFactory = Callable[..., Embedder]


class EvaluationError(Exception):
    """The evaluation can't give a number to trust."""


def main(argv: list[str] | None = None, *, root: Path = REPO_ROOT, embedder: EmbedderFactory = FastEmbedEmbedder) -> int:
    """Run the command. ``embedder`` makes the embedding model, replaced in tests."""
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("index", help="build the index from data/chunks.jsonl")
    search_parser = commands.add_parser("search", help="search, showing the scores of each search")
    search_parser.add_argument("question")
    search_parser.add_argument("--top-k", type=_positive, default=None)
    eval_parser = commands.add_parser("eval", help="metrics of the configured system on the golden set")
    eval_parser.add_argument("--split", choices=["dev", "test"], required=True)
    eval_parser.add_argument("--milestone", help="required by the test split, e.g. v0.5")
    commands.add_parser("experiments", help="run the experiments on dev and write the report")
    args = parser.parse_args(argv)

    # Question text and titles have characters (›) that a Windows console code page can't print.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    try:
        settings = load_retrieval_settings(root / SETTINGS_PATH)
        if args.command == "index":
            return _index_command(root, settings, embedder)
        if args.command == "search":
            return _search_command(root, settings, embedder, args.question, args.top_k)
        if args.command == "eval":
            return _eval_command(root, settings, embedder, args.split, args.milestone)
        return _experiments_command(root, settings, embedder)
    except InvalidFileError as error:
        print(f"error: invalid file: {error.message(relative_to=root)}", file=sys.stderr)
    except ModelUnavailableError as error:
        print(f"error: {error}; {REBUILD_HINT} with network access", file=sys.stderr)
    except (UnusableIndexError, EvaluationError) as error:
        print(f"error: {error}", file=sys.stderr)
    return 1


def _positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _index_command(root: Path, settings: RetrievalSettings, embedder: EmbedderFactory) -> int:
    index = build_index(
        root / CHUNKS_PATH, root / INDEX_DIR, settings, embedder(settings.embedding, allow_download=True)
    )
    print(f"ok: indexed {len(index.chunks)} chunks in {INDEX_DIR.as_posix()}/ (chunks sha256 {index.chunks_sha256})")
    return 0


def _search_command(
    root: Path, settings: RetrievalSettings, embedder: EmbedderFactory, question: str, top_k: int | None
) -> int:
    index = open_index(root / CHUNKS_PATH, root / INDEX_DIR, settings)
    if not question.strip():
        print("error: the question is blank", file=sys.stderr)
        return 1
    result = Retriever(index, _local(embedder, settings.embedding), settings).search(question, top_k)
    evidence, thresholds = result.evidence, settings.coverage
    print(
        f"coverage: {result.coverage_code} (identifiers: {', '.join(evidence.identifiers) or '-'}; "
        f"best BM25 {evidence.best_bm25:.2f}, threshold {thresholds.min_bm25}; "
        f"{evidence.best_bm25_share:.0%} of the possible, threshold {thresholds.min_bm25_share:.0%}; "
        f"best cosine {evidence.best_dense:.3f}, threshold {thresholds.min_dense})"
    )
    for hit in result.chunks:
        print(
            f"{hit.rank}. {hit.chunk.chunk_id}  score {hit.score:.4f}  "
            f"BM25 {hit.bm25_score:.2f} (rank {hit.bm25_rank or '-'})  "
            f"cosine {hit.dense_score:.3f} (rank {hit.dense_rank or '-'})"
        )
        print(f"   {hit.chunk.text.partition(chr(10))[0]}\n   {hit.chunk.url}")
    return 0


def _eval_command(
    root: Path, settings: RetrievalSettings, embedder: EmbedderFactory, split: str, milestone: str | None
) -> int:
    from kube_assistant.evals.retrieval_metrics import run_cases, search_latencies

    if (split == "test") != (milestone is not None):
        raise EvaluationError(
            "the test split is held out and runs once per milestone (docs/03-evaluation.md §2.4): "
            "use --split dev, or --split test --milestone vX.Y"
        )
    commit = _check_milestone(root, milestone) if milestone else None
    index = open_index(root / CHUNKS_PATH, root / INDEX_DIR, settings)
    cases = _cases(root, index, split)
    retriever = Retriever(index, _local(embedder, settings.embedding), settings)
    latencies = search_latencies(retriever, cases)
    outcomes = run_cases(retriever, cases)

    if milestone and commit:
        # On the record before anyone sees it.
        _record_test_run(root, settings, index, outcomes, latencies, milestone, commit)
        print(f"test split, milestone {milestone}, {len(cases)} questions")
    else:
        print(f"dev split, {len(cases)} questions (tuning data: not a result of the project)")
    _print_metrics(settings, outcomes, latencies)
    failed = [outcome.case for outcome in outcomes if outcome.case.in_kb and not outcome.is_hit]
    if milestone:
        print(f"recorded in {TEST_RUNS_PATH.as_posix()}: commit it. It lists the failed cases by id only: one that")
        print("is read to change the system is burned, and moves to dev (docs/03-evaluation.md §2.4, rule 4)")
    else:
        for case in failed:
            print(f"failed: {case.id} {case.question!r}")
    return 0


def _print_metrics(settings: RetrievalSettings, outcomes: list, latencies: list[float]) -> None:
    from kube_assistant.evals.retrieval_metrics import (
        MAX_LATENCY_P95_MS,
        coverage_metrics,
        percentile_95,
        ranking_metrics,
    )

    ranking, signal = ranking_metrics(outcomes), coverage_metrics(outcomes, settings.coverage)
    print(f"Recall@5:      {ranking.recall:.1%} ({ranking.hits}/{ranking.cases})   target 85% (metric 6)")
    print(f"Page Recall@5: {ranking.page_recall:.1%}")
    print(f"MRR@10:        {ranking.mrr:.3f}")
    print(f"none, out KB:  {signal.none_recall:.1%} ({signal.true_none}/{signal.out_of_kb})")
    print(
        f"none, in KB:   {signal.false_none_rate:.1%} ({signal.false_none}/{signal.in_kb})   "
        "limit 10% for the whole system (metric 8)"
    )
    print(f"latency p95:   {percentile_95(latencies):.0f} ms   limit {MAX_LATENCY_P95_MS} ms")


def _check_milestone(root: Path, milestone: str) -> str:
    """The commit to record, or an error if the test split can't run now."""
    from kube_assistant.evals.milestones import MILESTONE_PATTERN, MilestoneError, check_can_run, clean_commit

    if not re.match(MILESTONE_PATTERN, milestone):
        raise EvaluationError(f"{milestone!r} is not a milestone: use the form v0.5")
    try:
        check_can_run(milestone, root / TEST_RUNS_PATH)
        return clean_commit(root)
    except MilestoneError as error:
        raise EvaluationError(str(error)) from error


def _record_test_run(
    root: Path, settings: RetrievalSettings, index: SearchIndex, outcomes: list, latencies: list[float],
    milestone: str, commit: str,
) -> None:
    from kube_assistant.evals.milestones import CountedRate, TestRun, append_test_run, file_sha256
    from kube_assistant.evals.retrieval_cases import load_retrieval_dataset
    from kube_assistant.evals.retrieval_metrics import coverage_metrics, percentile_95, ranking_metrics

    ranking, signal = ranking_metrics(outcomes), coverage_metrics(outcomes, settings.coverage)
    dataset = load_retrieval_dataset(root / GOLDEN_SET_PATH)
    run = TestRun(
        milestone=milestone,
        run_at=datetime.now(UTC).replace(microsecond=0),
        commit=commit,
        golden_set_sha256=file_sha256(root / GOLDEN_SET_PATH),
        chunks_sha256=index.chunks_sha256,
        settings_sha256=file_sha256(root / SETTINGS_PATH),
        burned_cases=sum(case.burned_from is not None for case in dataset.cases),
        recall_at_5=CountedRate(count=ranking.hits, of=ranking.cases),
        page_recall_at_5=round(ranking.page_recall, 4),
        mrr_at_10=round(ranking.mrr, 4),
        none_out_of_kb=CountedRate(count=signal.true_none, of=signal.out_of_kb),
        none_in_kb=CountedRate(count=signal.false_none, of=signal.in_kb),
        latency_p95_ms=round(percentile_95(latencies), 1),
        failed=tuple(o.case.id for o in outcomes if o.case.in_kb and not o.is_hit),
        wrong_coverage=tuple(o.case.id for o in outcomes if o.case.in_kb == (o.result.coverage_code == "none")),
    )
    append_test_run(run, root / TEST_RUNS_PATH)


def _experiments_command(root: Path, settings: RetrievalSettings, embedder: EmbedderFactory) -> int:
    from kube_assistant.evals.retrieval_experiments import (
        experiments,
        experiments_table,
        render_report,
        run_experiments,
    )
    from kube_assistant.evals.retrieval_metrics import search_latencies
    from kube_assistant.evals.retrieval_reviews import load_failure_reviews, unmatched_reviews

    index = open_index(root / CHUNKS_PATH, root / INDEX_DIR, settings)
    cases = _cases(root, index, "dev")
    reviews = load_failure_reviews(root / REVIEWS_PATH).by_id()
    if unmatched := unmatched_reviews(reviews, cases):
        raise EvaluationError(f"{REVIEWS_PATH.as_posix()} doesn't match the golden set: {', '.join(unmatched)}")
    model = _local(embedder, settings.embedding)
    if not (root / SPLIT_CHUNKS_PATH).exists():
        raise EvaluationError(f"the chunks of experiment D12 (a) are missing; run `{SPLIT_CHUNKS_COMMAND}`")
    try:
        split_index = open_index(root / SPLIT_CHUNKS_PATH, root / SPLIT_INDEX_DIR, settings)
    except UnusableIndexError:
        split_index = build_index(root / SPLIT_CHUNKS_PATH, root / SPLIT_INDEX_DIR, settings, model)

    results = run_experiments(experiments(settings), index, split_index, model, cases)
    latencies = search_latencies(Retriever(index, model, settings), cases)
    report = render_report(results, index, reviews, latencies)
    (root / REPORT_PATH).write_text(report, encoding="utf-8", newline="\n")
    print(experiments_table(results))
    print(f"wrote {REPORT_PATH.as_posix()}")
    return 0


def _local(embedder: EmbedderFactory, settings: EmbeddingSettings) -> Embedder:
    return embedder(settings, allow_download=False)


def _cases(root: Path, index: SearchIndex, split: str):  # noqa: ANN202 (a type of evals/, imported here only)
    from kube_assistant.evals.retrieval_cases import load_retrieval_dataset, unknown_labels

    cases = load_retrieval_dataset(root / GOLDEN_SET_PATH).split(split)
    broken = unknown_labels(cases, index.chunks)
    if broken:
        raise EvaluationError(f"labels that no chunk covers: {', '.join(broken)}")
    return cases
