"""The retrieval experiments, all on the dev split, and the report they are decided from.

Each experiment is the configured system with one thing changed, so a difference has one cause.
The same index, golden set and settings give the same report (data/retrieval_report.md), except for
the one line with the measured latency.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

import numpy as np

from kube_assistant.evals.retrieval_cases import RetrievalCase, Variant
from kube_assistant.evals.retrieval_metrics import (
    MAX_LATENCY_P95_MS,
    MRR_AT,
    RECALL_AT,
    Outcome,
    coverage_metrics,
    identifier_recall,
    leave_one_out,
    percentile_95,
    ranking_metrics,
    rare_identifiers,
    run_cases,
    tune_coverage,
)
from kube_assistant.evals.retrieval_reviews import FailureReview, Verdict, labels_first_written
from kube_assistant.retrieval.embedder import Embedder
from kube_assistant.retrieval.index import SearchIndex
from kube_assistant.retrieval.search import Retriever
from kube_assistant.retrieval.settings import RetrievalSettings


class CachedEmbedder:
    """Embeds each text once: the experiments ask the same questions again and again."""

    def __init__(self, embedder: Embedder) -> None:
        self._embedder = embedder
        self._vectors: dict[str, np.ndarray] = {}

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        missing = [text for text in dict.fromkeys(texts) if text not in self._vectors]
        if missing:
            self._vectors.update(zip(missing, self._embedder.embed(missing), strict=True))
        return np.array([self._vectors[text] for text in texts])


@dataclass(frozen=True)
class Experiment:
    decision: str
    name: str
    settings: RetrievalSettings
    split_long_code: bool = False           # search the chunks of experiment D12 (a)


@dataclass(frozen=True)
class ExperimentResult:
    experiment: Experiment
    outcomes: list[Outcome]
    identifier_recall: float


def experiments(base: RetrievalSettings) -> list[Experiment]:
    """The configured system first, then one change at a time. A change that changes nothing is left out."""

    def change(section: str, **values: object) -> RetrievalSettings:
        return base.model_copy(update={section: getattr(base, section).model_copy(update=values)})

    rows = [Experiment("D15", name, change("fusion", method=method))
            for method, name in (("bm25", BM25_ONLY), ("dense", EMBEDDINGS_ONLY))]
    rows += [Experiment("D15", f"Hybrid, weighted sum ({weight:.1f} embeddings)",
                        change("fusion", method="weighted", dense_weight=weight)) for weight in (0.3, 0.5, 0.7)]
    rows += [Experiment("D15", f"Hybrid, RRF reading {depth} of each list",
                        change("fusion", method="rrf", candidates=depth)) for depth in (10, 20, 50)]
    rows += [Experiment("D14", f"Compounds `{compounds}`, stopwords {'dropped' if stopwords else 'kept'}",
                        change("tokenizer", compounds=compounds, stopwords=stopwords))
             for compounds in ("split", "keep", "both") for stopwords in (False, True)]
    rows += [Experiment("D13", f"{'With' if text else 'Without'} the question instruction",
                        change("embedding", query_instruction=text)) for text in (DEFAULT_INSTRUCTION, "")]
    return [
        Experiment("-", CONFIGURED, base),
        *(row for row in rows if row.settings != base),
        Experiment("D12", "Long code blocks split (a)", base, split_long_code=True),
    ]


CONFIGURED = "**Configured system**"
BM25_ONLY = "BM25 only"
EMBEDDINGS_ONLY = "Embeddings only"
NOT_REVIEWED = "**Not reviewed yet.** Add a verdict to `evals/datasets/retrieval_reviews.yaml`."
# The instruction the model card gives for short questions.
DEFAULT_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def run_experiments(
    rows: Iterable[Experiment], index: SearchIndex, split_index: SearchIndex, embedder: Embedder,
    cases: Sequence[RetrievalCase],
) -> list[ExperimentResult]:
    embedder = CachedEmbedder(embedder)
    identifiers = rare_identifiers(index.chunks)
    results = []
    for row in rows:
        searched = (split_index if row.split_long_code else index).retokenized(row.settings.tokenizer)
        retriever = Retriever(searched, embedder, row.settings)
        results.append(ExperimentResult(row, run_cases(retriever, cases), identifier_recall(retriever, identifiers)))
    return results


# --- report ------------------------------------------------------------------------------------

def experiments_table(results: Iterable[ExperimentResult]) -> str:
    lines = [
        f"| Decision | Experiment | Recall@{RECALL_AT} | Page Recall@{RECALL_AT} | MRR@{MRR_AT} "
        f"| Pasted text@{RECALL_AT} | Rare identifiers@{RECALL_AT} |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        m = ranking_metrics(result.outcomes)
        pasted = ranking_metrics(o for o in result.outcomes if o.case.variant is Variant.PASTED)
        lines.append(
            f"| {result.experiment.decision} | {result.experiment.name} | {_percent(m.recall)} ({m.hits}/{m.cases}) "
            f"| {_percent(m.page_recall)} | {m.mrr:.3f} | {_percent(pasted.recall)} ({pasted.hits}/{pasted.cases}) "
            f"| {_percent(result.identifier_recall)} |"
        )
    return "\n".join(lines)


def render_report(
    results: Sequence[ExperimentResult], index: SearchIndex, reviews: Mapping[str, FailureReview],
    latencies: Sequence[float],
) -> str:
    """``results`` starts with the configured system; ``latencies`` are its searches, in ms."""
    configured = results[0]
    settings, outcomes = configured.experiment.settings, configured.outcomes
    in_kb = [outcome for outcome in outcomes if outcome.case.in_kb]
    sections = [
        _header(settings, index, outcomes),
        _latency_section(latencies),
        "## Experiments\n\nEach row is the configured system with one change. *Pasted text*: Recall on the questions that are a log,\n"
        "an event or a command output, written by hand. *Rare identifiers*: how often a question that\n"
        f"names a field or reason written in only one or two chunks ({len(rare_identifiers(index.chunks))} of them) "
        "finds such a chunk: a\ngenerated probe for exact words, which favors BM25 by design: read it after the pasted text.\n\n" + experiments_table(results),
        _coverage_section(outcomes, settings),
        "## By variant\n\n" + _breakdown(in_kb, "Variant", lambda case: case.variant.value),
        "## By use case\n\n" + _breakdown(in_kb, "Use case", lambda case: case.use_case),
        _failures_section([outcome for outcome in in_kb if not outcome.is_hit], reviews),
        _corrections_section(results, reviews),
    ]
    return "\n\n".join(sections) + "\n"


def _header(settings: RetrievalSettings, index: SearchIndex, outcomes: Sequence[Outcome]) -> str:
    in_kb = sum(outcome.case.in_kb for outcome in outcomes)
    tokenizer, fusion = settings.tokenizer, settings.fusion
    return f"""# Retrieval report

Generated by `python -m kube_assistant.retrieval experiments`; do not edit.

> **Dev split: these numbers guided the decisions, so they are optimistic.** They are not results
> of the project. The test split is held out until a milestone (docs/03-evaluation.md §2.4).
> With {in_kb} questions, one question is {_percent(1 / in_kb)}: small differences prove nothing.

- **Questions:** {in_kb} in the knowledge base, {len(outcomes) - in_kb} out of it.
- **Chunks:** {len(index.chunks)} (`data/chunks.jsonl`, sha256 `{index.chunks_sha256[:12]}`).
- **Model:** {settings.embedding.repository}@{settings.embedding.revision[:12]}, question instruction \
{"on" if settings.embedding.query_instruction else "off"}.
- **Configured:** fusion `{fusion.method}` (reading {fusion.candidates} of each list), compounds `{tokenizer.compounds}`, stopwords \
{"dropped" if tokenizer.stopwords else "kept"}, BM25 k1 {settings.bm25.k1}, b {settings.bm25.b}."""


def _coverage_section(outcomes: Sequence[Outcome], settings: RetrievalSettings) -> str:
    lines = [
        "## Coverage signal (D16)",
        "",
        "`none` when the question names no identifier of the base (`OOMKilled`), and the best BM25 score and the",
        "best cosine are both below their thresholds. A BM25 score of at least "
        f"{settings.coverage.min_bm25_share:.0%} of the highest the question",
        "could have is also enough, for questions of one or two words. *Leave-one-out*: each question judged by",
        "thresholds tuned without it, the estimate for new questions.",
        "",
        "| Thresholds | BM25 | Cosine | Out of KB, `none` | In KB, `none` by mistake | Precision of `none` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    best = tune_coverage(outcomes, settings.coverage)
    for name, bm25, dense, m in (
        ("Configured", settings.coverage.min_bm25, settings.coverage.min_dense,
         coverage_metrics(outcomes, settings.coverage)),
        ("Tuned on dev", best.min_bm25, best.min_dense, coverage_metrics(outcomes, best)),
        ("Leave-one-out", "-", "-", leave_one_out(outcomes, settings.coverage)),
    ):
        lines.append(
            f"| {name} | {bm25} | {dense} | {_percent(m.none_recall)} ({m.true_none}/{m.out_of_kb}) "
            f"| {_percent(m.false_none_rate)} ({m.false_none}/{m.in_kb}) | {_percent(m.none_precision)} |"
        )
    wrong = [outcome for outcome in outcomes if outcome.case.in_kb == (outcome.result.coverage_code == "none")]
    lines += ["", "Questions with the wrong signal, with the configured thresholds:", ""]
    lines += [
        f"- `{o.case.id}` ({'in' if o.case.in_kb else 'out of'} KB, said `{o.result.coverage_code}`; "
        f"BM25 {o.result.evidence.best_bm25:.2f}, {o.result.evidence.best_bm25_share:.0%} of the possible, cosine {o.result.evidence.best_dense:.3f}): {_one_line(o.case.question)}"
        for o in wrong
    ] or ["- none"]
    return "\n".join(lines)


def _breakdown(outcomes: Sequence[Outcome], title: str, key: Callable[[RetrievalCase], str]) -> str:
    lines = [f"| {title} | Questions | Recall@{RECALL_AT} | MRR@{MRR_AT} |", "|---|---:|---:|---:|"]
    for group in sorted({key(outcome.case) for outcome in outcomes}, key=lambda name: (len(name), name)):
        m = ranking_metrics(outcome for outcome in outcomes if key(outcome.case) == group)
        lines.append(f"| {group} | {m.cases} | {_percent(m.recall)} ({m.hits}/{m.cases}) | {m.mrr:.3f} |")
    return "\n".join(lines)


def _latency_section(latencies: Sequence[float]) -> str:
    p95 = percentile_95(latencies)
    return (
        "## Latency\n\nOne search, with the index and the model loaded, on the machine that wrote this report. The criterion is a\n"
        f"p95 under {MAX_LATENCY_P95_MS} ms. This is the only line that changes from one run to the next:\n\n"
        f"- p95 **{p95:.0f} ms**, median {np.median(latencies):.0f} ms, {len(latencies)} searches: "
        f"{'meets' if p95 < MAX_LATENCY_P95_MS else '**misses**'} the criterion."
    )


def _corrections_section(results: Sequence[ExperimentResult], reviews: Mapping[str, FailureReview]) -> str:
    corrected = [review for review in reviews.values() if review.verdict is Verdict.INCOMPLETE_LABEL]
    lines = [
        f"## Corrected labels ({len(corrected)})",
        "",
        "Failures where a section in the first 5 also answered, and the golden set didn't list it. The criterion is in",
        "`evals/datasets/retrieval_reviews.yaml`. Only failures of the configured system were reviewed, so corrections can",
        "only raise its number, and they favor it over the others. **To compare the searches (D15), read the labels as first",
        "written:**",
        "",
        f"| Search | Recall@{RECALL_AT}, first written | Pasted text, first written | Recall@{RECALL_AT}, corrected |",
        "|---|---:|---:|---:|",
    ]
    for result in results:
        if result.experiment.name not in (CONFIGURED, BM25_ONLY, EMBEDDINGS_ONLY):
            continue
        before = [replace(o, case=labels_first_written(o.case, reviews)) for o in result.outcomes]
        rates = (
            ranking_metrics(before),
            ranking_metrics(o for o in before if o.case.variant is Variant.PASTED),
            ranking_metrics(result.outcomes),
        )
        cells = " | ".join(f"{_percent(m.recall)} ({m.hits}/{m.cases})" for m in rates)
        lines.append(f"| {result.experiment.name} | {cells} |")
    lines += ["", *(f"- `{review.id}`: {review.reason}" for review in corrected)]
    return "\n".join(lines).rstrip()


def _failures_section(failures: Sequence[Outcome], reviews: Mapping[str, FailureReview]) -> str:
    parts = [f"## Failed questions ({len(failures)})", f"No relevant section in the first {RECALL_AT} chunks."]
    for outcome in failures:
        rank, review = outcome.section_rank, reviews.get(outcome.case.id)
        lines = [
            f"### {outcome.case.id}: {_one_line(outcome.case.question)}",
            "",
            f"{outcome.case.use_case}, {outcome.case.variant.value}. Relevant: "
            + ", ".join(f"`{label}`" for label in outcome.case.relevant)
            + f". First hit: {f'rank {rank}' if rank else f'not in the first {MRR_AT}'}.",
            "",
            f"**{review.verdict.value.replace('_', ' ').capitalize()}.** {review.reason}" if review else NOT_REVIEWED,
            "",
        ]
        lines += [
            f"{hit.rank}. `{hit.chunk.chunk_id}` (BM25 {hit.bm25_score:.2f}, rank {hit.bm25_rank or '-'}; "
            f"cosine {hit.dense_score:.3f}, rank {hit.dense_rank or '-'})"
            for hit in outcome.result.chunks[:RECALL_AT]
        ]
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def _one_line(question: str) -> str:
    return " ".join(question.split())


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"
