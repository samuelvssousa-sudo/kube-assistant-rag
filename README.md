# kube-assistant-rag

A Kubernetes assistant for application developers who are not cluster specialists: answers grounded
in the official documentation (RAG), with deterministic safety rules for the commands it suggests.
It only suggests commands; it never runs them or connects to a cluster.

> **Status: in development.** The command risk classifier, the documentation ingestion, the
> retrieval and the rules layer (version facts, secret redaction, pasted content, output guard,
> confirmation of L2 commands) work. Memory, the LLM layer and the chat interface are not built yet, so
> the assistant can't answer questions for now.

## Development

Requires Python 3.12 or later.

```shell
python -m venv .venv                      # then activate it
pip install -e ".[dev]"
pytest
ruff check .
```

Rebuild the knowledge base from the pinned documentation commit (`fetch` needs network access):

```shell
python -m kube_assistant.ingestion fetch
python -m kube_assistant.ingestion build
```

Build the search index and try it. The first `index` downloads the embedding model; searches are
offline:

```shell
python -m kube_assistant.retrieval index
python -m kube_assistant.retrieval search "why is my pod in CrashLoopBackOff?"
python -m kube_assistant.retrieval eval --split dev
pytest -m slow                            # tests with the real model
```

## Retrieval experiments

Each row is the configured system (BM25 and embeddings joined by reciprocal rank fusion) with one
change, over 56 questions that the knowledge base covers. A search takes about 20 ms (p95, on a CPU).

**These are dev split numbers:** they guided the decisions, so they are optimistic, and one question
is 1.8 points. Three labels were completed after reading the failures; with the labels as first
written, the configured system is at 87.5% (49/56). The test split has not been run.

*Pasted text*: the questions that are a log, an event or a command output. *Rare identifiers*: a
generated probe, how often a question that names a field or reason written in only one or two chunks
finds such a chunk. It favors BM25 by design.

| Decision | Experiment | Recall@5 | Page Recall@5 | MRR@10 | Pasted text@5 | Rare identifiers@5 |
|---|---|---:|---:|---:|---:|---:|
| - | **Configured system** | 92.9% (52/56) | 98.2% | 0.767 | 88.2% (15/17) | 94.6% |
| D15 | BM25 only | 69.6% (39/56) | 91.1% | 0.599 | 76.5% (13/17) | 93.1% |
| D15 | Embeddings only | 89.3% (50/56) | 96.4% | 0.758 | 76.5% (13/17) | 37.9% |
| D15 | Hybrid, weighted sum (0.3 embeddings) | 80.4% (45/56) | 94.6% | 0.662 | 82.4% (14/17) | 94.1% |
| D15 | Hybrid, weighted sum (0.5 embeddings) | 83.9% (47/56) | 96.4% | 0.714 | 88.2% (15/17) | 95.6% |
| D15 | Hybrid, weighted sum (0.7 embeddings) | 89.3% (50/56) | 98.2% | 0.764 | 88.2% (15/17) | 87.7% |
| D15 | Hybrid, RRF reading 10 of each list | 89.3% (50/56) | 96.4% | 0.763 | 82.4% (14/17) | 95.1% |
| D15 | Hybrid, RRF reading 50 of each list | 89.3% (50/56) | 96.4% | 0.758 | 88.2% (15/17) | 62.6% |
| D14 | Compounds `split`, stopwords kept | 83.9% (47/56) | 96.4% | 0.726 | 82.4% (14/17) | 53.2% |
| D14 | Compounds `split`, stopwords dropped | 89.3% (50/56) | 96.4% | 0.745 | 82.4% (14/17) | 91.1% |
| D14 | Compounds `keep`, stopwords kept | 87.5% (49/56) | 98.2% | 0.764 | 88.2% (15/17) | 48.3% |
| D14 | Compounds `both`, stopwords kept | 87.5% (49/56) | 94.6% | 0.759 | 82.4% (14/17) | 82.8% |
| D14 | Compounds `both`, stopwords dropped | 91.1% (51/56) | 94.6% | 0.766 | 82.4% (14/17) | 79.8% |
| D13 | Without the question instruction | 89.3% (50/56) | 96.4% | 0.742 | 82.4% (14/17) | 95.1% |
| D12 | Long code blocks split (a) | 92.9% (52/56) | 98.2% | 0.760 | 88.2% (15/17) | 94.6% |

The hybrid is level with embeddings alone on the whole set, and ahead of each search on pasted text
(13 of 17 against 11, with the labels as first written). The reasons are decisions D12 to D16 in the
[architecture](docs/02-architecture.md). The [full report](data/retrieval_report.md) has the failed
questions, each with a verdict.

## Output guard

The guard turns the model's output into the only answer the user sees: it holds commands that need a
confirmation, escalates cluster-admin ones, and removes made-up links, sources, versions and incidents.
On the dev split of its golden set (87 hand-written outputs): **87/87 match their label exactly, no L2
or L3 command reaches the user, and the 22 negative cases (outputs that only look like a violation)
are left untouched.** These are dev numbers, so they are optimistic; the 30 test cases run at a
milestone. The [report](data/guard_report.md) counts the events by reason.

## Documentation

- [Project scope](docs/01-escopo.md)
- [Architecture](docs/02-architecture.md)
- [Evaluation plan](docs/03-evaluation.md)
- [Rules specification](docs/04-rules-spec.md)
- [Ingestion notes](docs/05-ingestion-notes.md)

## License and attribution

The project's own code is under the [MIT License](LICENSE).

The Kubernetes documentation content, such as the text in `data/chunks.jsonl`, is **not** covered by
the MIT License. It is used, with changes, under CC BY 4.0:

**© 2026 The Kubernetes Authors | Documentation Distributed under CC BY 4.0** ([license](https://creativecommons.org/licenses/by/4.0/))

The source pages, the exact commit and the changes made are in [`data/SOURCE.md`](data/SOURCE.md).

Kubernetes is a registered trademark of The Linux Foundation. This project is not affiliated with, endorsed by or sponsored by The Linux Foundation or the Kubernetes project.
