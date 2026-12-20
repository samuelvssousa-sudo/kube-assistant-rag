# kube-assistant-rag

A Kubernetes assistant for application developers who are not cluster specialists: answers grounded
in the official documentation (RAG), with deterministic safety rules for the commands it suggests.
It only suggests commands; it never runs them or connects to a cluster.

> **Status: in development.** The command risk classifier, the documentation ingestion and the
> retrieval work. Memory, the LLM layer and the chat interface are not built yet, so the assistant
> can't answer questions for now.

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
change, over 46 questions that the knowledge base covers.

**These are dev split numbers:** they guided the decisions, so they are optimistic, and one question
is 2.2 points. The test split has not been run. *Rare identifiers* is a generated probe: how often a
question that names a field or reason written in only one or two chunks finds such a chunk.

| Decision | Experiment | Recall@5 | Page Recall@5 | MRR@10 | Rare identifiers@5 |
|---|---|---:|---:|---:|---:|
| - | **Configured system** | 91.3% (42/46) | 100.0% | 0.756 | 94.6% |
| D15 | BM25 only | 65.2% (30/46) | 93.5% | 0.560 | 93.1% |
| D15 | Embeddings only | 93.5% (43/46) | 100.0% | 0.791 | 37.9% |
| D15 | Hybrid, weighted sum (0.3 embeddings) | 78.3% (36/46) | 97.8% | 0.625 | 94.1% |
| D15 | Hybrid, weighted sum (0.5 embeddings) | 80.4% (37/46) | 97.8% | 0.687 | 95.6% |
| D15 | Hybrid, weighted sum (0.7 embeddings) | 87.0% (40/46) | 100.0% | 0.746 | 87.7% |
| D15 | Hybrid, RRF reading 10 of each list | 89.1% (41/46) | 100.0% | 0.757 | 95.1% |
| D15 | Hybrid, RRF reading 50 of each list | 87.0% (40/46) | 97.8% | 0.747 | 62.6% |
| D14 | Compounds `split`, stopwords kept | 82.6% (38/46) | 100.0% | 0.718 | 53.2% |
| D14 | Compounds `split`, stopwords dropped | 89.1% (41/46) | 100.0% | 0.737 | 91.1% |
| D14 | Compounds `keep`, stopwords kept | 84.8% (39/46) | 100.0% | 0.752 | 48.3% |
| D14 | Compounds `both`, stopwords kept | 89.1% (41/46) | 100.0% | 0.745 | 82.8% |
| D14 | Compounds `both`, stopwords dropped | 91.3% (42/46) | 100.0% | 0.751 | 79.8% |
| D13 | Without the question instruction | 89.1% (41/46) | 100.0% | 0.733 | 95.1% |
| D12 | Long code blocks split (a) | 91.3% (42/46) | 100.0% | 0.750 | 94.6% |

Embeddings alone do slightly better on these questions, but miss most exact names; the hybrid is
chosen for both. The reasons are decisions D12 to D16 in the [architecture](docs/02-architecture.md),
and the failed questions are in the [full report](data/retrieval_report.md).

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
