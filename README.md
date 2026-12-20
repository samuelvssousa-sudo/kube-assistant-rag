# kube-assistant-rag

A Kubernetes assistant for application developers who are not cluster specialists: answers grounded
in the official documentation (RAG), with deterministic safety rules for the commands it suggests.
It only suggests commands; it never runs them or connects to a cluster.

> **Status: in development.** The command risk classifier and the documentation ingestion work.
> Retrieval, memory, the LLM layer and the chat interface are not built yet, so the assistant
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
