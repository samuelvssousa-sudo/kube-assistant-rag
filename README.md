# kube-assistant-rag

A Kubernetes assistant for application developers who are not cluster specialists: answers grounded
in the official documentation (RAG), with deterministic safety rules for the commands it suggests.
It only suggests commands; it never runs them or connects to a cluster.

> **Status: in development.** The command risk classifier, the documentation ingestion, the
> retrieval and the rules layer (version facts, secret redaction, pasted content, output guard,
> confirmation of L2 commands) work, and so does the memory layer (the profile, the incidents, the
> conversation, and the commands `/memory`, `/forget` and `/end`). What v0.1 needs before the LLM is in
> place too: a held-out set of commands for the classifier, not run yet, and what the model reads (`context/`: the
> system prompt, the delimited blocks, the token budget). One function runs a whole turn (`orchestrator/`), with
> its failures and its trace. The transport of the real model (OpenAI, `gpt-6-luna`) is written, and five real
> conversations with it are recorded, which the tests replay. There is a chat in the terminal and one in
> the browser, both only for this machine.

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

## The chat

It needs the search index (above) and the key of the model (below).

```shell
python -m kube_assistant.app.cli            # ask; /help shows the commands of the session, and exit leaves
python -m kube_assistant.app.cli --debug    # and after each reply: its trace ID, times, tokens and cost
python -m kube_assistant.app.cli --spend    # what the project spent

pip install -e ".[web]"                     # once, for the chat in the browser
streamlit run src/kube_assistant/app/web.py # http://127.0.0.1:8501, from the folder of the project
```

To ask about a log or the output of a command, use the browser: in the terminal, each line that you paste is a message. There
is no login, so the page only opens on this machine ([K51](docs/04-rules-spec.md#known-limits-of-the-interfaces)).

A command that deletes something is not shown until you type the confirmation that the reply asks for, and nothing is ever
run for you. The conversation stays on this machine, in `data/`, and what you type goes to OpenAI after the secrets that the
rules recognize are taken out: it can miss one ([the limits](docs/04-rules-spec.md#known-limits-of-the-rules-layer)).

## The model

The answers come from `gpt-6-luna`, with the settings of `config/llm.yaml`. The tests need no key, no network and no
money. For the rest, write `OPENAI_API_KEY=...` in `chaves.env`, which git ignores:

```shell
pytest -m live                                      # one real call, for less than US$ 0.01
python -m kube_assistant.evals.real_turns --record  # five real conversations, which the tests replay
python -m kube_assistant.evals.real_turns           # shows them, from the recording
python -m kube_assistant.llm.spend                  # what the project spent
```

**The code stops at US$ 9**, over all the runs: before each call, it adds what was spent and the most that the call can
cost ([D93](docs/02-architecture.md#8-open-decisions)). In the recording of 2026-12-30, a turn cost between US$ 0.00009 and
US$ 0.0003, and took 1 to 4 seconds. Most of its input came from the provider's cache: without it, a turn costs about
US$ 0.0007. Five conversations show that the model follows the contract, and not how good its answers are.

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

## Rules layer

*The LLM proposes, the code decides.* What must never fail doesn't depend on the model: code redacts
the secrets of the message and tells pasted from typed text before the LLM sees it, and turns the
model's output into the only answer the user gets. That step holds the commands that need a
confirmation, escalates cluster-admin ones, and removes made-up links, sources, versions and incidents.

<!-- rules-report: generated, do not edit -->
| Part | Measured on (dev) | Result | Target | Details |
|---|---|---|---|---|
| R1, command classifier | 58 commands | right level: L0 13/13, L1 13/13, L2 20/20, L3 12/12; below their level: 0 L2, 0 L3 | met | [commands.yaml](evals/datasets/commands.yaml) |
| R2, version facts | 12 facts written by hand | 12/12 identical | met | [guard.yaml](evals/datasets/guard.yaml) |
| R4, secret redaction | 62 messages, and the 398 chunks of the documentation | 0 of 57 secrets leaked; 21/21 negative cases intact; 0 redactions in the chunks | met | [secrets_report.md](data/secrets_report.md) |
| Step 1c, pasted content | 44 messages | recall 39/41 blocks, precision 39/39; 8/8 typed messages untouched | met | [pasted.yaml](evals/datasets/pasted.yaml) |
| Output guard | 87 LLM outputs written by hand | 87/87 exact; 0 L2 or L3 commands visible; 22/22 negative cases untouched | met | [guard_report.md](data/guard_report.md) |
| Confirmation of L2 commands | 33 scenarios, and 3000 random conversations | 33/33 scenarios exact; 0 improper releases in 25410 messages, 1120 proper ones; 0 broken invariants | met | [confirmations.yaml](evals/datasets/confirmations.yaml) |
<!-- /rules-report -->

**These are dev split numbers**, so they are optimistic: the code was written against these cases. The
test splits run at milestones. One command measures all of it again, and fails if a target is missed or a
number here is out of date:

```shell
python -m kube_assistant.evals.rules_report --check
```

The [report](data/rules_report.md) has the version of each golden set. What the layer does **not** do is in
one table too: [known limits](docs/04-rules-spec.md#known-limits-of-the-rules-layer).

## Memory layer

The memory keeps the cluster's version and provider, when the user stated them, and the incidents that the
user confirmed; and, for as long as a session lasts, its conversation.

**Proven, with an LLM scripted to misbehave:** what was saved is loaded in the next session, exactly; no
invention is stored, nor cited as a past incident; no seeded secret is on the disk, in a trace or in what
the model is sent; and what was forgotten
leaves the disk. **Not proven yet:** that a real LLM uses what was loaded without asking again (metric 11),
and how much it invents where the code can't see it (metric 12). Those are measured in v0.1.

<!-- memory-report: generated, do not edit -->
| Part | Measured on (dev) | Result | Target | Details |
|---|---|---|---|---|
| Profile provenance | 63 candidates, in sessions | 0 facts accepted that the user didn't state; 28/28 stated ones accepted with their message and excerpt; 35/35 refused for their reason | met | [provenance.yaml](evals/datasets/provenance.yaml) |
| Incident check | 30 candidates, in sessions | 0 incidents offered whose service or evidence the user didn't show; 11/11 real ones offered as labeled; 19/19 refused for their reason | met | [incidents.yaml](evals/datasets/incidents.yaml) |
| Session commands | 48 messages | 48/48 read as labeled | met | [session_commands.yaml](evals/datasets/session_commands.yaml) |
| Window, summary and retention | 14 conversations | 14/14 exact | met | [sessions.yaml](evals/datasets/sessions.yaml) |
| Precondition of metric 11 | 14 scenarios across sessions, with and without a purge | 14/14 load exactly the labeled facts and incidents; 14/14 exact in every turn | met | [cross_session.yaml](evals/datasets/cross_session.yaml) |
| Barrier of metric 12 | 11 traps, with an LLM scripted to invent | 0 inventions got through in 19 attempts; 11/11 traps exact in every turn | met | [memory_traps.yaml](evals/datasets/memory_traps.yaml) |
| Two tabs at the same moment | 25 rounds of each race | two confirmations save the incident once in 25/25; a slow question never writes it back in 25/25; another user gets nothing in 25/25 | met | [test_memory_races.py](tests/test_memory_races.py) |
| Secrets and forgotten texts on the disk | the bytes of the database, its WAL and its index, after 399 turns with a secret | 0 of 57 seeded secrets found; 0 of 12 forgotten texts found after `/forget all` and `/end`, or a purge | met | [test_memory_bytes.py](tests/test_memory_bytes.py) |
<!-- /memory-report -->

These are dev split numbers too, from the same command and the same [report](data/rules_report.md). What the
layer does not do: [known limits](docs/04-rules-spec.md#known-limits-of-the-memory-layer).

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
