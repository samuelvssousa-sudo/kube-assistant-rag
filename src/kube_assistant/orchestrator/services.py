"""What a turn needs, made once at startup (docs/02-architecture.md §3, D84).

``build_services`` reads and checks everything, and refuses to start when something is wrong: a turn never finds a
configuration that can't work. What a test replaces is a field: the model, the search, the clock, the IDs, the traces.
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import subprocess
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field

from kube_assistant.context import ContextSettings, load_context_settings, summary_messages
from kube_assistant.llm import LLM, LLMClient, Transport, load_llm_settings, make_transport
from kube_assistant.memory import MemorySettings, MemoryStore, MemoryStoreError, Summarize, load_memory_settings
from kube_assistant.orchestrator.query import QuerySettings, load_query_settings
from kube_assistant.orchestrator.traces import JsonlTraces, TraceSink, load_salt, user_hash
from kube_assistant.prompts import Prompt, load_prompt
from kube_assistant.retrieval import (
    FastEmbedEmbedder,
    ModelUnavailableError,
    RetrievalSettings,
    UnusableIndexError,
    load_retrieval_settings,
    open_index,
)
from kube_assistant.retrieval import Retriever as IndexRetriever
from kube_assistant.rules import RuleSet, SecretPatterns, load_rules, load_secret_patterns
from kube_assistant.schemas.llm_output import LLMOutput, SummaryOutput
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.schemas.memory import Summary, Turn
from kube_assistant.schemas.release import load_kubernetes_release
from kube_assistant.schemas.retrieval import RetrievalResult
from kube_assistant.schemas.turn_trace import Versions
from kube_assistant.startup_error import StartupError
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError, load_yaml_model

PROMPT, SUMMARY_PROMPT = "system", "summary"
DATABASE, TRACES, SALT = Path("data/memory.sqlite"), Path("data/traces"), Path("data/user_hash.salt")         # not in git


class Retriever(Protocol):
    """Step 4. The search on the index, a fake, or later the ablation's, which finds nothing."""

    def search(self, query: str) -> RetrievalResult: ...


@dataclass(frozen=True)
class Ids:
    """Where the random values of a turn come from."""

    message_id: Callable[[], str]
    action_id: Callable[[], str]
    token: Callable[[], str]
    incident_id: Callable[[], str]
    trace_id: Callable[[], str]


class Settings(StrictModel):
    memory: MemorySettings
    context: ContextSettings
    retrieval: RetrievalSettings
    llm: LLMSettings
    query: QuerySettings
    docs_version: str                       # the release that the documentation describes
    versions: Versions


@dataclass(frozen=True)
class Services:
    """For one turn at a time: ``store`` is a SQLite connection. The rest can be shared, so another thread takes a copy with
    its own store, or waits for a lock (``any_thread``, D98)."""

    store: MemoryStore
    retriever: Retriever
    llm: LLM
    summarize: Summarize
    rules: RuleSet
    patterns: SecretPatterns
    prompt: Prompt
    settings: Settings
    now: Callable[[], datetime]             # with a time zone
    timer: Callable[[], float]              # seconds, only for the latencies
    ids: Ids
    user_hash: Callable[[str], str]
    traces: TraceSink


def random_ids() -> Ids:
    def unique() -> str:
        return uuid.uuid4().hex

    return Ids(message_id=unique, action_id=unique, token=lambda: secrets.token_hex(2),
               incident_id=lambda: f"inc_{secrets.token_hex(4)}", trace_id=unique)


def build_services(
    root: Path, *, transport: Transport | None = None, retriever: Retriever | None = None, summarize: Summarize | None = None,
    any_thread: bool = False,
) -> Services:
    """``root``: the folder with ``config/``, ``data/`` and ``prompts/``. ``transport``: by default, the one of the
    provider in ``config/llm.yaml``, with its key. ``any_thread``: the caller holds a lock in each turn. Raises StartupError, and nothing else, for a file
    that is missing or wrong, a key that is missing, a draft prompt, an index that isn't of these chunks, or a database that can't be opened."""
    try:
        return _build(root, transport, retriever, summarize, any_thread)
    except InvalidFileError as error:
        problem = error.message(relative_to=root)
    except (UnusableIndexError, ModelUnavailableError, MemoryStoreError) as error:
        problem = str(error)
    except (sqlite3.Error, OSError) as error:
        problem = f"{DATABASE.as_posix()}: cannot be opened ({type(error).__name__})"
    raise StartupError(problem)


def _build(root: Path, transport: Transport | None, retriever: Retriever | None,
           summarize: Summarize | None, any_thread: bool) -> Services:
    config = root / "config"
    patterns = load_secret_patterns(config / "secrets.yaml")
    rules = load_rules(config / "rules.yaml")
    prompt, summary_prompt = _prompt(root, PROMPT, LLMOutput), _prompt(root, SUMMARY_PROMPT, SummaryOutput)
    llm = load_llm_settings(config / "llm.yaml", patterns)
    settings = Settings(
        memory=load_memory_settings(config / "memory.yaml"), context=load_context_settings(config / "context.yaml", prompt, llm),
        retrieval=load_retrieval_settings(config / "retrieval.yaml"), llm=llm, query=load_query_settings(config / "query.yaml"),
        docs_version=load_kubernetes_release(config / "kubernetes-release.yaml").minor,
        versions=Versions(
            git_sha=_git_sha(root), prompt=prompt.sha256, rules_yaml=_sha256(config / "rules.yaml"),
            snapshot_commit=load_yaml_model(root / "data" / "snapshot" / "manifest.yaml", _Snapshot).commit, model=llm.model),
    )
    if transport is None:
        transport = make_transport(root, llm)       # before the index, which takes longer to open
    if retriever is None:
        index = open_index(root / "data" / "chunks.jsonl", root / "data" / "index", settings.retrieval)
        embedder = FastEmbedEmbedder(settings.retrieval.embedding, allow_download=False)
        retriever = IndexRetriever(index, embedder, settings.retrieval)
    salt, client = load_salt(root / SALT), LLMClient(llm, transport, patterns)
    return Services(
        store=MemoryStore.open(root / DATABASE, any_thread=any_thread), retriever=retriever, llm=client,
        summarize=summarize or summarizer(client, summary_prompt), rules=rules, patterns=patterns, prompt=prompt, settings=settings, now=lambda: datetime.now(UTC),
        timer=time.perf_counter, ids=random_ids(), user_hash=partial(user_hash, salt=salt), traces=JsonlTraces(root / TRACES),
    )


class _Snapshot(BaseModel):
    """What a trace needs of the manifest. ``ingestion/`` checks the whole file."""

    commit: str = Field(pattern=r"^[0-9a-f]{40}$")


def summarizer(llm: LLM, prompt: Prompt) -> Summarize:
    """The call of step 9 (D61), to the same model. When it fails, the turn goes on, and its trace has the error."""
    def summarize(previous: Summary | None, turns: Sequence[Turn]) -> str:
        return llm.complete(summary_messages(previous, turns, prompt), SummaryOutput, purpose="summary").output.summary
    return summarize


def _prompt(root: Path, name: str, schema: type[BaseModel]) -> Prompt:
    prompt = load_prompt(name, folder=root / "prompts")
    if prompt.schema is not schema:
        raise InvalidFileError(root / "prompts" / f"{name}.md", f"must return {schema.__name__}")
    return prompt


def _sha256(path: Path) -> str:
    """With LF line endings, as the hash of a prompt (D69)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _git_sha(root: Path) -> str | None:
    try:
        done = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()
