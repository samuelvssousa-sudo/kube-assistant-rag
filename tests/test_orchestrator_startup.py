"""``build_services`` (docs/02-architecture.md §3.7, D84): it starts with everything right, or says in one line what is
wrong and how to repair it."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml
from retrieval_fakes import CHUNKS, FakeEmbedder
from turn_helpers import output

from kube_assistant.evals.turns import FixedSearch
from kube_assistant.llm import scripted_outputs
from kube_assistant.orchestrator import Services, StartupError, build_services, run_turn, services
from kube_assistant.retrieval.index import build_index
from kube_assistant.retrieval.settings import load_retrieval_settings
from kube_assistant.schemas.llm_output import SummaryOutput

ROOT = Path(__file__).resolve().parents[1]
WRITTEN = ("data/memory.sqlite", "data/memory.sqlite-wal", "data/memory.sqlite-shm", "data/user_hash.salt", "data/llm_spend.jsonl", "data/traces/2026-05-04.jsonl")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    for folder in ("config", "prompts"):
        shutil.copytree(ROOT / folder, tmp_path / folder)
    (tmp_path / "data" / "snapshot").mkdir(parents=True)
    shutil.copy(ROOT / "data" / "snapshot" / "manifest.yaml", tmp_path / "data" / "snapshot")
    return tmp_path


class SmallEmbedder(FakeEmbedder):
    """The fake one, with as many dimensions as the settings say."""

    def __init__(self, settings: object = None, *, allow_download: bool = False) -> None:
        super().__init__()
        assert not allow_download           # a start never goes to the network


@pytest.fixture
def indexed(root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """With an index of four chunks, made by a fake model."""
    path = root / "config" / "retrieval.yaml"
    settings = yaml.safe_load(path.read_text(encoding="utf-8"))
    settings["embedding"]["dimensions"] = 4
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    chunks = root / "data" / "chunks.jsonl"
    chunks.write_text("".join(each.model_dump_json() + "\n" for each in CHUNKS), encoding="utf-8", newline="\n")
    build_index(chunks, root / "data" / "index", load_retrieval_settings(path), FakeEmbedder())
    monkeypatch.setattr(services, "FastEmbedEmbedder", SmallEmbedder)
    return root


def start(root: Path, *outputs, **options) -> Services:
    return build_services(root, transport=scripted_outputs(*outputs), **options)


def refused(root: Path, **options) -> str:
    with pytest.raises(StartupError) as caught:
        start(root, **options)
    assert "\n" not in str(caught.value) and caught.value.__context__ is None
    assert not (root / "data" / "memory.sqlite").exists()           # nothing was begun
    return str(caught.value)


# --- it starts --------------------------------------------------------------------------------------------

def test_a_real_start_answers_a_turn_with_the_real_search(indexed: Path) -> None:
    made = start(indexed, output("It used too much memory [1].", citations=("pods:oom:0",)))
    with made.store as store:
        store.open_session("s1", "ana", made.now())
        result = run_turn(made, "s1", "ana", "Why was my container OOMKilled?")
    assert result.trace.error is None and [each.url for each in result.reply.sources] == [CHUNKS[1].url]
    versions = result.trace.versions
    assert versions.git_sha is None and versions.prompt == made.prompt.sha256 and versions.model == made.settings.llm.model
    assert versions.snapshot_commit == yaml.safe_load((ROOT / "data/snapshot/manifest.yaml").read_text(encoding="utf-8"))["commit"]
    (file,) = (indexed / "data" / "traces").iterdir()
    assert json.loads(file.read_text(encoding="utf-8"))["trace_id"] == result.trace.trace_id


def test_the_ids_of_a_real_start_are_all_different_and_have_their_form(root: Path) -> None:
    made = start(root, retriever=FixedSearch())
    made.store.close()
    values = [getattr(made.ids, name)() for name in ("message_id", "action_id", "incident_id", "trace_id") for _ in range(200)]
    assert len(set(values)) == 800 and made.now().utcoffset() is not None
    assert all(len(token) == 4 and int(token, 16) >= 0 for token in (made.ids.token() for _ in range(50)))


def test_a_second_start_keeps_the_salt_and_the_sessions(root: Path) -> None:
    first = start(root, retriever=FixedSearch())
    with first.store as store:
        store.open_session("s1", "ana", first.now())
    second = start(root, retriever=FixedSearch())
    with second.store as store:
        assert second.user_hash("ana") == first.user_hash("ana") and store.session("s1", "ana", second.now())


@pytest.mark.parametrize("answer, summary, kept", [
    (SummaryOutput(summary="It restarts."), {"status": "updated", "through_turn": 1, "error": None}, "It restarts."),
    (output(), {"status": "stale", "through_turn": 0, "error": "LLMInvalidOutput"}, None),
], ids=["made", "failed"])
def test_the_summary_is_a_call_to_the_same_model(root: Path, answer, summary: dict, kept: str | None) -> None:
    transport = scripted_outputs(*[output()] * 7, answer)
    made = build_services(root, transport=transport, retriever=FixedSearch())
    with made.store as store:
        store.open_session("s1", "ana", made.now())
        traces = [run_turn(made, "s1", "ana", f"why {number}?").trace for number in range(1, 8)]
        stored = store.session("s1", "ana", made.now()).summary
    assert [each.error for each in traces] == [None] * 7 and traces[-1].memory_writes.summary.model_dump() == summary
    assert (stored and stored.text) == kept
    asked = transport.requests[-1]
    assert (asked.purpose, asked.schema_name) == ("summary", "SummaryOutput")
    assert "why 1?" in asked.messages[1].content and "why 2?" not in asked.messages[1].content


def test_what_a_start_and_a_turn_write_is_not_in_git() -> None:
    done = subprocess.run(["git", "-C", str(ROOT), "check-ignore", *WRITTEN], capture_output=True, text=True)
    assert tuple(done.stdout.split()) == WRITTEN


# --- it refuses -----------------------------------------------------------------------------------------------

def test_no_index(indexed: Path) -> None:
    shutil.rmtree(indexed / "data" / "index")
    assert "retrieval index" in refused(indexed)


@pytest.mark.parametrize("name", ["embeddings.npy", "tokens.json", "manifest.json"])
def test_a_damaged_index(indexed: Path, name: str) -> None:
    file = indexed / "data" / "index" / name
    file.write_bytes(file.read_bytes()[:-3])
    assert "retrieval index" in refused(indexed)


def test_an_index_of_other_chunks(indexed: Path) -> None:
    chunks = indexed / "data" / "chunks.jsonl"
    chunks.write_text("".join(each.model_dump_json() + "\n" for each in CHUNKS[1:]), encoding="utf-8", newline="\n")
    assert "stale" in refused(indexed)


def test_no_chunks(indexed: Path) -> None:
    (indexed / "data" / "chunks.jsonl").unlink()
    assert refused(indexed).startswith("data/chunks.jsonl: cannot be read")


@pytest.mark.parametrize("change, reason", [
    (("status: ready", "status: draft"), "is a draft"), (("schema: LLMOutput", "schema: SummaryOutput"), "must return LLMOutput"),
])
def test_a_prompt_that_cannot_answer(root: Path, change: tuple[str, str], reason: str) -> None:
    path = root / "prompts" / "system.md"
    text = path.read_text(encoding="utf-8")
    assert change[0] in text
    path.write_text(text.replace(*change), encoding="utf-8")
    message = refused(root, retriever=FixedSearch())
    assert message.startswith("prompts/system.md: ") and reason in message


@pytest.mark.parametrize("name", ["context", "kubernetes-release", "llm", "memory", "query", "retrieval", "rules", "secrets"])
@pytest.mark.parametrize("content", [None, "version: 1\nnot_a_setting: 1\n", "a: [\n"], ids=["missing", "unknown-key", "no-yaml"])
def test_a_wrong_configuration_names_its_file(root: Path, name: str, content: str | None) -> None:
    path = root / "config" / f"{name}.yaml"
    path.unlink() if content is None else path.write_text(content, encoding="utf-8")
    assert refused(root, retriever=FixedSearch()).startswith(f"config/{name}.yaml: ")


def test_a_wrong_snapshot_and_a_wrong_salt(root: Path) -> None:
    (root / "data" / "user_hash.salt").write_text("short", encoding="ascii")
    assert refused(root, retriever=FixedSearch()).startswith("data/user_hash.salt: is not a salt")
    (root / "data" / "snapshot" / "manifest.yaml").write_text("commit: main\n", encoding="utf-8")
    assert refused(root, retriever=FixedSearch()).startswith("data/snapshot/manifest.yaml: ")


def test_a_database_that_is_none(root: Path) -> None:
    path = root / "data" / "memory.sqlite"
    path.write_bytes(b"this is not a database, and it is longer than its header would be " * 20)
    with pytest.raises(StartupError, match=r"^data/memory.sqlite: cannot be opened \(DatabaseError\)$"):
        start(root, retriever=FixedSearch())
