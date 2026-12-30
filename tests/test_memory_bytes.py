"""What the memory leaves on the disk (evaluation §5, D65): searched in the bytes, not in the rows."""

import contextlib
import json
import random
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, ROOT, RULES, START, profile_turn, read, session_with_action

from kube_assistant.evals import memory_bytes
from kube_assistant.evals.memory_bytes import MARKERS, checkpoint, files_of, found_in, search_forgotten, search_secrets
from kube_assistant.evals.memory_runs import MemoryConfig
from kube_assistant.evals.secret_cases import load_secret_dataset
from kube_assistant.memory import MemoryStore, load_memory_settings
from kube_assistant.rules import preprocess
from kube_assistant.schemas.llm_output import ProfileCandidate
from kube_assistant.schemas.memory import CommandWrite
from kube_assistant.schemas.secret import Redaction

CONFIG = MemoryConfig(load_memory_settings(ROOT / "config" / "memory.yaml"), RULES, PATTERNS)
CASES = load_secret_dataset(ROOT / "evals" / "datasets" / "secrets.yaml").split("dev")
SECRET = 'FAKE/pass"word-é1'


# --- the search ------------------------------------------------------------------------------------

@pytest.mark.parametrize("content", [
    SECRET, json.dumps(SECRET), json.dumps(SECRET, ensure_ascii=False), json.dumps(SECRET).replace("/", "\\/"),
    f"...{SECRET[3:11]}...", "x" + json.dumps(SECRET)[8:17],
], ids=["raw", "escaped", "not-ascii", "slash", "a-piece", "a-piece-of-the-escaped"])
def test_every_written_form_and_every_piece_is_found(content: str) -> None:
    assert found_in([SECRET], [b"", content.encode()]) == {SECRET}


def test_seven_characters_are_no_leak_and_a_harmless_piece_proves_nothing() -> None:
    assert found_in([SECRET], [SECRET[:7].encode()]) == set()
    assert found_in([SECRET], [SECRET[:8].encode()], harmless=SECRET[:8].encode()) == set()
    with pytest.raises(ValueError, match="nothing left"):
        found_in([SECRET], [], harmless=" ".join(memory_bytes.written_forms(SECRET)).encode())


# --- the secrets -------------------------------------------------------------------------------------

def test_no_seeded_secret_is_on_the_disk_nor_in_a_trace() -> None:
    leaks = search_secrets(CASES, CONFIG)
    assert leaks.by_place == {} and leaks.seeded >= 20 and leaks.turns > 5 * len([case for case in CASES if case.secrets])


def test_a_secret_that_is_not_redacted_is_found_in_every_place(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: with a redaction that finds nothing, the same conversations leave the secrets everywhere."""
    for module in ("rules.preprocess", "memory.summary"):       # by name: `rules.preprocess` is also a function
        monkeypatch.setattr(sys.modules[f"kube_assistant.{module}"], "redact", lambda text, _: Redaction(text=text, findings=()))
    leaks = search_secrets([case for case in CASES if case.id in ("dev-016", "dev-017", "dev-024", "dev-030")], CONFIG)
    assert set(leaks.by_place) == {"the database", "the -wal", "after a checkpoint", "the traces and what the model was sent"}
    assert len(leaks.secrets) == leaks.seeded == 4


# --- what was forgotten ------------------------------------------------------------------------------

@pytest.mark.parametrize("purged", [False, True], ids=["end", "purge"])
def test_what_was_forgotten_leaves_the_disk(purged: bool) -> None:
    way = search_forgotten(CONFIG, purged=purged)
    assert way.before == set(MARKERS.values()) and way.after == set()


@pytest.mark.parametrize("purged", [False, True], ids=["end", "purge"])
def test_without_secure_delete_it_would_stay(purged: bool) -> None:
    assert search_forgotten(CONFIG, purged=purged, secure=False).after == set(MARKERS.values())


def _erasures(path: Path, seed: int, *, vacuum: bool) -> list[str]:
    """Incidents of many sizes, saved and forgotten at random; the forgotten ones whose text is still in the file."""
    MemoryStore.open(path).close()
    rng, alive, dead = random.Random(seed), [], []
    db = sqlite3.connect(path, autocommit=True, factory=sqlite3.Connection if vacuum else memory_bytes._WithoutVacuum)
    for pragma in ("foreign_keys = ON", "secure_delete = ON", "synchronous = OFF"):
        db.execute(f"PRAGMA {pragma}")
    with MemoryStore(db) as store:
        for step in range(120):
            if rng.random() < 0.7 or not alive:
                db.execute("INSERT INTO incidents VALUES (?, ?, 'web', ?, ?, NULL, ?, 't', 't', 's')", (
                    f"inc_{rng.randrange(16**8):08x}", f"u{step}", f"<<{step:04}>>", "y" * rng.randint(1, 300),
                    "e" * rng.randint(1, 300)))
                alive.append(step)
            else:
                dead.append(gone := alive.pop(rng.randrange(len(alive))))
                store.forget_all(f"u{gone}")
        content = b"".join(files_of(path).values())
    assert all(f"<<{step:04}>>".encode() in content for step in alive)
    return [text for step in dead if (text := f"<<{step:04}>>").encode() in content]


SPLITS = (26, 196, 308)                     # where SQLite splits a page and leaves an old copy of a row in it


@pytest.mark.parametrize("seed", SPLITS)
def test_a_page_that_was_split_keeps_no_copy(tmp_path: Path, seed: int) -> None:
    assert _erasures(tmp_path / "memory.db", seed, vacuum=True) == []


def test_secure_delete_alone_leaves_some_of_those_copies(tmp_path: Path) -> None:
    """Why there is a `VACUUM`. If a newer SQLite makes this fail, it may no longer be needed."""
    assert any(_erasures(tmp_path / f"{seed}.db", seed, vacuum=False) for seed in SPLITS)


def test_a_reader_delays_the_erasure_until_the_next_purge(tmp_path: Path) -> None:
    """K29: the deletion holds at once for every read, and its bytes stay while another connection reads."""
    path = tmp_path / "memory.db"
    with MemoryStore.open(path, busy_timeout=0.05) as store, MemoryStore.open(path) as reader:
        state, mark = store.open_session("s1", "user-1", START), "MARKER-97f3a"
        fact = ProfileCandidate(kind="profile", key="cluster_version", value="1.31")
        store.commit_turn(profile_turn(store, state, f"we're on 1.31 {mark}", START, "t1", fact))
        with reader.snapshot():
            assert len(reader.profile("user-1")) == 1
            store.forget_all("user-1")
            assert store.end_session("s1", "user-1") and store.profile("user-1") == ()      # and no error
            assert found_in([mark], files_of(path).values())
        store.purge(START)
        assert not found_in([mark], files_of(path).values())


def test_a_writer_delays_it_too_and_the_deletion_is_no_error(tmp_path: Path) -> None:
    """K29: another tab begins to write between the deletion and the `VACUUM`, which then can't run."""
    path = tmp_path / "memory.db"

    class WriterFirst(sqlite3.Connection):
        def execute(self, sql: str, *parameters: object) -> sqlite3.Cursor:
            if sql == "VACUUM":
                writer.execute("BEGIN IMMEDIATE")
                stopped.append(sql)
            return super().execute(sql, *parameters)

    stopped: list[str] = []
    with MemoryStore.open(path) as store, contextlib.closing(sqlite3.connect(path, autocommit=True, timeout=0)) as writer:
        session_with_action(store, "s1")
        with MemoryStore(sqlite3.connect(path, autocommit=True, factory=WriterFirst, timeout=0)) as other:
            assert other.end_session("s1", "user-1") and stopped == ["VACUUM"]
        assert store.session("s1", "user-1", START) is None
        writer.execute("ROLLBACK")


def test_showing_the_memory_erases_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with MemoryStore.open(tmp_path / "memory.db") as store:
        session_with_action(store, "s1")
        monkeypatch.setattr(store, "_erase", lambda: pytest.fail("a `/memory` rewrote the file"))
        assert _command(store, "/memory") is not None


def test_a_purge_with_nothing_to_delete_changes_no_row(tmp_path: Path) -> None:
    path = tmp_path / "memory.db"
    with MemoryStore.open(path) as store:
        session_with_action(store, "s1")
        before = read(store, "s1")
        assert store.purge(START + timedelta(hours=1)) == 0 and read(store, "s1") == before
        checkpoint(path)
        assert read(store, "s1") == before


def _command(store: MemoryStore, message: str) -> str | None:
    state = read(store, "s1")
    return store.run_command(CommandWrite(
        session_id="s1", user_id="user-1", read_version=state.slot_version, user_message_id="c1", assistant_message_id="c2",
        message=preprocess(message, state.slot, START, PATTERNS), now=START)).reply
