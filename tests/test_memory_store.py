"""memory/store.py on a real SQLite file: the schema, the turn written whole, the slot (D37) and purge."""

import ast
import hashlib
import random
import sqlite3
from datetime import timedelta, timezone
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, ROOT, SECOND, START, DiesAt, action, answer, dump, read, session_with_action, turn
from pydantic import ValidationError

from kube_assistant import memory
from kube_assistant.memory import Commit, MemoryStore, MemoryStoreError, conflict_reply, retention
from kube_assistant.memory import store as store_module
from kube_assistant.memory.migrations import MIGRATIONS
from kube_assistant.memory.store import _text
from kube_assistant.rules import NOTHING_TO_CONFIRM, preprocess
from kube_assistant.schemas.memory import SessionState, Summary, TurnWrite


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(path: Path):
    with MemoryStore.open(path) as opened:
        yield opened


def messages(path: Path, session: str = "s1") -> list[tuple[int, str, str]]:
    """The conversation, in order: by turn, the user before the assistant."""
    with sqlite3.connect(path) as db:
        return db.execute("SELECT turn, role, content_redacted FROM messages WHERE session_id = ?"
                          " ORDER BY turn, role = 'assistant'", (session,)).fetchall()


# --- opening and migrating ---------------------------------------------------------------------------

def test_the_connection_is_configured(store: MemoryStore) -> None:
    pragmas = {name: store._db.execute(f"PRAGMA {name}").fetchone()[0]
               for name in ("journal_mode", "foreign_keys", "busy_timeout", "user_version", "secure_delete", "temp_store")}
    assert pragmas == {"journal_mode": "wal", "foreign_keys": 1, "busy_timeout": 5000, "user_version": len(MIGRATIONS),
                       "secure_delete": 1, "temp_store": 2}


# A migration that some database has run is never edited (migrations.py): a change is a new one.
PINNED = ["0da851e59bbc303e", "3b993338ee98f10e", "ae771a5639fca687"]


def test_the_migrations_already_written_are_not_edited() -> None:
    hashes = [hashlib.sha256("\n".join(migration).encode()).hexdigest()[:16] for migration in MIGRATIONS]
    assert hashes[:len(PINNED)] == PINNED, "add a migration at the end instead, and pin its hash here"
    assert len(hashes) == len(PINNED), "pin the hash of the new migration"


def schema(db: sqlite3.Connection) -> dict[str, list[tuple]]:
    tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
    return {table: db.execute(f"PRAGMA table_info({table})").fetchall()
            + db.execute(f"PRAGMA foreign_key_list({table})").fetchall() for table in tables}


def test_the_architecture_shows_the_schema_of_the_migrations(path: Path) -> None:
    text = (ROOT / "docs" / "02-architecture.md").read_text(encoding="utf-8")
    block = text[text.index("CREATE TABLE profile_facts"):]
    written = sqlite3.connect(":memory:")
    written.executescript(block[:block.index("```")])
    MemoryStore.open(path).close()
    with sqlite3.connect(path) as migrated:
        assert schema(written) == schema(migrated)


def test_opening_again_changes_nothing(path: Path) -> None:
    MemoryStore.open(path).close()
    before = dump(path)
    with MemoryStore.open(path) as store:
        assert store._db.execute("PRAGMA user_version").fetchone()[0] == len(MIGRATIONS)
    assert dump(path) == before


def test_an_existing_empty_file_is_migrated(path: Path) -> None:
    sqlite3.connect(path).close()                          # version 0, as SQLite leaves a new file
    MemoryStore.open(path).close()
    assert set(dump(path)) == {"profile_facts", "incidents", "session_state", "messages"}


def test_a_database_of_a_newer_version_is_refused_and_left_untouched(path: Path) -> None:
    MemoryStore.open(path).close()
    with sqlite3.connect(path) as db:
        db.execute(f"PRAGMA user_version = {len(MIGRATIONS) + 1}")
    before = path.read_bytes()
    with pytest.raises(MemoryStoreError) as error:
        MemoryStore.open(path)
    assert str(error.value) == (
        f"{path}: the memory database is at schema version {len(MIGRATIONS) + 1}, and this code knows only up"
        f" to {len(MIGRATIONS)}. It was written by a newer version of kube-assistant: update the code."
        " A database is never migrated back, so it was left untouched."
    )
    assert path.read_bytes() == before


def test_a_failed_migration_leaves_the_database_as_it_was(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "MIGRATIONS", (MIGRATIONS[0][:2] + ("CREATE TABLE broken (",),))
    with pytest.raises(sqlite3.OperationalError):
        MemoryStore.open(path)
    assert dump(path) == {}
    with sqlite3.connect(path) as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 0


# --- a turn ------------------------------------------------------------------------------------------

def test_a_turn_stores_both_messages_redacted(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    write = turn(state, "my kubeconfig has token: FAKE-abc123def456ghi789 and the pod is Pending", START, "t1")
    assert store.commit_turn(write) is Commit.COMMITTED
    assert messages(path) == [(1, "user", write.message.text), (1, "assistant", "Check the events of the Pod first.")]
    assert "FAKE-abc123def456ghi789" not in repr(dump(path))
    assert "[REDACTED:" in write.message.text


def memory_state(slot=None) -> SessionState:
    """A session as step 2 reads it, without a database: the checks of the type don't need one."""
    return SessionState(session_id="s1", user_id="user-1", started_at=START, updated_at=START, summary=None,
                        slot=slot, slot_version=0, deferred=None)


def test_a_raw_message_is_a_type_error() -> None:
    write = turn(memory_state(), "hello", START)
    with pytest.raises(ValidationError):
        TurnWrite(**{**dict(write), "message": "my password=FAKE-hunter2"})
    with pytest.raises(ValidationError):
        TurnWrite(**{**dict(write), "message": {"text": "my password=FAKE-hunter2"}})


def test_the_turns_are_numbered_and_the_summary_kept_until_replaced(path: Path, store: MemoryStore) -> None:
    store.open_session("s1", "user-1", START)
    for number, summary in enumerate([Summary(text="first", through_turn=1), None, Summary(text="third", through_turn=2)], start=1):
        state = read(store, "s1")
        assert store.commit_turn(turn(state, f"question {number}", START + number * SECOND, f"t{number}", summary=summary)) \
            is Commit.COMMITTED
        assert read(store, "s1").summary.text == {1: "first", 2: "first", 3: "third"}[number]
    assert [(number, role) for number, role, _ in messages(path)] == [
        (1, "user"), (1, "assistant"), (2, "user"), (2, "assistant"), (3, "user"), (3, "assistant")]
    assert read(store, "s1").updated_at == START + 3 * SECOND


def test_the_slot_version_changes_exactly_when_the_slot_does(store: MemoryStore) -> None:
    store.open_session("s1", "user-1", START)
    versions = [read(store, "s1").slot_version]
    steps = [("a question", None), ("another", None), ("delete it", action()), ("what does it do?", None),
             ("wrong", None)]
    for number, (message, held) in enumerate(steps, start=1):
        state = read(store, "s1")
        message = "confirm 0000" if message == "wrong" else message
        assert store.commit_turn(turn(state, message, START + number * SECOND, f"t{number}", held=held)) is Commit.COMMITTED
        versions.append(read(store, "s1").slot_version)
    # no slot, no slot, held, a turn less, a turn less (wrong token)
    assert versions == [0, 0, 0, 1, 2, 3]
    assert read(store, "s1").slot.turns_left == 1


def test_a_message_that_skips_the_llm_is_stored_with_its_fixed_reply(path: Path, store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    write = turn(state, "confirm 0000", START + SECOND, "t1")
    assert write.answer is None and store.commit_turn(write) is Commit.COMMITTED
    assert messages(path)[-2:] == [(2, "user", "confirm 0000"), (2, "assistant", write.message.reply)]


def test_a_release_or_a_cancel_has_its_own_door(store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    for message, door in [("confirm 7f3a", store.commit_turn), ("cancel", store.commit_turn),
                          ("what?", store.release), ("what?", store.cancel), ("cancel", store.release)]:
        with pytest.raises(ValueError):
            door(turn(state, message, START + SECOND))


@pytest.mark.parametrize("change, error", [
    ({"assistant_message_id": "t-user"}, "two ids"),
    ({"answer": None}, "exactly when"),
    ({"slot": action("aaaa")}, "slot after a turn"),
])
def test_an_impossible_turn_is_refused(change: dict, error: str) -> None:
    write = turn(memory_state(), "a question", START)
    with pytest.raises(ValidationError, match=error):
        TurnWrite(**{**dict(write), **change})


def test_a_fixed_reply_cannot_come_with_an_answer() -> None:
    write = turn(memory_state(action()), "cancel", START)
    with pytest.raises(ValidationError, match="exactly when"):
        TurnWrite(**{**dict(write), "answer": answer()})


# --- aborted ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("door", ["commit_turn", "release"])
def test_a_turn_that_dies_at_any_statement_leaves_no_row(path: Path, store: MemoryStore, door: str) -> None:
    state = session_with_action(store, "s1")
    message = "confirm 7f3a" if door == "release" else "and then?"
    before = dump(path)
    statements = 0
    while True:
        statements += 1
        broken = MemoryStore(DiesAt(store._db, statements))
        try:
            result = getattr(broken, door)(turn(state, message, START + SECOND, "t1"))
        except RuntimeError:
            assert dump(path) == before, f"statement {statements}"
            assert not store._db.in_transaction
            continue
        break
    assert result is Commit.COMMITTED and statements == 6         # update, turn, 2 inserts, commit: all covered
    assert dump(path) != before


def test_a_duplicate_message_id_rolls_back_the_whole_turn(path: Path, store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    before = dump(path)
    with pytest.raises(sqlite3.IntegrityError):
        store.commit_turn(turn(state, "and then?", START + SECOND, "s1-0"))     # the ids of the first turn
    assert dump(path) == before


# --- the slot (D37), one write after the other ----------------------------------------------------------
# test_memory_races.py runs the same at the same moment.

def test_the_second_of_two_confirmations_finds_nothing(path: Path, store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    first, second = (turn(state, "confirm 7f3a", START + SECOND, tag) for tag in ("a", "b"))
    assert store.release(first) is Commit.COMMITTED
    assert store.release(second) is Commit.SLOT_CHANGED
    assert read(store, "s1").slot is None
    assert [role for _, role, _ in messages(path)].count("user") == 2       # the first turn and one release


def test_a_slow_turn_cannot_write_back_a_released_action(path: Path, store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    slow = turn(state, "what does it do to the ReplicaSet?", START + SECOND, "slow")
    assert slow.slot.turns_left == 2                                        # it would write the action back
    assert store.release(turn(state, "confirm 7f3a", START + SECOND, "tab")) is Commit.COMMITTED
    before = dump(path)
    assert store.commit_turn(slow) is Commit.SLOT_CHANGED
    assert dump(path) == before


def test_a_release_after_a_turn_that_took_a_turn_still_works(store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    assert store.commit_turn(turn(state, "what does it do?", START + SECOND, "q")) is Commit.COMMITTED
    assert store.release(turn(state, "confirm 7f3a", START + 2 * SECOND, "c")) is Commit.COMMITTED


def test_a_cancel_and_a_release_at_once_end_with_one_of_them(store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    assert store.cancel(turn(state, "cancel", START + SECOND, "a")) is Commit.COMMITTED
    assert store.release(turn(state, "confirm 7f3a", START + SECOND, "b")) is Commit.SLOT_CHANGED


def test_a_new_action_replaces_the_one_another_tab_did_not_see(store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    newer = turn(state, "delete the other one too", START + SECOND, "a", held=action("b0b0"))
    stale = turn(state, "confirm 7f3a", START + 2 * SECOND, "b")
    assert store.commit_turn(newer) is Commit.COMMITTED
    assert store.release(stale) is Commit.SLOT_CHANGED                    # the token died with its action
    assert read(store, "s1").slot.token == "b0b0"


def test_a_turn_of_a_session_that_ended_meanwhile_is_not_written(path: Path, store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    assert not store.end_session("s1", "user-2") and store.end_session("s1", "user-1") and not store.end_session("s1", "user-1")
    assert store.commit_turn(turn(state, "and then?", START + SECOND)) is Commit.SESSION_GONE
    assert store.release(turn(state, "confirm 7f3a", START + SECOND)) is Commit.SESSION_GONE
    assert dump(path)["messages"] == [] and dump(path)["session_state"] == []


def test_every_conflict_has_a_fixed_reply() -> None:
    lost, asked = (preprocess(message, action(), START, PATTERNS) for message in ("confirm 7f3a", "why?"))
    assert "changed in another tab" in conflict_reply(Commit.SLOT_CHANGED, asked)
    assert conflict_reply(Commit.SLOT_CHANGED, lost) == NOTHING_TO_CONFIRM
    assert {conflict_reply(Commit.SESSION_GONE, message) for message in (None, lost, asked)} == {conflict_reply(Commit.SESSION_GONE)}
    with pytest.raises(KeyError):
        conflict_reply(Commit.COMMITTED)


# --- retention -----------------------------------------------------------------------------------------

def session_at(store: MemoryStore, session: str, started_ago: timedelta, idle_for: timedelta, now) -> None:
    """A session with one turn, and the times set by hand: a turn a week after the start would be refused."""
    state = store.open_session(session, "user-1", now - started_ago)
    assert store.commit_turn(turn(state, "a question", now - started_ago, f"{session}-t")) is Commit.COMMITTED
    store._db.execute("UPDATE session_state SET updated_at = ? WHERE session_id = ?", (_text(now - idle_for), session))


def test_purge_deletes_exactly_at_the_edges_and_never_the_profile_or_incidents(path: Path, store: MemoryStore) -> None:
    now, tick = START + timedelta(days=30), timedelta(microseconds=1)
    edges = {
        "idle-24h": (timedelta(hours=30), timedelta(hours=24)),
        "idle-24h-less-a-tick": (timedelta(hours=30), timedelta(hours=24) - tick),
        "started-7d": (timedelta(days=7), timedelta(minutes=1)),
        "started-7d-less-a-tick": (timedelta(days=7) - tick, timedelta(minutes=1)),
        "active": (timedelta(hours=1), timedelta(0)),
        "clock-went-back": (timedelta(hours=1), -timedelta(hours=2)),
    }
    for session, (started_ago, idle_for) in edges.items():
        session_at(store, session, started_ago, idle_for, now)
    store._db.execute("UPDATE session_state SET deferred_incident = '{}'")
    with sqlite3.connect(path) as db:
        db.execute("INSERT INTO profile_facts VALUES ('user-1', 'cluster_version', '1.31', 'idle-24h-t-user',"
                   " 'Server Version: v1.31.4', ?)", (_text(START),))
        db.execute("INSERT INTO incidents VALUES ('inc_0001', 'user-1', 'web', 'OOMKilled', 'limit too low',"
                   " NULL, 'Reason: OOMKilled', ?, ?, 'idle-24h')", (_text(START), _text(START)))
    long_term = {table: dump(path)[table] for table in ("profile_facts", "incidents")}

    assert store.purge(now) == 2
    kept = {row[0] for row in dump(path)["session_state"]}
    assert kept == {"idle-24h-less-a-tick", "started-7d-less-a-tick", "active", "clock-went-back"}
    assert {row[1] for row in dump(path)["messages"]} == kept                  # the messages went with them
    assert {table: dump(path)[table] for table in long_term} == long_term
    assert store.purge(now) == 0


def test_purge_agrees_with_the_rule_of_retention(path: Path, store: MemoryStore) -> None:
    now, chance = START + timedelta(days=30), random.Random(7)
    edges = [timedelta(0), retention.IDLE, retention.LONGEST]
    sessions = {}
    for number in range(300):
        started_ago = chance.choice(edges[1:]) + timedelta(microseconds=chance.randint(-3, 3))
        started_ago = chance.choice([started_ago, timedelta(seconds=chance.randint(0, 9 * 86_400))])
        idle_for = min(started_ago, chance.choice(edges) + timedelta(microseconds=chance.randint(-3, 3)))
        session_at(store, f"r{number}", started_ago, idle_for, now)
        sessions[f"r{number}"] = retention.expired(now - started_ago, now - idle_for, now)
    read_before = {name for name in sessions if read(store, name, now=now)}         # nobody purged yet (D59)
    store.purge(now)
    assert read_before == {row[0] for row in dump(path)["session_state"]} == {name for name, gone in sessions.items() if not gone}
    assert 50 < sum(sessions.values()) < 250


def test_times_are_stored_in_one_format_that_sorts_as_time() -> None:
    chance = random.Random(3)
    moments = [START + timedelta(microseconds=chance.randint(-10**14, 10**14)) for _ in range(500)]
    zones = [timedelta(hours=hours) for hours in (-11, 0, 5.5, 14)]
    shown = [_text(moment.astimezone(timezone(chance.choice(zones)))) for moment in moments]
    assert sorted(shown) == [_text(moment) for moment in sorted(moments)]
    with pytest.raises(ValueError, match="time zone"):
        _text(START.replace(tzinfo=None))


# --- the package --------------------------------------------------------------------------------------

def test_the_api_is_exactly_what_the_package_exports() -> None:
    assert sorted(memory.__all__) == memory.__all__ == [
        "Commit", "MemorySettings", "MemoryStore", "MemoryStoreError", "Summarize", "check", "check_incident",
        "conflict_reply", "incident_updates", "load_memory_settings", "load_turn", "memory_writes", "profile_updates",
        "referred_incidents", "summary_update", "without_memory",
    ]


def test_the_other_runtime_modules_import_only_the_public_api() -> None:
    package = ROOT / "src" / "kube_assistant"
    for path in package.rglob("*.py"):
        if path.relative_to(package).parts[0] in ("memory", "evals"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("kube_assistant.memory."):
                pytest.fail(f"{path} imports {node.module}")


def test_the_decisions_are_pure() -> None:
    """retention.py and migrations.py read no clock, no file and no database: store.py does the I/O."""
    for name in ("retention.py", "migrations.py"):
        tree = ast.parse((ROOT / "src" / "kube_assistant" / "memory" / name).read_text(encoding="utf-8"))
        imported = {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import | ast.ImportFrom)
                    for alias in node.names} | {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert imported <= {"__future__", "annotations", "datetime", "timedelta"}, name
        assert ".now(" not in ast.unparse(tree), name


def test_preprocess_and_the_store_agree_on_what_is_redacted(path: Path, store: MemoryStore) -> None:
    secret = "password=FAKE-s3cr3t-value"
    state = store.open_session("s1", "user-1", START)
    step_1 = preprocess(f"confirm {secret}", state.slot, START, PATTERNS)
    write = TurnWrite(session_id="s1", user_id="user-1", read_version=0, user_message_id="u", assistant_message_id="a",
                      message=step_1, answer=None, slot=None, deferred=None, now=START)
    assert store.commit_turn(write) is Commit.COMMITTED
    assert "FAKE-s3cr3t-value" not in repr(dump(path))
