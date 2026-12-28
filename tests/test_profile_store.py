"""The profile in the store: written in the turn's transaction, read back for the context (§4, D42, D48)."""

import sqlite3
from pathlib import Path

import pytest
from memory_helpers import SECOND, START, DiesAt, candidate, dump, profile_turn, read, session_with_action, turn
from pydantic import ValidationError

from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.schemas.guard import NoticeKind
from kube_assistant.schemas.memory import Summary, TurnWrite
from kube_assistant.schemas.profile import Accepted

VERSION, PROVIDER = candidate("cluster_version", "1.31"), candidate("cloud_provider", "aws")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(path: Path):
    with MemoryStore.open(path) as opened:
        yield opened


def facts(path: Path) -> list[tuple]:
    with sqlite3.connect(path) as db:
        return db.execute("SELECT user_id, key, value, source_message_id, source_excerpt FROM profile_facts"
                          " ORDER BY user_id, key").fetchall()


def test_a_stated_fact_is_written_with_its_turn_and_read_back(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    write = profile_turn(store, state, "EKS 1.31, and the pods restart", START, "t1", VERSION, PROVIDER)
    assert store.commit_turn(write) is Commit.COMMITTED
    assert facts(path) == [("user-1", "cloud_provider", "aws", "t1-user", "EKS 1.31, and the pods restart"),
                           ("user-1", "cluster_version", "1.31", "t1-user", "EKS 1.31, and the pods restart")]
    assert [(fact.key, fact.value) for fact in store.profile("user-1")] == [("cloud_provider", "aws"), ("cluster_version", "1.31")]
    assert store.profile("user-2") == ()


def test_the_stored_reply_says_what_was_saved(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "we're on 1.31", START, "t1", VERSION))
    with sqlite3.connect(path) as db:
        (reply,) = db.execute("SELECT content_redacted FROM messages WHERE role = 'assistant'").fetchone()
    assert reply.endswith("Saved to your profile: cluster version 1.31 (`/forget profile` to undo)")


def test_the_same_fact_in_a_later_turn_writes_nothing_and_says_nothing(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "we're on 1.31", START, "t1", VERSION))
    before = facts(path)
    again = profile_turn(store, read(store, "s1"), "yes, 1.31 as I said", START + SECOND, "t2", VERSION)
    assert again.profile == () and not [n for n in again.answer.notices if n.kind is NoticeKind.PROFILE_SAVED]
    assert store.commit_turn(again) is Commit.COMMITTED
    assert facts(path) == before                                    # the first source and excerpt stay


def test_a_new_value_replaces_the_old_and_says_which(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "we're on 1.30", START, "t1", candidate("cluster_version", "1.30")))
    later = profile_turn(store, read(store, "s1"), "we upgraded, now on 1.31", START + SECOND, "t2", VERSION)
    assert [notice.text for notice in later.answer.notices] == [
        "Saved to your profile: cluster version 1.31 (was 1.30; `/forget profile` to undo)"]
    store.commit_turn(later)
    assert facts(path) == [("user-1", "cluster_version", "1.31", "t2-user", "we upgraded, now on 1.31")]


def test_the_profile_outlives_its_session(path: Path, store: MemoryStore) -> None:
    """What the next session reads, so it doesn't ask again (metric 11)."""
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "we're on 1.31", START, "t1", VERSION))
    assert store.end_session("s1", "user-1")
    store.open_session("s2", "user-1", START + SECOND)
    (fact,) = store.profile("user-1")
    assert (fact.value, fact.source_message_id, fact.source_excerpt) == ("1.31", "t1-user", "we're on 1.31")


def test_two_tabs_that_state_two_values_end_with_the_last_one_written(path: Path, store: MemoryStore) -> None:
    """K22: profile facts are not compared with what step 2 read, so the last write wins, and its notice
    names the value it read as replaced (here none), not the one the other tab wrote meanwhile."""
    first, second = (store.open_session(session, "user-1", START) for session in ("s1", "s2"))
    one = profile_turn(store, first, "we're on 1.30", START, "a", candidate("cluster_version", "1.30"))
    other = profile_turn(store, second, "we're on 1.31", START, "b", VERSION)
    assert store.commit_turn(one) is store.commit_turn(other) is Commit.COMMITTED
    assert "was" not in other.answer.notices[0].text
    assert [fact.value for fact in store.profile("user-1")] == ["1.31"]


# --- atomic with the turn ------------------------------------------------------------------------------

def test_a_turn_that_lost_the_race_writes_no_fact(path: Path, store: MemoryStore) -> None:
    """D37 and D42: another tab released the action, so the slow turn and its profile fact are not written."""
    state = session_with_action(store, "s1")
    slow = profile_turn(store, state, "we're on 1.31. What does it do?", START + SECOND, "slow", VERSION)
    assert slow.profile
    assert store.release(turn(state, "confirm 7f3a", START + SECOND, "tab")) is Commit.COMMITTED
    assert store.commit_turn(slow) is Commit.SLOT_CHANGED
    assert facts(path) == []


def test_a_turn_of_an_ended_session_writes_no_fact(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    write = profile_turn(store, state, "we're on 1.31", START, "t1", VERSION)
    store.end_session("s1", "user-1")
    assert store.commit_turn(write) is Commit.SESSION_GONE
    assert facts(path) == []


def test_a_turn_that_dies_while_saving_the_profile_leaves_no_row(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    write = profile_turn(store, state, "EKS 1.31", START, "t1", VERSION, PROVIDER)
    before = dump(path)
    statements = 0
    while True:
        statements += 1
        try:
            result = MemoryStore(DiesAt(store._db, statements)).commit_turn(write)
        except RuntimeError:
            assert dump(path) == before, f"statement {statements}"
            continue
        break
    assert result is Commit.COMMITTED and statements == 10     # update, turn, 2 inserts, 2 x (cite, upsert), commit
    assert len(facts(path)) == 2


def test_a_fact_can_only_cite_a_user_message_of_its_session(path: Path, store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "hi", START, "t1"))
    write = profile_turn(store, read(store, "s1"), "we're on 1.31", START + SECOND, "t2", VERSION)
    before = dump(path)
    for source in ("t1-assistant", "nowhere"):
        fact = Accepted(key="cluster_version", value="1.31", source_message_id=source, excerpt="we're on 1.31")
        forged = TurnWrite(**{**dict(write), "profile": (fact,)})
        with pytest.raises(ValueError, match="no user message of this session"):
            store.commit_turn(forged)
        assert dump(path) == before


def test_the_sources_are_the_user_messages_only_oldest_first(store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(turn(state, "first", START, "t1", summary=Summary(text="we're on 1.31", through_turn=1)))
    store.commit_turn(turn(read(store, "s1"), "second", START + SECOND, "t2"))
    assert [(message.message_id, message.text) for message in store.user_messages("s1")] == [
        ("t1-user", "first"), ("t2-user", "second")]


# --- what a turn may carry -----------------------------------------------------------------------------

def test_a_fact_and_its_notice_go_together(store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    write = profile_turn(store, state, "we're on 1.31", START, "t1", VERSION)
    with pytest.raises(ValidationError, match="announced by its notice"):
        TurnWrite(**{**dict(write), "profile": ()})                                 # a notice of nothing
    with pytest.raises(ValidationError, match="announced by its notice"):
        TurnWrite(**{**dict(write), "answer": turn(state, "x", START).answer})      # a silent write
    with pytest.raises(ValidationError, match="at most one value of each"):
        TurnWrite(**{**dict(write), "profile": write.profile * 2})


def test_a_confirmation_writes_no_fact(store: MemoryStore) -> None:
    state = session_with_action(store, "s1")
    release = turn(state, "confirm 7f3a", START + SECOND, "c")
    fact = Accepted(key="cluster_version", value="1.31", source_message_id="s1-0-user", excerpt="x")
    with pytest.raises(ValidationError, match="announced by its notice"):
        TurnWrite(**{**dict(release), "profile": (fact,)})
