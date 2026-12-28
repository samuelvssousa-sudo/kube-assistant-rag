"""The incidents in the store: saved only by the release of their confirmation, deferred with the turn, and
forgotten (§3.3, §4, D52, D53, D55)."""

import queue
import random
import threading
from pathlib import Path

import pytest
from memory_helpers import (
    SECOND,
    START,
    DiesAt,
    action,
    candidate,
    confirming_tab,
    dump,
    incident,
    incident_turn,
    profile_turn,
    read,
    session_with_action,
    session_with_incident,
    turn,
)
from pydantic import ValidationError

from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.schemas.guard import PendingAction, PendingIncident
from kube_assistant.schemas.memory import TurnWrite

SAID = "payments-api was OOMKilled"
VERSION = candidate("cluster_version", "1.31")


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "memory.db"


@pytest.fixture
def store(path: Path):
    with MemoryStore.open(path) as opened:
        yield opened


# --- saved by the confirmation, and only by it ------------------------------------------------------------

def test_an_offered_incident_is_not_saved_until_it_is_confirmed(store: MemoryStore) -> None:
    state = session_with_incident(store, "s1")
    assert store.incidents("user-1") == ()
    assert store.commit_turn(turn(state, "what does it mean?", START + SECOND, "q")) is Commit.COMMITTED
    later = START + 2 * SECOND
    assert store.release(turn(read(store, "s1"), "confirm 7f3a", later, "c")) is Commit.COMMITTED
    (saved,) = store.incidents("user-1")
    assert dict(saved) == {**dict(state.slot.incident), "incident_id": state.slot.incident_id, "session_id": "s1",
                           "confirmed_at": later}
    assert saved.occurred_at == START and read(store, "s1").slot is None
    assert store.incidents("user-2") == ()


@pytest.mark.parametrize("message", ["confirm 0000", "confirm 7f3a.", "yes, save it", "ok confirm 7f3a"])
def test_anything_else_saves_nothing(store: MemoryStore, message: str) -> None:
    store.commit_turn(turn(session_with_incident(store, "s1"), message, START + SECOND, "q"))
    assert store.incidents("user-1") == ()


def test_a_cancel_saves_nothing_and_empties_the_slot(store: MemoryStore) -> None:
    state = session_with_incident(store, "s1")
    assert store.cancel(turn(state, "cancel", START + SECOND, "c")) is Commit.COMMITTED
    assert store.incidents("user-1") == () and read(store, "s1").slot is None


def test_an_incident_outlives_its_session(store: MemoryStore) -> None:
    """What the next session loads (UC6)."""
    store.release(turn(session_with_incident(store, "s1"), "confirm 7f3a", START + SECOND, "c"))
    assert store.end_session("s1", "user-1")
    assert [saved.service for saved in store.incidents("user-1")] == ["payments-api"]


def test_the_newest_confirmed_comes_first(store: MemoryStore) -> None:
    for number, session in enumerate(["s1", "s2", "s3"], start=1):
        store.release(turn(session_with_incident(store, session), "confirm 7f3a", START + number * SECOND, session))
    assert [saved.session_id for saved in store.incidents("user-1")] == ["s3", "s2", "s1"]


def test_a_release_that_dies_at_any_statement_saves_nothing_and_keeps_the_offer(path: Path, store: MemoryStore) -> None:
    write = turn(session_with_incident(store, "s1"), "confirm 7f3a", START + SECOND, "c")
    before = dump(path)
    statements = 0
    while True:
        statements += 1
        try:
            result = MemoryStore(DiesAt(store._db, statements)).release(write)
        except RuntimeError:
            assert dump(path) == before, f"statement {statements}"
            continue
        break
    assert result is Commit.COMMITTED and statements == 6 + 1       # one more than a release of commands
    assert len(store.incidents("user-1")) == 1


def test_two_tabs_that_confirm_at_once_save_it_once(path: Path) -> None:
    with MemoryStore.open(path) as store:
        names = [session_with_incident(store, f"s{number:03}").session_id for number in range(60)]
    barrier, results = threading.Barrier(2), queue.Queue()
    tabs = [threading.Thread(target=confirming_tab, args=(path, names, tag, barrier, results)) for tag in "ab"]
    for tab in tabs:
        tab.start()
    found = [results.get(timeout=60) for _ in range(2 * len(names))]
    for tab in tabs:
        tab.join(timeout=60)
    by_session = {name: sorted(commit for _, session, commit in found if session == name) for name in names}
    assert all(commits == [Commit.COMMITTED, Commit.SLOT_CHANGED] for commits in by_session.values())
    with MemoryStore.open(path) as store:
        assert sorted(saved.session_id for saved in store.incidents("user-1")) == names


# --- deferred ------------------------------------------------------------------------------------------------

def test_a_displaced_incident_waits_for_the_commands_and_is_offered_again(store: MemoryStore) -> None:
    state = session_with_incident(store, "s1")
    first = state.slot.incident
    write = incident_turn(store, state, "delete the stuck pod", START + SECOND, "l2", held=action("b0b0"))
    assert store.commit_turn(write) is Commit.COMMITTED
    state = read(store, "s1")
    assert isinstance(state.slot, PendingAction) and state.deferred == first
    # A wrong token and the release answer without the LLM: they leave it as it is, and offer nothing.
    store.commit_turn(turn(state, "confirm 0000", START + 2 * SECOND, "w"))
    store.release(turn(read(store, "s1"), "confirm b0b0", START + 3 * SECOND, "r"))
    state = read(store, "s1")
    assert state.slot is None and state.deferred == first and store.incidents("user-1") == ()
    store.commit_turn(incident_turn(store, state, "thanks", START + 4 * SECOND, "n", token="5afe"))
    state = read(store, "s1")
    assert isinstance(state.slot, PendingIncident) and state.slot.token == "5afe" and state.deferred is None
    assert state.slot.incident == first                             # the day of the diagnosis, not of the offer
    store.release(turn(state, "confirm 5afe", START + 5 * SECOND, "s"))
    assert [saved.occurred_at for saved in store.incidents("user-1")] == [START]


def test_a_deferred_incident_goes_with_its_session(path: Path, store: MemoryStore) -> None:
    state = session_with_incident(store, "s1")
    store.commit_turn(incident_turn(store, state, "delete it", START + SECOND, "l2", held=action("b0b0")))
    store.end_session("s1", "user-1")
    assert dump(path)["session_state"] == [] and dump(path)["incidents"] == []


# --- what a turn may carry ---------------------------------------------------------------------------------------

def test_an_impossible_slot_is_refused(store: MemoryStore) -> None:
    waiting = session_with_action(store, "s1")
    offer = incident_turn(store, store.open_session("s2", "user-1", START), SAID, START, "o", incident())
    displaced = incident_turn(store, session_with_incident(store, "s3"), "delete it", START, "d", held=action("b0b0"))
    busy = turn(waiting, SAID, START + SECOND, "b")
    for write, change, error in [
        (offer, {"answer": turn(waiting, "x", START).answer}, "offered with its notice"),       # a silent offer
        (offer, {"slot": offer.slot.model_copy(update={"token": "0000"})}, "offered with its notice"),
        (offer, {"slot": None}, "offered with its notice"),
        (busy, {"slot": offer.slot, "answer": offer.answer}, "never takes the slot"),
        (displaced, {"deferred": None}, "is deferred"),
        (displaced, {"slot": displaced.message.confirmation.slot}, "step 8 held"),
    ]:
        with pytest.raises(ValidationError, match=error):
            TurnWrite(**{**dict(write), **change})
    without = {name: value for name, value in dict(busy).items() if name != "deferred"}
    with pytest.raises(ValidationError, match="deferred"):
        TurnWrite(**without)


# --- /forget (D55) ---------------------------------------------------------------------------------------------------

def test_an_incident_is_forgotten_only_by_its_user(store: MemoryStore) -> None:
    store.release(turn(session_with_incident(store, "s1"), "confirm 7f3a", START + SECOND, "c"))
    (saved,) = store.incidents("user-1")
    assert not store.forget_incident("user-2", saved.incident_id) and not store.forget_incident("user-1", "inc_nope")
    assert store.incidents("user-1") == (saved,)
    assert store.forget_incident("user-1", saved.incident_id) and store.incidents("user-1") == ()


def test_a_forgotten_profile_is_not_written_back_from_what_was_said_before(store: MemoryStore) -> None:
    """`/forget profile` undoes a misreading: the message is still in the session, and the LLM proposes again."""
    state = store.open_session("s1", "user-1", START)
    store.commit_turn(profile_turn(store, state, "we're on 1.31", START, "t1", VERSION))
    assert store.forget_profile("user-1") == 1 and store.profile("user-1") == ()
    again = profile_turn(store, read(store, "s1"), "and the ingress?", START + SECOND, "t2", VERSION)
    assert again.profile == () and store.commit_turn(again) is Commit.COMMITTED
    assert [message.message_id for message in store.user_messages("s1")] == ["t1-user", "t2-user"]
    said = profile_turn(store, read(store, "s1"), "it is 1.31 after all", START + 2 * SECOND, "t3", VERSION)
    assert store.commit_turn(said) is Commit.COMMITTED
    assert [fact.source_message_id for fact in store.profile("user-1")] == ["t3-user"]


def test_a_turn_that_was_running_does_not_write_the_profile_back(store: MemoryStore) -> None:
    state = store.open_session("s1", "user-1", START)
    slow = profile_turn(store, state, "we're on 1.31", START, "t1", VERSION)
    store.forget_profile("user-1")
    assert store.commit_turn(slow) is Commit.SLOT_CHANGED and store.profile("user-1") == ()


def test_forget_all_leaves_nothing_of_the_user_and_everything_of_the_others(path: Path, store: MemoryStore) -> None:
    store.release(turn(session_with_incident(store, "s1"), "confirm 7f3a", START + SECOND, "c"))
    store.commit_turn(profile_turn(store, read(store, "s1"), "we're on 1.31", START + SECOND, "p", VERSION))
    waiting, commands = session_with_incident(store, "s2"), session_with_action(store, "s3")
    store.commit_turn(incident_turn(store, commands, SAID, START + SECOND, "d", incident()))
    assert read(store, "s3").deferred
    other = store.open_session("s4", "user-2", START)
    store.commit_turn(profile_turn(store, other, "we're on 1.31", START, "o", VERSION))
    assert store.forget_all("user-1") == 2
    assert dump(path)["incidents"] == [] and [row[0] for row in dump(path)["profile_facts"]] == ["user-2"]
    assert read(store, "s2").slot is None and read(store, "s3").deferred is None
    assert isinstance(read(store, "s3").slot, PendingAction)      # held commands are no memory
    assert store.release(turn(waiting, "confirm 7f3a", START + SECOND, "late")) is Commit.SLOT_CHANGED


# --- any conversation ----------------------------------------------------------------------------------------------------

def test_what_must_hold_in_any_conversation(store: MemoryStore) -> None:
    """The test's own record against the store: an incident is saved exactly when its token is confirmed in
    time, commands are never displaced, and an incident that loses the slot is offered again."""
    rng = random.Random(23)
    store._db.execute("PRAGMA synchronous = OFF")           # nothing here is about a power cut: no wait for the disk
    seen = dict.fromkeys(("saved", "deferred", "offered again", "commands released"), 0)
    for conversation in range(200):
        session, user = f"s{conversation}", f"user-{conversation}"
        store.open_session(session, user, START)
        now, expected = START, []
        for number in range(rng.randint(8, 15)):
            now += rng.choice([1, 1, 1, 60, 60, 200, 599, 600]) * SECOND
            state, tag = read(store, session, user, now), f"{session}-{number}"
            slot = state.slot
            token = slot.token if slot else "0000"
            message = rng.choice([f"confirm {token}", "confirm 0000", "cancel", SAID, SAID, "and then?"])
            alive = slot is not None and now - slot.created_at < 600 * SECOND
            write = turn(state, message, now, tag)
            outcome = write.message.confirmation.outcome
            assert (outcome == "released") == (alive and message == f"confirm {token}")
            if outcome == "released":
                assert store.release(write) is Commit.COMMITTED
                if isinstance(slot, PendingIncident):
                    expected.append(slot.incident)
                    seen["saved"] += 1
                else:
                    seen["commands released"] += 1
            elif outcome == "cancelled":
                assert store.cancel(write) is Commit.COMMITTED
            else:
                if outcome == "proceed":
                    proposals = [incident(root_cause=f"cause {number}")] if rng.random() < 0.4 else []
                    held = action(f"{number:04x}", now) if rng.random() < 0.4 else None
                    write = incident_turn(store, state, message, now, tag, *proposals, held=held,
                                          token=f"{conversation:03x}{number:x}")
                assert store.commit_turn(write) is Commit.COMMITTED
            after = read(store, session, user, now)
            waited = write.message.confirmation.slot
            if isinstance(waited, PendingAction):
                assert isinstance(after.slot, PendingAction)
            if isinstance(waited, PendingIncident) and isinstance(after.slot, PendingAction):
                assert after.deferred is not None
                seen["deferred"] += 1
            if state.deferred is not None and after.deferred is None:
                assert isinstance(after.slot, PendingIncident)
                seen["offered again"] += after.slot.incident == state.deferred
            assert [saved.root_cause for saved in reversed(store.incidents(user))] == [each.root_cause for each in expected]
    assert min(seen.values()) >= 15, seen
