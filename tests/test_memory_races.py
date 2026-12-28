"""The two races of D37, on a real SQLite file, with two tabs that write at the same moment.

Each round is one session holding one action. Both tabs read it as step 2 would, wait for each other,
then write together. The tabs are threads, each with its own connection, and in the slower test two
processes, as two app workers would be. The same orders, one by one, are in test_memory_store.py.
"""

import multiprocessing
import queue
import threading
from collections import Counter
from pathlib import Path

import pytest
from memory_helpers import SECOND, START, action, asking_tab, confirming_tab, read, session_with_action, turn

from kube_assistant.memory import Commit, MemoryStore

ROUNDS = {"threads": 150, "processes": 60}


def sessions(path: Path, count: int) -> list[str]:
    with MemoryStore.open(path) as store:
        return [session_with_action(store, f"s{number:03}").session_id for number in range(count)]


def race(path: Path, tabs: dict, mode: str) -> dict[str, dict[str, Commit]]:
    """Run the tabs at the same time; what each write gave, by tab and session."""
    names = sessions(path, ROUNDS[mode])
    if mode == "threads":
        barrier, results = threading.Barrier(len(tabs)), queue.Queue()
        runners = [threading.Thread(target=tab, args=(path, names, tag, barrier, results)) for tag, tab in tabs.items()]
    else:
        context = multiprocessing.get_context("spawn")
        barrier, results = context.Barrier(len(tabs)), context.Queue()
        runners = [context.Process(target=tab, args=(path, names, tag, barrier, results)) for tag, tab in tabs.items()]
    for runner in runners:
        runner.start()
    found = [results.get(timeout=120) for _ in range(len(names) * len(tabs))]
    for runner in runners:
        runner.join(timeout=60)
        assert getattr(runner, "exitcode", 0) == 0
    by_tab = {tag: {} for tag in tabs}
    for tag, session, commit in found:
        by_tab[tag][session] = commit
    return by_tab


@pytest.fixture(params=["threads", "processes"])
def mode(request: pytest.FixtureRequest) -> str:
    return request.param


def test_two_confirmations_at_once_release_exactly_once(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "memory.db"
    by_tab = race(path, {"a": confirming_tab, "b": confirming_tab}, mode)
    for session in by_tab["a"]:
        assert sorted([by_tab["a"][session], by_tab["b"][session]]) == [Commit.COMMITTED, Commit.SLOT_CHANGED], session
    assert Counter(by_tab["a"].values())[Commit.COMMITTED] > 0 < Counter(by_tab["b"].values())[Commit.COMMITTED]
    with MemoryStore.open(path) as store:
        assert all(read(store, session).slot is None for session in by_tab["a"])


def test_a_slow_turn_never_writes_back_a_released_action(tmp_path: Path, mode: str) -> None:
    path = tmp_path / "memory.db"
    by_tab = race(path, {"confirm": confirming_tab, "ask": asking_tab}, mode)
    with MemoryStore.open(path) as store:
        for session, released in by_tab["confirm"].items():
            # The release always wins: by `action_id`, it doesn't care that the question took a turn first.
            assert released is Commit.COMMITTED, session
            state = read(store, session)
            assert state.slot is None, f"{session}: the question wrote the action back"
            # ... and a third tab, which also read the action before, finds nothing left to release.
            stale = state.model_copy(update={"slot": action()})
            assert store.release(turn(stale, "confirm 7f3a", START + 2 * SECOND, f"{session}-late")) is Commit.SLOT_CHANGED
    asked = Counter(by_tab["ask"].values())
    assert set(asked) <= {Commit.COMMITTED, Commit.SLOT_CHANGED}
