"""Two tabs of the browser are two threads of one process, on one connection to SQLite (docs/02-architecture.md D98)."""

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from memory_helpers import PATTERNS, RULES, START
from turn_helpers import output

from kube_assistant.app import session
from kube_assistant.app.session import AppSession
from kube_assistant.evals.turns import counted_ids, scripted_services
from kube_assistant.llm import LLMRequest, RawResponse, Reply, ScriptedTransport
from kube_assistant.memory import MemoryStore

ROUNDS = 25


class Slow(ScriptedTransport):
    """Takes a moment, and counts the calls that are in it at the same time."""

    def __init__(self) -> None:
        super().__init__([Reply(output().model_dump_json())] * ROUNDS * 2)
        self.inside, self.most, self.count = 0, 0, threading.Lock()

    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        with self.count:
            self.inside += 1
            self.most = max(self.most, self.inside)
        time.sleep(0.004)
        with self.count:
            self.inside -= 1
            return super().send(request, timeout)


@pytest.fixture
def shared(tmp_path: Path) -> Iterator[session.Shared]:
    with MemoryStore.open(tmp_path / "memory.sqlite", any_thread=True) as store:
        yield session.Shared(scripted_services(store, Slow(), START, ids=counted_ids(), rules=RULES, patterns=PATTERNS))


def talk(tabs: list[AppSession]) -> list:
    """Each tab, in its thread, sends its messages, and all begin at the same moment."""
    together = threading.Barrier(len(tabs))

    def tab(app: AppSession) -> list:
        together.wait()
        results = []
        for number in range(ROUNDS):
            results.append(session.send(app, f"why {number}?"))
            assert session.going_on(app) is app
        return results

    with ThreadPoolExecutor(len(tabs)) as threads:
        return [each for done in threads.map(tab, tabs) for each in done]


@pytest.mark.parametrize("same_session", [False, True], ids=["two-sessions", "one-session"])
def test_two_threads_that_send_at_once_lose_nothing(shared: session.Shared, same_session: bool) -> None:
    first = session.open_session(shared, "local")
    second = first if same_session else session.open_session(shared, "local")
    results = talk([first, second])
    assert [each.trace.error for each in results] == [None] * ROUNDS * 2
    assert {each.trace.memory_writes.commit for each in results} == {"committed"}
    store = shared.services.store
    assert store.last_turn(first.session_id) + (0 if same_session else store.last_turn(second.session_id)) == ROUNDS * 2


def test_a_turn_waits_for_the_other(shared: session.Shared) -> None:
    """The lock is of the whole turn: its reads, the call to the model and its write are one after the other."""
    talk([session.open_session(shared, "local"), session.open_session(shared, "local")])
    assert shared.services.llm._transport.most == 1


def test_a_store_of_one_thread_still_refuses_another(tmp_path: Path) -> None:
    """The default, for who has no lock."""
    with MemoryStore.open(tmp_path / "memory.sqlite") as store, ThreadPoolExecutor(1) as other:
        assert "thread" in str(other.submit(store.last_turn, "s").exception())
