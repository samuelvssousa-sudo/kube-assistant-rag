"""Turns as the orchestrator will make them, for the tests of memory/, and the two tabs of the D37 races.

A module of its own, not a test file, because the races also run in other processes, which import it.
"""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.rules import load_secret_patterns, offer, preprocess
from kube_assistant.schemas.guard import GuardedAnswer, HeldCommand, Notice, NoticeKind, PendingAction
from kube_assistant.schemas.memory import SessionState, TurnWrite

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
START = datetime(2026, 5, 4, 9, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)


def action(token: str = "7f3a", created: datetime = START) -> PendingAction:
    command = HeldCommand(command="kubectl delete pod web-7d4 -n shop", purpose="", impact="delete Pod `web-7d4` in `shop`")
    return PendingAction(action_id=f"act-{token}", type="l2_command", commands=(command,), token=token,
                         created_at=created, turns_left=3)


def answer(text: str = "Check the events of the Pod first.", held: PendingAction | None = None) -> GuardedAnswer:
    notices = () if held is None else (Notice(kind=NoticeKind.CONFIRMATION, text=f"confirm {held.token}"),)
    return GuardedAnswer(answer=text, citations=(), commands=(), notices=notices, pending_action=held,
                         coverage="full", incident_refs=())


def turn(state: SessionState, message: str, now: datetime, tag: str = "t", held: PendingAction | None = None,
         summary: str | None = None) -> TurnWrite:
    """The writes of one turn on ``state``: step 1 on the message, and the LLM's answer when it gets one."""
    step_1 = preprocess(message, state.slot, now, PATTERNS)
    slot = step_1.confirmation.slot
    if step_1.reply is None and held is not None:
        slot = offer(slot, held)
    return TurnWrite(
        session_id=state.session_id, read_version=state.slot_version, user_message_id=f"{tag}-user",
        assistant_message_id=f"{tag}-assistant", message=step_1,
        answer=answer(held=held) if step_1.reply is None else None, slot=slot, summary=summary, now=now,
    )


def session_with_action(store: MemoryStore, session_id: str, token: str = "7f3a") -> SessionState:
    """A session whose first turn held an L2 command."""
    state = store.open_session(session_id, "user-1", START)
    assert store.commit_turn(turn(state, "how do I remove the stuck pod?", START, f"{session_id}-0",
                                  held=action(token))) is Commit.COMMITTED
    return store.session(session_id)


def dump(path: Path) -> dict[str, list[tuple]]:
    """Every row of every table, through a connection of its own."""
    with sqlite3.connect(path) as db:
        tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {table: sorted(db.execute(f"SELECT * FROM {table}").fetchall(), key=repr) for table in tables}


# --- the two tabs of D37 -------------------------------------------------------------------------------
# Each tab opens its own connection, reads every session as step 2 would, then waits at the barrier, so
# the two writes of a round start together.

def confirming_tab(path: Path, sessions: list[str], tag: str, barrier, results) -> None:
    """`confirm 7f3a` in every session: the tab read the action before writing."""
    with MemoryStore.open(path) as store:
        for session in sessions:
            write = turn(store.session(session), "confirm 7f3a", START + SECOND, f"{session}-{tag}")
            barrier.wait()
            results.put((tag, session, store.release(write)))


def asking_tab(path: Path, sessions: list[str], tag: str, barrier, results) -> None:
    """A question in every session, slow: it read the action, with its turns, before the other tab wrote."""
    with MemoryStore.open(path) as store:
        for session in sessions:
            write = turn(store.session(session), "and what does it do to the ReplicaSet?", START + SECOND,
                         f"{session}-{tag}")
            barrier.wait()
            results.put((tag, session, store.commit_turn(write)))
