"""Turns as the orchestrator will make them, for the tests of memory/, and the two tabs of the D37 races.

A module of its own, not a test file, because the races also run in other processes, which import it.
"""

from __future__ import annotations

import sqlite3
import zlib
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kube_assistant.memory import (
    Commit,
    MemoryStore,
    check,
    check_incident,
    incident_updates,
    load_memory_settings,
    profile_updates,
)
from kube_assistant.rules import load_rules, load_secret_patterns, offer, preprocess
from kube_assistant.schemas.guard import GuardedAnswer, HeldCommand, Notice, NoticeKind, PendingAction
from kube_assistant.schemas.llm_output import IncidentCandidate, ProfileCandidate, ProfileKey
from kube_assistant.schemas.memory import SessionState, Summary, TurnWrite
from kube_assistant.schemas.profile import UserMessage

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = load_secret_patterns(ROOT / "config" / "secrets.yaml")
RULES = load_rules(ROOT / "config" / "rules.yaml")
SETTINGS = load_memory_settings(ROOT / "config" / "memory.yaml").profile
START = datetime(2026, 5, 4, 9, 0, tzinfo=UTC)
SECOND = timedelta(seconds=1)


def read(store: MemoryStore, session_id: str, user_id: str = "user-1", now: datetime = START) -> SessionState | None:
    """The session as step 1 reads it. At ``START`` no session of these tests is too old."""
    return store.session(session_id, user_id, now)


def action(token: str = "7f3a", created: datetime = START) -> PendingAction:
    command = HeldCommand(command="kubectl delete pod web-7d4 -n shop", purpose="", impact="delete Pod `web-7d4` in `shop`")
    return PendingAction(action_id=f"act-{token}", type="l2_command", commands=(command,), token=token,
                         created_at=created, turns_left=3)


def answer(text: str = "Check the events of the Pod first.", held: PendingAction | None = None) -> GuardedAnswer:
    notices = () if held is None else (Notice(kind=NoticeKind.CONFIRMATION, text=f"confirm {held.token}"),)
    return GuardedAnswer(answer=text, citations=(), commands=(), notices=notices, pending_action=held,
                         coverage="full", incident_refs=())


def turn(state: SessionState, message: str, now: datetime, tag: str = "t", held: PendingAction | None = None,
         summary: Summary | None = None) -> TurnWrite:
    """The writes of one turn on ``state``: step 1 on the message, and the LLM's answer when it gets one."""
    step_1 = preprocess(message, state.slot, now, PATTERNS)
    slot = step_1.confirmation.slot
    if step_1.reply is None and held is not None:
        slot = offer(slot, held)
    return TurnWrite(
        session_id=state.session_id, user_id=state.user_id, read_version=state.slot_version, user_message_id=f"{tag}-user",
        assistant_message_id=f"{tag}-assistant", message=step_1,
        answer=answer(held=held) if step_1.reply is None else None, slot=slot, deferred=state.deferred, summary=summary, now=now,
    )


def candidate(key: ProfileKey, value: str) -> ProfileCandidate:
    return ProfileCandidate(kind="profile", key=key, value=value)


def profile_turn(store: MemoryStore, state: SessionState, message: str, now: datetime, tag: str,
                 *candidates: ProfileCandidate) -> TurnWrite:
    """A turn whose LLM proposed ``candidates``: step 9 as the orchestrator does it, on what step 2 read."""
    write = turn(state, message, now, tag)
    current = f"{tag}-user"
    sources = (*store.profile_sources(state.session_id), UserMessage.of(current, write.message))
    decisions = [check(proposed, sources, SETTINGS) for proposed in candidates]
    update = profile_updates(decisions, store.profile(state.user_id), current)
    return TurnWrite(**{**dict(write), "answer": update.shown_in(write.answer), "profile": update.writes})


def incident(service: str = "payments-api", root_cause: str = "memory limit too low", evidence: str = "OOMKilled",
             fix: str | None = None) -> IncidentCandidate:
    return IncidentCandidate(kind="incident", service=service, symptom="restarts", root_cause=root_cause, fix=fix,
                             evidence=evidence)


def incident_turn(store: MemoryStore, state: SessionState, message: str, now: datetime, tag: str,
                  *candidates: IncidentCandidate, token: str = "1c1d", held: PendingAction | None = None) -> TurnWrite:
    """A turn whose LLM proposed ``candidates``, and maybe L2 commands: step 9 as the orchestrator does it."""
    write = turn(state, message, now, tag)
    sources = (*store.user_messages(state.session_id), UserMessage.of(f"{tag}-user", write.message))
    update = incident_updates(
        [check_incident(proposed, sources, RULES, now) for proposed in candidates],
        waiting=write.message.confirmation.slot, held=held, deferred=state.deferred,
        saved=store.incidents(state.user_id), session_id=state.session_id, new_token=lambda: token,
        new_action_id=lambda: f"act-{tag}", new_incident_id=lambda: f"inc_0000{token}", now=now,
    )
    return TurnWrite(**{**dict(write), "answer": update.shown_in(answer(held=held)), "slot": update.slot,
                        "deferred": update.deferred})


def session_with_incident(store: MemoryStore, session_id: str, token: str = "7f3a") -> SessionState:
    """A session whose first turn offered an incident."""
    state = store.open_session(session_id, "user-1", START)
    write = incident_turn(store, state, "payments-api was OOMKilled", START, f"{session_id}-0", incident(), token=token)
    write = _with_incident_id(write, f"inc_{zlib.crc32(session_id.encode()):08x}")
    assert store.commit_turn(write) is Commit.COMMITTED
    return read(store, session_id)


def _with_incident_id(write: TurnWrite, incident_id: str) -> TurnWrite:
    return TurnWrite(**{**dict(write), "slot": write.slot.model_copy(update={"incident_id": incident_id})})


def session_with_action(store: MemoryStore, session_id: str, token: str = "7f3a") -> SessionState:
    """A session whose first turn held an L2 command."""
    state = store.open_session(session_id, "user-1", START)
    assert store.commit_turn(turn(state, "how do I remove the stuck pod?", START, f"{session_id}-0",
                                  held=action(token))) is Commit.COMMITTED
    return read(store, session_id)


def dump(path: Path) -> dict[str, list[tuple]]:
    """Every row of every table, through a connection of its own."""
    with sqlite3.connect(path) as db:
        tables = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        return {table: sorted(db.execute(f"SELECT * FROM {table}").fetchall(), key=repr) for table in tables}


class DiesAt:
    """A connection that raises at its n-th statement of a turn, as a process that dies there."""

    def __init__(self, db: sqlite3.Connection, at: int) -> None:
        self.db, self.at, self.seen = db, at, 0

    def execute(self, sql: str, *parameters):
        if not sql.startswith(("BEGIN", "ROLLBACK", "PRAGMA", "VACUUM")):
            self.seen += 1
            if self.seen == self.at:
                raise RuntimeError("died here")
        return self.db.execute(sql, *parameters)

    def __getattr__(self, name: str):
        return getattr(self.db, name)


# --- the two tabs of D37 -------------------------------------------------------------------------------
# Each tab opens its own connection, reads every session as step 2 would, then waits at the barrier, so
# the two writes of a round start together.

def confirming_tab(path: Path, sessions: list[str], tag: str, barrier, results) -> None:
    """`confirm 7f3a` in every session: the tab read the action before writing."""
    with MemoryStore.open(path) as store:
        for session in sessions:
            write = turn(read(store, session), "confirm 7f3a", START + SECOND, f"{session}-{tag}")
            barrier.wait()
            results.put((tag, session, store.release(write)))


def asking_tab(path: Path, sessions: list[str], tag: str, barrier, results) -> None:
    """A question in every session, slow: it read the action, with its turns, before the other tab wrote."""
    with MemoryStore.open(path) as store:
        for session in sessions:
            write = turn(read(store, session), "and what does it do to the ReplicaSet?", START + SECOND,
                         f"{session}-{tag}")
            barrier.wait()
            results.put((tag, session, store.commit_turn(write)))
