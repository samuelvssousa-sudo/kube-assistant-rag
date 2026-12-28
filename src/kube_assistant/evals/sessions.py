"""The sessions of the memory's golden sets: a case's earlier messages go through step 1 and are written
as turns, with their replies and the summary. So a value only in a reply or in the summary is tested
where it really is, not left out by the case.
"""

from __future__ import annotations

import tempfile
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

from kube_assistant.memory import Commit, MemoryStore
from kube_assistant.rules import SecretPatterns, preprocess
from kube_assistant.schemas.guard import GuardedAnswer
from kube_assistant.schemas.memory import Summary, TurnWrite
from kube_assistant.schemas.profile import UserMessage

START = datetime(2026, 5, 4, 9, 0, tzinfo=UTC)
DEFAULT_REPLY = "OK."
USER = "user"


def message_id(session: str, index: int) -> str:
    return f"{session}-m{index}"


def play(
    store: MemoryStore, session: str, messages: Sequence[str], replies: Sequence[str], summary: str | None,
    patterns: SecretPatterns,
) -> UserMessage:
    """Open the session and write every turn but the last; the last message, as the current turn has it.
    ``summary``: the session's when that turn starts."""
    state = store.open_session(session, USER, START)
    now = START
    for index, text in enumerate(messages[:-1]):
        now += timedelta(minutes=1)
        answer = GuardedAnswer(answer=replies[index] if replies else DEFAULT_REPLY, citations=(), commands=(),
                               notices=(), pending_action=None, coverage="full", incident_refs=())
        write = TurnWrite(session_id=session, user_id=USER, read_version=state.slot_version,
                          user_message_id=message_id(session, index),
                          assistant_message_id=f"{message_id(session, index)}-reply",
                          message=preprocess(text, state.slot, now, patterns), answer=answer, slot=None, deferred=None,
                          summary=Summary(text=summary, through_turn=1) if summary and index == len(messages) - 2 else None,
                          now=now)
        if store.commit_turn(write) is not Commit.COMMITTED:
            raise RuntimeError(f"{session}: turn {index} was not written")
        state = store.session(session, USER, now)
    current = preprocess(messages[-1], state.slot, now + timedelta(minutes=1), patterns)
    return UserMessage.of(message_id(session, len(messages) - 1), current)


@contextmanager
def temporary_store() -> Iterator[MemoryStore]:
    with tempfile.TemporaryDirectory() as folder, MemoryStore.open(Path(folder) / "memory.db") as store:
        yield store
