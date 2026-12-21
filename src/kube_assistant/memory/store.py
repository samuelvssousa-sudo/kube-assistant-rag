"""The SQLite of the memory layer: it carries out what was decided elsewhere, atomically (§4, D37, D42-D44).

No rule lives here. What may be stored, and for how long, is decided by pure functions (``retention``)
and by the types (``TurnWrite`` takes only a redacted message). This module runs SQL in transactions:

* **Every write is one ``BEGIN IMMEDIATE`` transaction**, rolled back on any exception: a turn is
  written whole or not at all.
* **Every write of the slot is conditional (D37).** A release or a cancel is one compare-and-clear on the
  ``action_id``: only the request that gets the row back shows the commands. Any other turn writes only
  if ``slot_version`` is still the one it read, and ``slot_version`` changes whenever the slot does, so
  a slow turn can't write back an action that another tab released.

Times are stored as UTC text with microseconds, one format, so SQL compares them as text.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from kube_assistant.memory import retention
from kube_assistant.memory.migrations import MIGRATIONS
from kube_assistant.schemas.guard import PendingAction
from kube_assistant.schemas.memory import Commit, SessionState, TurnWrite

BUSY_TIMEOUT = 5.0          # seconds a write waits for another one before it fails (§3.7)


class MemoryStoreError(Exception):
    """The database can't be used as it is: the message says why and what to do."""


class MemoryStore:
    """One connection: each thread or process opens its own."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection

    @classmethod
    def open(cls, path: Path, busy_timeout: float = BUSY_TIMEOUT) -> MemoryStore:
        """Open the database at ``path``, creating it, and migrate it to this code's version (D44)."""
        db = sqlite3.connect(path, autocommit=True, timeout=busy_timeout)
        try:
            db.execute(f"PRAGMA busy_timeout = {round(busy_timeout * 1000)}")
            db.execute("PRAGMA foreign_keys = ON")              # the messages go with their session
            _refuse_a_newer_database(db, path)                  # before anything writes to the file
            if db.execute("PRAGMA journal_mode = WAL").fetchone()[0] != "wal":
                raise MemoryStoreError(f"{path}: SQLite refused the WAL journal, so readers would block the writes")
            _migrate(db, path)
        except BaseException:
            db.close()
            raise
        return cls(db)

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> MemoryStore:
        return self

    def __exit__(self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None) -> None:
        self.close()

    # --- sessions ------------------------------------------------------------------------------------

    def open_session(self, session_id: str, user_id: str, now: datetime) -> SessionState:
        with self._write():
            self._db.execute(
                "INSERT INTO session_state (session_id, user_id, started_at, updated_at) VALUES (?, ?, ?, ?)",
                (session_id, user_id, _text(now), _text(now)),
            )
        return self.session(session_id)

    def session(self, session_id: str) -> SessionState | None:
        """What step 2 reads: the state of the session, or None when it is gone."""
        row = self._db.execute(
            "SELECT session_id, user_id, started_at, updated_at, summary, pending_action, slot_version"
            " FROM session_state WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        session, user, started, updated, summary, slot, version = row
        return SessionState(
            session_id=session, user_id=user, started_at=datetime.fromisoformat(started),
            updated_at=datetime.fromisoformat(updated), summary=summary,
            slot=None if slot is None else PendingAction.model_validate_json(slot), slot_version=version,
        )

    def end_session(self, session_id: str) -> bool:
        """``/end``: the session goes now, with everything it holds. False: it was already gone."""
        with self._write():
            return self._db.execute("DELETE FROM session_state WHERE session_id = ?", (session_id,)).rowcount > 0

    def purge(self, now: datetime) -> int:
        """Delete the sessions that ``retention`` says are gone at ``now``; the number deleted."""
        idle_until, started_until = retention.cutoffs(now)
        with self._write():
            return self._db.execute(
                "DELETE FROM session_state WHERE updated_at <= ? OR started_at <= ?",
                (_text(idle_until), _text(started_until)),
            ).rowcount

    # --- turns ---------------------------------------------------------------------------------------

    def commit_turn(self, write: TurnWrite) -> Commit:
        """A turn that didn't release or cancel: written only if the slot is still the one it read."""
        if write.message.confirmation.outcome in ("released", "cancelled"):
            raise ValueError("a release or a cancel goes through `release` or `cancel` (D37)")
        slot = None if write.slot is None else write.slot.model_dump_json()
        with self._write():
            changed = self._db.execute(
                "UPDATE session_state SET pending_action = :slot, summary = coalesce(:summary, summary),"
                " updated_at = :now, slot_version = slot_version + (pending_action IS NOT :slot)"
                " WHERE session_id = :session AND slot_version = :read",
                {"slot": slot, "summary": write.summary, "now": _text(write.now), "session": write.session_id,
                 "read": write.read_version},
            ).rowcount
            if not changed:
                return self._why_not(write.session_id)
            self._append(write)
        return Commit.COMMITTED

    def release(self, write: TurnWrite) -> Commit:
        """``confirm TOKEN``: COMMITTED only for the one request that empties the slot (D37)."""
        return self._clear(write, "released")

    def cancel(self, write: TurnWrite) -> Commit:
        return self._clear(write, "cancelled")

    def _clear(self, write: TurnWrite, outcome: str) -> Commit:
        if write.message.confirmation.outcome != outcome:
            raise ValueError(f"only a message that step 1 found {outcome} goes through here")
        with self._write():
            cleared = self._db.execute(
                "UPDATE session_state SET pending_action = NULL, slot_version = slot_version + 1, updated_at = ?"
                " WHERE session_id = ? AND json_extract(pending_action, '$.action_id') = ? RETURNING session_id",
                (_text(write.now), write.session_id, write.message.confirmation.action_id),
            ).fetchall()
            if not cleared:
                return self._why_not(write.session_id)
            self._append(write)
        return Commit.COMMITTED

    def _append(self, write: TurnWrite) -> None:
        (turn,) = self._db.execute(
            "SELECT coalesce(max(turn), 0) + 1 FROM messages WHERE session_id = ?", (write.session_id,)
        ).fetchone()
        for message_id, role, text in (
            (write.user_message_id, "user", write.message.text),
            (write.assistant_message_id, "assistant", write.answer_text),
        ):
            self._db.execute(
                "INSERT INTO messages (message_id, session_id, turn, role, content_redacted, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, write.session_id, turn, role, text, _text(write.now)),
            )

    def _why_not(self, session_id: str) -> Commit:
        exists = self._db.execute("SELECT 1 FROM session_state WHERE session_id = ?", (session_id,)).fetchone()
        return Commit.SLOT_CHANGED if exists else Commit.SESSION_GONE

    @contextmanager
    def _write(self) -> Iterator[None]:
        """One transaction, which takes the write lock at once: committed whole, or rolled back."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise


def _text(moment: datetime) -> str:
    if moment.utcoffset() is None:
        raise ValueError("a time without a time zone can't be compared with the stored ones")
    return moment.astimezone(UTC).isoformat(timespec="microseconds")


def _version(db: sqlite3.Connection) -> int:
    return db.execute("PRAGMA user_version").fetchone()[0]


def _refuse_a_newer_database(db: sqlite3.Connection, path: Path) -> None:
    found, known = _version(db), len(MIGRATIONS)
    if found > known:
        raise MemoryStoreError(
            f"{path}: the memory database is at schema version {found}, and this code knows only up to {known}."
            " It was written by a newer version of kube-assistant: update the code. A database is never"
            " migrated back, so it was left untouched."
        )


def _migrate(db: sqlite3.Connection, path: Path) -> None:
    """Apply the missing migrations in one transaction: another process may be doing the same."""
    db.execute("BEGIN IMMEDIATE")
    try:
        _refuse_a_newer_database(db, path)                  # again, now that nobody else can write
        for migration in MIGRATIONS[_version(db):]:
            for statement in migration:
                db.execute(statement)
        db.execute(f"PRAGMA user_version = {len(MIGRATIONS)}")
        db.execute("COMMIT")
    except BaseException:
        db.execute("ROLLBACK")
        raise
