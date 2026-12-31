"""The SQLite of the memory layer: it carries out what was decided elsewhere, atomically (§4, D37, D42-D44, D53,
D55, D58-D61, D63, D65).

No rule lives here. What may be stored, and for how long, is decided by pure functions (``retention``)
and by the types (``TurnWrite`` takes only a redacted message). This module runs SQL in transactions:

* **Every write is one ``BEGIN IMMEDIATE`` transaction**, rolled back on any exception: a turn is
  written whole or not at all.
* **A turn's profile facts are written in its transaction**, so a turn that loses the race of D37 writes
  none, and a fact can only cite a user message of its own session. An equal value is not rewritten.
* **Every write of the slot is conditional (D37).** A release or a cancel is one compare-and-clear on the
  ``action_id``: only the request that gets the row back shows the commands. Any other turn writes only
  if ``slot_version`` is still the one it read, and ``slot_version`` changes whenever the slot does, so
  a slow turn can't write back an action that another tab released.
* **An incident is written in one place: the release of its confirmation**, in the same transaction that
  empties the slot, so two tabs save it once.
* **A session command runs and is written in one transaction**, so its reply says what it really did.
* **A session is written only by its own user (D63)**: ``_OWN`` is in the condition of every write of a turn, a
  command or an end. For anybody else the session doesn't exist.
* **What is deleted leaves the disk (D65)**: ``secure_delete`` overwrites it, ``VACUUM`` drops the copies that
  SQLite left when it split a page, and a checkpoint empties the WAL, which has the older pages. ``_erase`` is the
  transaction of every deletion.
* **An expired session is gone before ``purge`` deletes it**: no read returns it, and no turn is written to it.

Times are stored as UTC text with microseconds, one format, so SQL compares them as text.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType

from pydantic import TypeAdapter

from kube_assistant.memory import retention
from kube_assistant.memory.migrations import MIGRATIONS
from kube_assistant.rules import command_reply
from kube_assistant.schemas.guard import Pending, PendingIncident
from kube_assistant.schemas.incident import Incident, IncidentDraft
from kube_assistant.schemas.memory import CommandRun, CommandWrite, Commit, SessionState, Summary, Turn, TurnWrite
from kube_assistant.schemas.profile import ProfileFact, UserMessage
from kube_assistant.schemas.session_command import CommandKind

BUSY_TIMEOUT = 5.0          # seconds a write waits for another one before it fails (§3.7)
_SLOT = TypeAdapter(Pending)
_LIVE = "updated_at > :idle_until AND started_at > :started_until"       # `retention`, asked in SQL (D59)
_OWN = f"session_id = :session AND user_id = :user AND {_LIVE}"            # what a write may touch (D63)
_INCIDENT_COLUMNS = (
    "incident_id", "service", "symptom", "root_cause", "fix", "evidence", "occurred_at", "confirmed_at", "session_id",
)


class MemoryStoreError(Exception):
    """The database can't be used as it is: the message says why and what to do."""


class MemoryStore:
    """One connection. Another process opens its own, and so does another thread, or it takes turns with a lock."""

    def __init__(self, connection: sqlite3.Connection) -> None:
        self._db = connection

    @classmethod
    def open(cls, path: Path, busy_timeout: float = BUSY_TIMEOUT, *, any_thread: bool = False) -> MemoryStore:
        """Open the database at ``path``, creating it, and migrate it to this code's version (D44). ``any_thread``: for who
        holds a lock during each use, and all of a turn is one: a transaction is of the connection, not of the thread (D98)."""
        db = sqlite3.connect(path, autocommit=True, timeout=busy_timeout, check_same_thread=not any_thread)
        try:
            db.execute(f"PRAGMA busy_timeout = {round(busy_timeout * 1000)}")
            db.execute("PRAGMA foreign_keys = ON")              # the messages go with their session
            db.execute("PRAGMA secure_delete = ON")             # zeros over what is deleted (D65)
            db.execute("PRAGMA temp_store = MEMORY")            # a `VACUUM` writes no copy to another file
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
        return self.session(session_id, user_id, now)

    def session(self, session_id: str, user_id: str, now: datetime) -> SessionState | None:
        """The state of the session. None: this user has none with that ID at ``now``. Ended, expired and
        another user's are the same answer, so it tells nobody that a session exists."""
        row = self._db.execute(
            "SELECT session_id, user_id, started_at, updated_at, summary, pending_action, slot_version,"
            " deferred_incident, summary_through_turn"
            " FROM session_state WHERE session_id = ? AND user_id = ?",
            (session_id, user_id),
        ).fetchone()
        if row is None:
            return None
        session, user, started, updated, summary, slot, version, deferred, through = row
        if retention.expired(datetime.fromisoformat(started), datetime.fromisoformat(updated), now):
            return None
        return SessionState(
            session_id=session, user_id=user, started_at=datetime.fromisoformat(started),
            updated_at=datetime.fromisoformat(updated),
            summary=None if summary is None else Summary(text=summary, through_turn=through),
            slot=None if slot is None else _SLOT.validate_json(slot), slot_version=version,
            deferred=None if deferred is None else IncidentDraft.model_validate_json(deferred),
        )

    def last_turn(self, session_id: str) -> int:
        """The number of the last stored turn; 0: none yet."""
        return self._db.execute(
            "SELECT coalesce(max(turn), 0) FROM messages WHERE session_id = ?", (session_id,)
        ).fetchone()[0]

    def turns(self, session_id: str, first: int, last: int) -> tuple[Turn, ...]:
        """The stored turns ``first`` to ``last``, oldest first, whoever answered them (D60)."""
        rows = self._db.execute(
            "SELECT u.turn, u.content_redacted, a.content_redacted FROM messages u"
            " JOIN messages a ON a.session_id = u.session_id AND a.turn = u.turn AND a.role = 'assistant'"
            " WHERE u.session_id = ? AND u.role = 'user' AND u.turn BETWEEN ? AND ? ORDER BY u.turn",
            (session_id, first, last),
        )
        return tuple(Turn(number=number, user=user, assistant=assistant) for number, user, assistant in rows)

    def user_messages(self, session_id: str) -> tuple[UserMessage, ...]:
        """The sources of an incident's evidence, oldest first: never a reply, never the summary (§4)."""
        return self._user_messages(session_id, "0")

    def profile_sources(self, session_id: str) -> tuple[UserMessage, ...]:
        """The sources of the profile: ``user_messages`` without those before a ``/forget profile`` (D55)."""
        return self._user_messages(session_id, "s.profile_forgotten_turn")

    def _user_messages(self, session_id: str, after_turn: str) -> tuple[UserMessage, ...]:
        rows = self._db.execute(
            "SELECT m.message_id, m.content_redacted FROM messages m JOIN session_state s USING (session_id)"
            f" WHERE session_id = ? AND m.role = 'user' AND m.turn > {after_turn} ORDER BY m.turn",
            (session_id,),
        )
        return tuple(UserMessage(message_id=message_id, text=text) for message_id, text in rows)

    def profile(self, user_id: str) -> tuple[ProfileFact, ...]:
        """The user's profile, by key: what the context shows, and what the next fact is compared with."""
        rows = self._db.execute(
            "SELECT key, value, source_message_id, source_excerpt, created_at FROM profile_facts"
            " WHERE user_id = ? ORDER BY key",
            (user_id,),
        )
        return tuple(
            ProfileFact(key=key, value=value, source_message_id=source, source_excerpt=excerpt,
                        created_at=datetime.fromisoformat(created))
            for key, value, source, excerpt, created in rows
        )

    def incidents(self, user_id: str) -> tuple[Incident, ...]:
        """The user's incidents, the last confirmed first: for `/memory`, and for ``relevant_incidents``."""
        rows = self._db.execute(
            f"SELECT {', '.join(_INCIDENT_COLUMNS)} FROM incidents WHERE user_id = ?"
            " ORDER BY confirmed_at DESC, incident_id",
            (user_id,),
        )
        return tuple(
            Incident(**{**fields, "occurred_at": datetime.fromisoformat(fields["occurred_at"]),
                        "confirmed_at": datetime.fromisoformat(fields["confirmed_at"])})
            for fields in (dict(zip(_INCIDENT_COLUMNS, row, strict=True)) for row in rows)
        )

    # --- `/forget` (D55) -------------------------------------------------------------------------------

    def forget_incident(self, user_id: str, incident_id: str) -> bool:
        """False: the user has no such incident. Another user's is not named, nor touched."""
        with self._erase():
            return self._forget_incident(user_id, incident_id)

    def forget_profile(self, user_id: str) -> int:
        """Delete the profile; the number of facts deleted. What the user said so far in their open sessions
        no longer counts, or the next proposal of the LLM would write it back."""
        with self._erase():
            return self._forget_profile(user_id)

    def forget_all(self, user_id: str) -> int:
        """The profile, the incidents, and the incidents not confirmed yet; the number of rows deleted. L2
        commands that wait in the slot are no memory: they stay."""
        with self._erase():
            facts, incidents, _ = self._forget_all(user_id)
            return facts + incidents

    def _forget_incident(self, user_id: str, incident_id: str) -> bool:
        return self._db.execute(
            "DELETE FROM incidents WHERE user_id = ? AND incident_id = ?", (user_id, incident_id)
        ).rowcount > 0

    def _forget_all(self, user_id: str) -> tuple[int, int, int]:
        """The facts and the incidents deleted, and the sessions that had an incident not confirmed yet."""
        facts = self._forget_profile(user_id)
        discarded = self._db.execute(
            "UPDATE session_state SET deferred_incident = NULL, pending_action ="
            " CASE json_extract(pending_action, '$.type') WHEN 'save_incident' THEN NULL ELSE pending_action END"
            " WHERE user_id = ? AND (deferred_incident IS NOT NULL"
            " OR json_extract(pending_action, '$.type') = 'save_incident')",
            (user_id,),
        ).rowcount
        return facts, self._db.execute("DELETE FROM incidents WHERE user_id = ?", (user_id,)).rowcount, discarded

    def _forget_profile(self, user_id: str) -> int:
        """``slot_version`` grows, so a turn that read the profile before is not written after (D42)."""
        self._db.execute(
            "UPDATE session_state SET slot_version = slot_version + 1, profile_forgotten_turn ="
            " (SELECT coalesce(max(turn), 0) FROM messages WHERE messages.session_id = session_state.session_id)"
            " WHERE user_id = ?",
            (user_id,),
        )
        return self._db.execute("DELETE FROM profile_facts WHERE user_id = ?", (user_id,)).rowcount

    # --- the session commands (D58) --------------------------------------------------------------------

    def run_command(self, write: CommandWrite) -> CommandRun:
        """Run `/memory`, `/forget …` or `/end` for the session's user, and write it as a turn with its reply.
        All of it, or nothing. `/end` writes no turn: the session is gone."""
        command, user = write.message.to_run, write.user_id
        with self._write() if command.kind is CommandKind.SHOW_MEMORY else self._erase():
            if command.kind is CommandKind.END_SESSION:
                ended = self._db.execute(
                    f"DELETE FROM session_state WHERE {_OWN} AND slot_version = :read",
                    {"read": write.read_version, **_own(write)},
                ).rowcount
                if not ended:
                    return CommandRun(commit=self._why_not(write), reply=None)
                return CommandRun(commit=Commit.COMMITTED,
                                  reply=command_reply(command, self.profile(user), self.incidents(user)))
            slot = write.message.confirmation.slot              # the command took a turn of it (D57)
            changed = self._db.execute(
                "UPDATE session_state SET pending_action = :slot, updated_at = :now,"
                " slot_version = slot_version + (pending_action IS NOT :slot)"
                f" WHERE {_OWN} AND slot_version = :read",
                {"slot": None if slot is None else slot.model_dump_json(), "now": _text(write.now),
                 "read": write.read_version, **_own(write)},
            ).rowcount
            if not changed:
                return CommandRun(commit=self._why_not(write), reply=None)
            profile, incidents, discarded = self.profile(user), self.incidents(user), 0
            match command.kind:
                case CommandKind.FORGET_INCIDENT:
                    profile, incidents = (), tuple(each for each in incidents if each.incident_id == command.incident_id)
                    self._forget_incident(user, command.incident_id)
                case CommandKind.FORGET_PROFILE:
                    self._forget_profile(user)
                case CommandKind.FORGET_ALL:
                    *_, discarded = self._forget_all(user)
            reply = command_reply(command, profile, incidents, discarded > 0)
            self._append(write, reply)
        return CommandRun(commit=Commit.COMMITTED, reply=reply)

    # --- the end of a session --------------------------------------------------------------------------

    def end_session(self, session_id: str, user_id: str) -> bool:
        """The session goes now, with everything it holds. False: this user has none with that ID. A `/end` that
        the user typed goes through ``run_command``."""
        with self._erase():
            return self._db.execute(
                "DELETE FROM session_state WHERE session_id = ? AND user_id = ?", (session_id, user_id)
            ).rowcount > 0

    def purge(self, now: datetime) -> int:
        """Delete the sessions that ``retention`` says are gone at ``now``; the number deleted. It only frees
        space: they were already gone for every read and every write (D59)."""
        with self._erase():
            return self._db.execute(
                f"DELETE FROM session_state WHERE NOT ({_LIVE})", _cutoffs(now)
            ).rowcount

    # --- turns ---------------------------------------------------------------------------------------

    def commit_turn(self, write: TurnWrite) -> Commit:
        """A turn that didn't release or cancel: written only if the slot is still the one it read."""
        if write.message.confirmation.outcome in ("released", "cancelled"):
            raise ValueError("a release or a cancel goes through `release` or `cancel` (D37)")
        slot = None if write.slot is None else write.slot.model_dump_json()
        deferred = None if write.deferred is None else write.deferred.model_dump_json()
        summary, through = (None, 0) if write.summary is None else (write.summary.text, write.summary.through_turn)
        with self._write():
            changed = self._db.execute(
                "UPDATE session_state SET pending_action = :slot, deferred_incident = :deferred,"
                # Another tab may have summarized further meanwhile: never back to fewer turns (D61).
                " summary = CASE WHEN :through > summary_through_turn THEN :summary ELSE summary END,"
                " summary_through_turn = max(:through, summary_through_turn),"
                " updated_at = :now, slot_version = slot_version + (pending_action IS NOT :slot)"
                f" WHERE {_OWN} AND slot_version = :read",
                {"slot": slot, "deferred": deferred, "summary": summary, "through": through, "now": _text(write.now),
                 "read": write.read_version, **_own(write)},
            ).rowcount
            if not changed:
                return self._why_not(write)
            self._append(write, write.answer_text)
            self._save_profile(write)
        return Commit.COMMITTED

    def release(self, write: TurnWrite) -> Commit:
        """``confirm TOKEN``: COMMITTED only for the one request that empties the slot (D37). An incident is
        saved with it."""
        return self._clear(write, "released")

    def cancel(self, write: TurnWrite) -> Commit:
        return self._clear(write, "cancelled")

    def _clear(self, write: TurnWrite, outcome: str) -> Commit:
        if write.message.confirmation.outcome != outcome:
            raise ValueError(f"only a message that step 1 found {outcome} goes through here")
        with self._write():
            cleared = self._db.execute(
                "UPDATE session_state SET pending_action = NULL, slot_version = slot_version + 1, updated_at = :now"
                f" WHERE {_OWN} AND json_extract(pending_action, '$.action_id') = :action"
                " RETURNING session_id",
                {"now": _text(write.now), "action": write.message.confirmation.action_id, **_own(write)},
            ).fetchall()
            if not cleared:
                return self._why_not(write)
            self._append(write, write.answer_text)
            if outcome == "released" and isinstance(write.message.confirmation.action, PendingIncident):
                self._save_incident(write, write.message.confirmation.action)
        return Commit.COMMITTED

    def _append(self, write: TurnWrite | CommandWrite, reply: str) -> None:
        (turn,) = self._db.execute(
            "SELECT coalesce(max(turn), 0) + 1 FROM messages WHERE session_id = ?", (write.session_id,)
        ).fetchone()
        for message_id, role, text in (
            (write.user_message_id, "user", write.message.text),
            (write.assistant_message_id, "assistant", reply),
        ):
            self._db.execute(
                "INSERT INTO messages (message_id, session_id, turn, role, content_redacted, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (message_id, write.session_id, turn, role, text, _text(write.now)),
            )

    def _save_profile(self, write: TurnWrite) -> None:
        """Upsert each fact for the session's user. An equal value keeps its row, and its first excerpt."""
        for fact in write.profile:
            cited = self._db.execute(
                "SELECT 1 FROM messages WHERE message_id = ? AND session_id = ? AND role = 'user'",
                (fact.source_message_id, write.session_id),
            ).fetchone()
            if cited is None:
                raise ValueError(f"a profile fact cites {fact.source_message_id!r}, no user message of this session")
            self._db.execute(
                "INSERT INTO profile_facts (user_id, key, value, source_message_id, source_excerpt, created_at)"
                " SELECT user_id, :key, :value, :source, :excerpt, :now FROM session_state WHERE session_id = :session"
                " ON CONFLICT (user_id, key) DO UPDATE SET value = excluded.value,"
                " source_message_id = excluded.source_message_id, source_excerpt = excluded.source_excerpt,"
                " created_at = excluded.created_at WHERE profile_facts.value IS NOT excluded.value",
                {"key": fact.key, "value": fact.value, "source": fact.source_message_id, "excerpt": fact.excerpt,
                 "now": _text(write.now), "session": write.session_id},
            )

    def _save_incident(self, write: TurnWrite, pending: PendingIncident) -> None:
        """What the user confirmed, word for word, for the session's user."""
        incident = pending.incident
        self._db.execute(
            "INSERT INTO incidents (user_id, incident_id, service, symptom, root_cause, fix, evidence, occurred_at,"
            " confirmed_at, session_id) SELECT user_id, ?, ?, ?, ?, ?, ?, ?, ?, session_id FROM session_state"
            " WHERE session_id = ?",
            (pending.incident_id, incident.service, incident.symptom, incident.root_cause, incident.fix,
             incident.evidence, _text(incident.occurred_at), _text(write.now), write.session_id),
        )

    def _why_not(self, write: TurnWrite | CommandWrite) -> Commit:
        exists = self._db.execute(f"SELECT 1 FROM session_state WHERE {_OWN}", _own(write)).fetchone()
        return Commit.SLOT_CHANGED if exists else Commit.SESSION_GONE

    @contextmanager
    def snapshot(self) -> Iterator[None]:
        """Several reads of one moment: no turn of another tab is written between them."""
        self._db.execute("BEGIN")
        try:
            yield
        finally:
            self._db.execute("ROLLBACK")                        # it wrote nothing

    @contextmanager
    def _erase(self) -> Iterator[None]:
        """A transaction that deletes, and then what it deleted leaves the file and the WAL (D65).

        The deletion is already committed, so it is no error of it when these can't finish: another tab may be writing,
        or reading the older pages. What was deleted then stays until the next ones, which `purge` tries again (K29)."""
        with self._write():
            yield
        for statement in ("VACUUM", "PRAGMA wal_checkpoint(TRUNCATE)"):
            with suppress(sqlite3.OperationalError):
                self._db.execute(statement).fetchall()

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


def _cutoffs(now: datetime) -> dict[str, str]:
    """The parameters of ``_LIVE``."""
    idle_until, started_until = retention.cutoffs(now)
    return {"idle_until": _text(idle_until), "started_until": _text(started_until)}


def _own(write: TurnWrite | CommandWrite) -> dict[str, str]:
    """The parameters of ``_OWN``."""
    return {"session": write.session_id, "user": write.user_id, **_cutoffs(write.now)}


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
