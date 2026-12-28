"""The schema of the memory database, as an ordered list of migrations (D44).

The database stores its version in ``PRAGMA user_version``: the number of migrations applied. Opening
it applies the missing ones, in one transaction, and refuses a database newer than this list.

**Append only.** A migration that a database has run is never edited: a change is a new one at the
end. A test pins the hash of each, so an edit fails before any database meets it.
"""

from __future__ import annotations

MIGRATIONS: tuple[tuple[str, ...], ...] = (
    # 1: the four tables of architecture §4, with `started_at` (the 7 days) and `slot_version` (D37).
    (
        """CREATE TABLE profile_facts (
            user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
            source_message_id TEXT NOT NULL, source_excerpt TEXT NOT NULL, created_at TEXT NOT NULL,
            PRIMARY KEY (user_id, key))""",
        """CREATE TABLE incidents (
            incident_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, service TEXT NOT NULL,
            symptom TEXT NOT NULL, root_cause TEXT NOT NULL, fix TEXT, evidence TEXT NOT NULL,
            occurred_at TEXT NOT NULL, confirmed_at TEXT NOT NULL, session_id TEXT NOT NULL)""",
        "CREATE INDEX incidents_by_user ON incidents (user_id, confirmed_at)",
        # Session tables: deleted when the session ends (/end, 24 h idle, 7 days at most).
        """CREATE TABLE session_state (
            session_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, summary TEXT,
            pending_action TEXT, deferred_incident TEXT,
            slot_version INTEGER NOT NULL DEFAULT 0 CHECK (slot_version >= 0),
            started_at TEXT NOT NULL, updated_at TEXT NOT NULL)""",
        """CREATE TABLE messages (
            message_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL REFERENCES session_state (session_id) ON DELETE CASCADE,
            turn INTEGER NOT NULL CHECK (turn >= 1),
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')), content_redacted TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE (session_id, turn, role))""",
    ),
    # 2: the last turn whose messages no longer count for the profile, after `/forget profile` (D55).
    ("ALTER TABLE session_state ADD COLUMN profile_forgotten_turn INTEGER NOT NULL DEFAULT 0",),
    # 3: the last turn that the summary covers (D61). A summary from before doesn't say: it is made again.
    (
        "ALTER TABLE session_state ADD COLUMN summary_through_turn INTEGER NOT NULL DEFAULT 0",
        "UPDATE session_state SET summary = NULL",
    ),
)
