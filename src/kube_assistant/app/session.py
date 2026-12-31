"""What the two interfaces share (docs/02-architecture.md D95): the start, a message, and the session that goes on. They
differ in how they read a message and where they draw the reply, and in nothing else."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import suppress
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import RLock

from kube_assistant.orchestrator import Services, StartupError, TurnResult, build_services, run_turn

NEW_SESSION = "A new session has started."
END_SESSION = "/end"                        # what the button of a new session sends, as a user would type it
HELP = "Ask about Kubernetes. Send /help for the commands of this session."


@dataclass(frozen=True)
class Shared:
    """Once for each process. ``lock``: one turn at a time, because all of them use one connection to the memory (D98)."""

    services: Services
    lock: RLock = field(default_factory=RLock)


@dataclass(frozen=True)
class AppSession:
    shared: Shared
    user_id: str
    session_id: str

    @property
    def services(self) -> Services:
        return self.shared.services


def load(root: Path) -> Shared:
    """Raises StartupError, and nothing else."""
    return Shared(build_services(root, any_thread=True))


def open_session(shared: Shared, user_id: str) -> AppSession:
    """Raises StartupError when the memory can't be written."""
    store, session_id = shared.services.store, uuid.uuid4().hex
    with shared.lock:
        now = shared.services.now()
        with suppress(sqlite3.Error):           # it only frees space: another process may be using the file (D59)
            store.purge(now)
        try:
            store.open_session(session_id, user_id, now)
        except sqlite3.Error as error:
            problem = f"the memory can't be written ({type(error).__name__}): close what is using it, and try again"
        else:
            return AppSession(shared, user_id, session_id)
    raise StartupError(problem)


def send(app: AppSession, message: str) -> TurnResult:
    """Every message, whatever it is: a question, a confirmation or a command."""
    with app.shared.lock:
        return run_turn(app.services, app.session_id, app.user_id, message)


def going_on(app: AppSession) -> AppSession:
    """After a turn: the same, or with a new session when this one is over, because the user ended it or because it
    expired. The store says so, and not the message. When the memory fails, the same: the next turn will tell the user."""
    try:
        with app.shared.lock:
            gone = app.services.store.session(app.session_id, app.user_id, app.services.now()) is None
        return replace(app, session_id=open_session(app.shared, app.user_id).session_id) if gone else app
    except (sqlite3.Error, StartupError):
        return app
