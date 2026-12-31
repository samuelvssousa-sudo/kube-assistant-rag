"""What the two interfaces share (docs/02-architecture.md D95): the start, a message, and the session that goes on. They
differ in how they read a message and where they draw the reply, and in nothing else."""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path

from kube_assistant.orchestrator import Services, StartupError, TurnResult, build_services, run_turn

NEW_SESSION = "A new session has started."
HELP = "Ask about Kubernetes. Send /help for the commands of this session."


@dataclass(frozen=True)
class AppSession:
    services: Services
    user_id: str
    session_id: str


def start(root: Path, user_id: str) -> AppSession:
    """Raises StartupError, and nothing else."""
    return open_session(build_services(root), user_id)


def open_session(services: Services, user_id: str) -> AppSession:
    """Raises StartupError when the memory can't be written."""
    store, now, session_id = services.store, services.now(), uuid.uuid4().hex
    with suppress(sqlite3.Error):           # it only frees space: another process may be using the file (D59)
        store.purge(now)
    try:
        store.open_session(session_id, user_id, now)
    except sqlite3.Error as error:
        problem = f"the memory can't be written ({type(error).__name__}): close what is using it, and try again"
    else:
        return AppSession(services, user_id, session_id)
    raise StartupError(problem)


def send(app: AppSession, message: str) -> TurnResult:
    """Every message, whatever it is: a question, a confirmation or a command."""
    return run_turn(app.services, app.session_id, app.user_id, message)


def going_on(app: AppSession) -> AppSession:
    """After a turn: the same, or with a new session when this one is over, because the user ended it or because it
    expired. The store says so, and not the message. When the memory fails, the same: the next turn will tell the user."""
    try:
        if app.services.store.session(app.session_id, app.user_id, app.services.now()) is None:
            return replace(app, session_id=open_session(app.services, app.user_id).session_id)
    except (sqlite3.Error, StartupError):
        pass
    return app
