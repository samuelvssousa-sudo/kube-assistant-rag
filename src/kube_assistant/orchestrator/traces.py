"""Where the trace of a turn goes, and what it has instead of the user's ID (docs/02-architecture.md §3.5, D87)."""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from datetime import UTC
from pathlib import Path
from typing import Protocol

from kube_assistant.schemas.turn_trace import TurnTrace
from kube_assistant.yaml_files import InvalidFileError

SALT_BYTES = 32


class TraceSink(Protocol):
    def write(self, trace: TurnTrace) -> None: ...


class TraceList:
    """In memory, for the tests and the evaluation."""

    def __init__(self) -> None:
        self.traces: list[TurnTrace] = []

    def write(self, trace: TurnTrace) -> None:
        self.traces.append(trace)


class JsonlTraces:
    """One line for each turn, in the file of its day (UTC): ``2026-05-04.jsonl``."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder

    def write(self, trace: TurnTrace) -> None:
        self._folder.mkdir(parents=True, exist_ok=True)
        path = self._folder / f"{trace.ts.astimezone(UTC).date().isoformat()}.jsonl"
        with path.open("ab") as file:
            file.write(trace.model_dump_json().encode("utf-8") + b"\n")         # one write: two tabs don't mix their lines


def user_hash(user_id: str, salt: bytes) -> str:
    """The same for all the turns of a user on this machine. Without the salt, a short ID is found by trying them all."""
    return hmac.new(salt, user_id.encode("utf-8"), hashlib.sha256).hexdigest()


def load_salt(path: Path) -> bytes:
    """The salt of this machine, made the first time. It is in no trace and not in git; without it, the hashes of the old
    traces are of nobody. Raises InvalidFileError."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="ascii") as file:
            file.write(secrets.token_hex(SALT_BYTES))
    except FileExistsError:
        pass
    except OSError as error:
        raise InvalidFileError(path, f"cannot be written ({type(error).__name__})") from error
    try:
        salt = bytes.fromhex(path.read_text(encoding="ascii"))
    except (OSError, ValueError):
        salt = b""
    if len(salt) != SALT_BYTES:
        raise InvalidFileError(path, "is not a salt", "delete it, and the next start makes another")
    return salt
