"""Real answers in the tests, with no network and no cost (D78).

A recording is a JSONL file, one line per call: the request with its messages, so that a review sees what was sent,
the response and the day. No HTTP header is in it: a transport doesn't give them.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from kube_assistant.llm.errors import NotRecorded, RecordingRefused
from kube_assistant.llm.excerpt import secret_kinds
from kube_assistant.llm.transport import Transport
from kube_assistant.rules import SecretPatterns
from kube_assistant.schemas.llm import LLMRequest, Message, Purpose, RawResponse, ReasoningEffort
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError


def _sha256(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class RecordedRequest(StrictModel):
    """The request, with the hash of its schema: the schema is in the code."""

    provider: str
    model: str
    purpose: Purpose
    reasoning_effort: ReasoningEffort
    max_output_tokens: int
    schema_name: str
    schema_sha256: str
    messages: tuple[Message, ...]

    @classmethod
    def of(cls, request: LLMRequest) -> RecordedRequest:
        return cls(**request.model_dump(exclude={"json_schema"}), schema_sha256=_sha256(request.json_schema))

    @property
    def key(self) -> str:
        """Any change in the prompt, the model, a parameter or the schema is another one: the old answer is not its."""
        return _sha256(self.model_dump(mode="json"))


class Recorded(StrictModel):
    key: str
    recorded_at: datetime
    request: RecordedRequest
    response: RawResponse


class RecordingTransport:
    """Sends with ``real``, and appends each response to ``path``. It is never turned on by a setting or by the
    environment: somebody writes it in the code of the run that records."""

    def __init__(self, real: Transport, path: Path, patterns: SecretPatterns, *,
                 now: Callable[[], datetime] = lambda: datetime.now(UTC)) -> None:
        self._real, self._path, self._patterns, self._now = real, path, patterns, now

    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        """Raises RecordingRefused when R4 finds anything. Step 1 has redacted the messages, so a finding is something
        that escaped it, and a redacted recording would hide that. The request is checked before it is sent."""
        self._refuse_secrets("request", *(message.content for message in request.messages))
        response = self._real.send(request, timeout)
        self._refuse_secrets("response", response.text)
        recorded = RecordedRequest.of(request)
        line = Recorded(key=recorded.key, recorded_at=self._now(), request=recorded, response=response).model_dump_json()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8", newline="\n") as file:
            file.write(line + "\n")
        return response

    def _refuse_secrets(self, where: str, *texts: str) -> None:
        if kinds := {kind for text in texts for kind in secret_kinds(text, self._patterns)}:
            raise RecordingRefused(f"not recorded: R4 found a secret in the {where} ({', '.join(sorted(kinds))}). "
                                   "It should have been redacted before: find where it escaped")


class ReplayTransport:
    """Answers from a recording, and from nothing else. A request that was recorded twice has its last response."""

    def __init__(self, path: Path) -> None:
        self._name, self._responses = path.name, {line.key: line.response for line in read_recording(path)}

    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        key = RecordedRequest.of(request).key
        if key not in self._responses:
            raise NotRecorded(f"not recorded: {self._name} has no request {key[:12]}. The prompt, the model, a "
                              "parameter or the schema changed: record it again")
        return self._responses[key]


def read_recording(path: Path) -> list[Recorded]:
    """Raises InvalidFileError, also when a request was edited and its key is no longer its own."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as error:
        raise InvalidFileError(path, f"cannot be read ({type(error).__name__})") from error
    found = []
    for number, line in enumerate(lines, start=1):
        try:
            recorded = Recorded.model_validate_json(line)
        except ValidationError as error:
            raise InvalidFileError(path, f"line {number} is not a recorded call: {error.errors()[0]['msg']}") from error
        if recorded.key != recorded.request.key:
            raise InvalidFileError(path, f"line {number}: the request is not the one that was recorded")
        found.append(recorded)
    return found
