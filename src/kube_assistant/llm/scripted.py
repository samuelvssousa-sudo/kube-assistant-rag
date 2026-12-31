"""A model that says what a test wrote, and fails when a test wants (D76).

The fake is a transport, and not an ``LLM``: so the validation, the retries and the deadline run in the tests of
whoever uses it, and a script that is wrong fails as a real model would.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from kube_assistant.llm.errors import ScriptExhausted, TransportError
from kube_assistant.schemas.llm import Finish, LLMRequest, RawResponse


@dataclass(frozen=True)
class Reply:
    text: str
    finish: Finish = "stop"
    input_tokens: int = 1000
    output_tokens: int = 100


@dataclass(frozen=True)
class Fail:
    """A timeout takes all the time that the call had. The others take none, but inside a ``Slow``."""

    kind: Literal["timeout", "connection", "status", "quota", "spend_limit"]
    status: int | None = None
    retry_after: float | None = None


@dataclass(frozen=True)
class Slow:
    """Takes this long, and then does the step. If the call doesn't have that long, it times out."""

    seconds: float
    then: Step


Step = Reply | Fail | Slow


class FakeClock:
    """A clock that only moves when somebody waits, so no test does."""

    def __init__(self) -> None:
        self.time = 0.0

    def now(self) -> float:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += seconds


class ScriptedTransport:
    """``requests`` and ``timeouts``: what it was given. Its ``clock`` is the one to give to the client."""

    def __init__(self, script: Sequence[Step], clock: FakeClock | None = None) -> None:
        self.clock = clock or FakeClock()
        self.requests: list[LLMRequest] = []
        self.timeouts: list[float] = []
        self._script = tuple(script)

    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        if len(self.requests) == len(self._script):
            raise ScriptExhausted(f"the script has {len(self._script)} steps, and this is one call more")
        step = self._script[len(self.requests)]
        self.requests.append(request)
        self.timeouts.append(timeout)
        while isinstance(step, Slow):
            if step.seconds >= timeout:
                step = Fail("timeout")
                break
            self.clock.sleep(step.seconds)
            timeout, step = timeout - step.seconds, step.then
        if isinstance(step, Reply):
            return RawResponse(text=step.text, finish=step.finish, input_tokens=step.input_tokens, output_tokens=step.output_tokens)
        if step.kind == "timeout":
            self.clock.sleep(timeout)
        raise TransportError(step.kind, step.status, step.retry_after)


def scripted_outputs(*outputs: BaseModel) -> ScriptedTransport:
    """One reply for each, as the model would write it."""
    return ScriptedTransport([Reply(output.model_dump_json()) for output in outputs])
