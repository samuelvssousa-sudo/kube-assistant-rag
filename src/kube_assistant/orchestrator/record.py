"""What is known of a turn so far, which becomes its trace whatever its end (docs/02-architecture.md §3.5, D87)."""

from __future__ import annotations

import logging
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import Any, TypeVar

from kube_assistant.llm import Completion, LLMError
from kube_assistant.orchestrator.services import Services
from kube_assistant.rules import SecretPatterns, redact
from kube_assistant.schemas.reply import Reply
from kube_assistant.schemas.turn_trace import LLMPart, Step, TurnError, TurnTrace
from kube_assistant.strict_model import StrictModel

Model = TypeVar("Model", bound=StrictModel)
_LOG = logging.getLogger(__name__)


class TurnRecord:
    def __init__(self, services: Services, session_id: str, user_id: str, now: datetime) -> None:
        self._services, self._began = services, services.timer()
        self._known = {"trace_id": services.ids.trace_id(), "session_id": session_id, "ts": now,
                       "user_hash": services.user_hash(user_id), "versions": services.settings.versions}
        self._found: dict[str, Any] = {}
        self._error: TurnError | None = None
        self._spent: defaultdict[str, float] = defaultdict(float)
        self.current: Step = "load"

    @contextmanager
    def step(self, name: Step) -> Iterator[None]:
        """Its time, and its name if it fails. A step may come back: the times are added."""
        self.current, began = name, self._services.timer()
        try:
            yield
        finally:
            self._spent[name] += self._services.timer() - began

    def note(self, **fields: object) -> None:
        self._found |= fields

    def answered(self, completion: Completion) -> None:
        self.note(llm=LLMPart(raw_output=completion.output, call=completion.trace))

    def degraded(self, error: Exception) -> None:
        self._error = _error(self.current, error, aborted=False)

    def aborted(self, error: Exception) -> None:
        self._error = _error(self.current, error, aborted=True)
        if isinstance(error, LLMError):
            self.note(llm=LLMPart(raw_output=None, call=error.trace))
        self.note(memory_writes=None, pending_action=None)

    def write(self, reply: Reply) -> TurnTrace:
        """The trace, written. The answer is worth more than its trace: neither a trace that can't be made, nor a sink
        that fails, takes it from the user."""
        times = {**self._spent, "total": self._services.timer() - self._began}
        self._known["latency_ms"] = {name: max(0, round(seconds * 1000)) for name, seconds in times.items()}
        try:
            trace = self._whole(reply)
        except Exception as error:
            trace = TurnTrace(**self._known, error=_error("trace", error, aborted=False))
        try:
            self._services.traces.write(trace)
        except Exception as error:
            _LOG.error("the trace of a turn was not written: %s", type(error).__name__)
        return trace

    def _whole(self, reply: Reply) -> TurnTrace:
        """What the model wrote is redacted here. It only read redacted text (D26), so there should be nothing to find; but
        a trace is kept, and read by others."""
        found, patterns = dict(self._found), self._services.patterns
        if (llm := found.get("llm")) is not None and llm.raw_output is not None:
            found["llm"] = LLMPart(raw_output=_redacted(llm.raw_output, patterns), call=llm.call)
        found["guard"] = [_redacted(event, patterns) for event in found.get("guard", ())]
        return TurnTrace(**self._known, **found, response=_redacted(reply, patterns), error=self._error)


def _error(step: Step, error: Exception, *, aborted: bool) -> TurnError:
    return TurnError(step=step, type=type(error).__name__, aborted=aborted)


def _redacted(model: Model, patterns: SecretPatterns) -> Model:
    def clean(value: Any) -> Any:
        if isinstance(value, str):
            return redact(value, patterns).text
        if isinstance(value, list):
            return [clean(each) for each in value]
        if isinstance(value, dict):
            return {name: clean(each) for name, each in value.items()}
        return value

    return type(model).model_validate(clean(model.model_dump(mode="json")))
