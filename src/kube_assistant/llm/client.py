"""The only door to a model (docs/02-architecture.md §3.7, D76, D77): a validated output, or an ``LLMError``.

All that is decided is here, and so it is tested with no network: how many times to try, how long to wait, what is
valid, what it cost. An output that is not valid is never asked for again: that would hide how often it happens, cost
money, and choose between answers that nobody sees.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from kube_assistant.llm.budget import RunBudget, cost_usd, highest_cost_usd
from kube_assistant.llm.errors import (
    LLMBudgetExceeded,
    LLMError,
    LLMInvalidOutput,
    LLMRejected,
    LLMSetupError,
    LLMUnavailable,
    TransportError,
)
from kube_assistant.llm.excerpt import excerpt
from kube_assistant.llm.transport import Transport
from kube_assistant.rules import SecretPatterns, redact
from kube_assistant.schemas.llm import (
    Attempt,
    Completion,
    LLMRequest,
    LLMTrace,
    Message,
    Outcome,
    Purpose,
    RawResponse,
    Usage,
)
from kube_assistant.schemas.llm_settings import LLMSettings

T = TypeVar("T", bound=BaseModel)
LEAST_USEFUL_SECONDS = 2.0                  # with less left, an attempt can't end: it isn't begun

_NO_ACCESS = (401, 403)                     # the key: nothing is wrong with the request, and no wait helps
_NOT_WHOLE = {"length": "it was cut by the token limit", "other": "the model stopped early"}


class LLM(Protocol):
    """What the orchestrator, the summary and the judges ask for."""

    def complete(self, messages: Sequence[Message], schema: type[T], *, purpose: Purpose) -> Completion[T]: ...


class LLMClient:
    def __init__(self, settings: LLMSettings, transport: Transport, patterns: SecretPatterns, *,
                 budget: RunBudget | None = None, now: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        self._settings, self._transport, self._patterns = settings, transport, patterns
        self._budget, self._now, self._sleep = budget, now, sleep

    def complete(self, messages: Sequence[Message], schema: type[T], *, purpose: Purpose) -> Completion[T]:
        """Raises only an ``LLMError``, or the ``LLMSetupError`` of a script or a recording that is wrong."""
        settings = self._settings
        request = LLMRequest(
            provider=settings.provider, model=settings.model, purpose=purpose,
            reasoning_effort=settings.reasoning_effort, max_output_tokens=settings.max_output_tokens, schema_name=schema.__name__,
            json_schema=schema.model_json_schema(), messages=tuple(messages),
        )
        call = _Call(request, self._now)
        response = self._response(request, call)
        cost = cost_usd(response, settings.prices)
        if self._budget is not None:
            self._budget.charge(cost)
        if response.finish == "refusal":
            raise self._error(LLMRejected, "the model refused", call.trace("refused", response, cost))
        output, problem = _read(response, schema)
        if output is None:
            raise self._error(LLMInvalidOutput, f"invalid output: {problem}", call.trace(
                "invalid_output", response, cost, excerpt(response.text, self._patterns)))
        return Completion[schema](output=output, trace=call.trace("ok", response, cost))

    def _response(self, request: LLMRequest, call: _Call) -> RawResponse:
        settings = self._settings
        deadline = call.started + settings.total_budget_seconds
        least = min(LEAST_USEFUL_SECONDS, settings.timeout_seconds)
        highest = highest_cost_usd(request, settings.prices) if self._budget is not None else 0.0
        self._check_budget(highest, call)
        waited = 0.0
        while True:
            began = self._now()
            response, error = self._send(request, min(settings.timeout_seconds, deadline - began))
            if error is not None and error.kind == "spend_limit":       # no call was made
                raise self._error(LLMBudgetExceeded, "the next call may not fit in the spend limit", call.trace("budget"))
            call.add(waited, self._now() - began, error)
            if response is not None:
                return response
            # No `raise` inside an `except`: the exception that was caught must not travel with ours.
            if error is not None and error.no_money:
                raise self._error(LLMBudgetExceeded, "the account has no money left", call.trace("budget"))
            if error is not None and error.status_code in _NO_ACCESS:
                raise self._unavailable(error, call)
            if error is None or not error.retryable:
                raise self._error(LLMRejected, _what(error), call.trace("rejected"))
            if self._budget is not None and error.status_code is None:
                self._budget.charge(highest)            # it may have been answered, and billed: nobody knows
            waited = max(settings.backoff_base_seconds * 2 ** (len(call.attempts) - 1), error.retry_after or 0.0)
            if len(call.attempts) > settings.retries or deadline - self._now() - waited < least:
                raise self._unavailable(error, call)
            self._check_budget(highest, call)
            self._sleep(waited)
            if deadline - self._now() < least:          # a sleep can take longer than it was asked to
                raise self._unavailable(error, call)

    def _send(self, request: LLMRequest, timeout: float) -> tuple[RawResponse | None, TransportError | None]:
        """Neither: the transport raised something that isn't its own. It is a bug, which another try doesn't fix, and
        what it says may have the key."""
        try:
            return self._transport.send(request, timeout), None
        except TransportError as error:
            return None, error.with_traceback(None)
        except LLMSetupError as error:
            error.__cause__ = error.__context__ = None      # what it came from is not of this module either
            raise
        except Exception:
            return None, None

    def _check_budget(self, highest: float, call: _Call) -> None:
        if self._budget is not None and not self._budget.allows(highest):
            raise self._error(LLMBudgetExceeded, "the next call may not fit in the budget of the run", call.trace("budget"))

    def _unavailable(self, error: TransportError, call: _Call) -> LLMError:
        return self._error(LLMUnavailable, f"{_what(error)}, attempts: {len(call.attempts)}", call.trace("unavailable"))

    def _error(self, kind: type[LLMError], what: str, trace: LLMTrace) -> LLMError:
        return kind(redact(f"{self._settings.provider}: {what}", self._patterns).text, trace)


class _Call:
    """What is known of a call so far."""

    def __init__(self, request: LLMRequest, now: Callable[[], float]) -> None:
        self.started, self.attempts = now(), []
        self._request, self._now = request, now

    def add(self, waited: float, duration: float, error: TransportError | None) -> None:
        """After ``_send``: with no error, ``trace`` says later whether a response came."""
        self.attempts.append((waited, duration, error))

    def trace(self, outcome: Outcome, response: RawResponse | None = None, cost: float | None = None,
              raw_excerpt: str | None = None) -> LLMTrace:
        attempts = []
        for number, (waited, duration, error) in enumerate(self.attempts, start=1):
            answered = response is not None and number == len(self.attempts)
            kind = error.kind if error is not None else None if answered else "unexpected"
            attempts.append(Attempt(waited_ms=_ms(waited), duration_ms=_ms(duration), error=kind,
                                    status=error.status_code if error is not None else None))
        return LLMTrace(
            provider=self._request.provider, model=self._request.model, purpose=self._request.purpose,
            schema_name=self._request.schema_name, outcome=outcome, attempts=tuple(attempts),
            latency_ms=_ms(self._now() - self.started), cost_usd=cost, raw_excerpt=raw_excerpt,
            finish=response.finish if response else None,
            **{name: getattr(response, name) if response else None for name in Usage.model_fields},
        )


def _read(response: RawResponse, schema: type[T]) -> tuple[T | None, str]:
    """The output, or what is wrong with it, without its text: pydantic's error repeats it."""
    if response.finish != "stop":           # also when the JSON is valid: it can be cut where it still closes
        return None, _NOT_WHOLE[response.finish]
    try:
        return schema.model_validate_json(response.text), ""
    except ValidationError as error:
        found = error.errors(include_url=False, include_context=False, include_input=False)
    if found[0]["type"] == "json_invalid":
        return None, "it is not JSON"
    return None, f"it doesn't match {schema.__name__}, problems: {len(found)}"


def _what(error: TransportError | None) -> str:
    if error is None:
        return "the transport failed in a way that is not its own"
    return f"status {error.status_code}" if error.status_code is not None else error.kind


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))
