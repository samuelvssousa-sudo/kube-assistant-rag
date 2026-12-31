"""How a call can fail (D76, D77).

* ``LLMError``: what the caller gets, always with the ``LLMTrace`` of the call.
* ``TransportError``: what a transport raises, for the client only. It has no message, because the text of an SDK's
  exception can bring headers, and the key is in one.
* ``LLMSetupError``: a test or a recording that is wrong, and not a model that failed. The client lets it through.

No message here has text of a provider, of the model or of the user.
"""

from __future__ import annotations

import math
from typing import Literal

from kube_assistant.schemas.llm import LLMTrace


class LLMError(Exception):
    """The base of the four. The turn is aborted (docs/02-architecture.md §3.7)."""

    def __init__(self, message: str, trace: LLMTrace) -> None:
        super().__init__(message)
        self.trace = trace


class LLMUnavailable(LLMError):
    """No answer: the network, a 5xx or a 429, after the retries or the deadline; or a key that the provider refuses."""


class LLMRejected(LLMError):
    """The provider or the model refuses this request, and would refuse it again: a wrong model or size, or its subject."""


class LLMInvalidOutput(LLMError):
    """The model answered, and the answer is not usable. Its text is only in ``trace.raw_excerpt``."""


class LLMBudgetExceeded(LLMError):
    """There is no money for the call: it may not fit in what is left of the run or of the project, so it wasn't made; or the
    provider says that the account has none (D92, D93)."""


class TransportError(Exception):
    """``quota``: a 429 that no wait solves, because the money is over. ``spend_limit``: our own limit, and no call was made."""

    def __init__(self, kind: Literal["timeout", "connection", "status", "quota", "spend_limit"],
                 status_code: int | None = None, retry_after: float | None = None) -> None:
        if (kind in ("status", "quota")) != (status_code is not None):
            raise ValueError("a transport error has a status code exactly when the provider answered with one")
        super().__init__(kind, status_code)
        self.kind = kind
        self.status_code = status_code
        # In seconds. A provider can send anything: what is no wait is ignored.
        self.retry_after = retry_after if retry_after is not None and math.isfinite(retry_after) and retry_after > 0 else None

    @property
    def no_money(self) -> bool:
        return self.kind in ("quota", "spend_limit")

    @property
    def retryable(self) -> bool:
        """Only what can be different the next time: no 4xx, but for the rate limit (D77)."""
        if self.no_money:
            return False
        return self.status_code is None or self.status_code == 429 or 500 <= self.status_code <= 599


class LLMSetupError(Exception):
    """The base of the errors of the scripts and the recordings."""


class ScriptExhausted(LLMSetupError):
    """One call more than the script has."""


class NotRecorded(LLMSetupError):
    """The request is not in the recording. It never goes to the network instead."""


class RecordingRefused(LLMSetupError):
    """R4 found a secret in what was going to be recorded."""
