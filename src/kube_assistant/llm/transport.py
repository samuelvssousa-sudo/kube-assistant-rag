"""The part of each provider (D76): send a request, return what came. It decides nothing."""

from __future__ import annotations

from typing import Protocol

from kube_assistant.schemas.llm import LLMRequest, RawResponse


class Transport(Protocol):
    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        """One call, with no retry of its own (an SDK's retries must be turned off).

        ``timeout`` is of the whole call, in seconds, and not of each read: the client can't interrupt it (K37).
        It raises only ``TransportError``, outside the ``except`` that caught the SDK's exception, so that nothing
        holds it. The transport of a provider is the only code that reads the key, here, at each call."""
        ...
