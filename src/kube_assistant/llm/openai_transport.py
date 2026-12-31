"""OpenAI, through its Responses API (docs/02-architecture.md D90 to D93). The only module that imports its SDK.

It decides nothing about retries or about what is valid: that is of ``LLMClient``. It says what happened, in our types,
and with no text of the provider: an error's message can repeat a part of the request.
"""

from __future__ import annotations

from collections.abc import Callable
from queue import Empty, SimpleQueue
from threading import Thread
from typing import Any

import httpx2
import openai
from openai.types.responses import Response

from kube_assistant.llm.budget import cost_usd, highest_cost_usd
from kube_assistant.llm.errors import TransportError
from kube_assistant.llm.ledger import Ledger
from kube_assistant.llm.strict_schema import strict
from kube_assistant.schemas.llm import Finish, LLMRequest, RawResponse
from kube_assistant.schemas.llm_settings import LLMSettings
from kube_assistant.yaml_files import InvalidFileError

# Written here, so that no environment variable sends the key to another address.
BASE_URL = "https://api.openai.com/v1"
# Of a 429: the account, the project or the key has no money, and waiting doesn't bring it. Some come only in the type.
_NO_MONEY = frozenset({
    "insufficient_quota", "credit_balance_exhausted", "organization_spend_limit_exceeded", "project_spend_limit_exceeded",
    "api_key_spend_limit_exceeded", "organization_usage_limit_exceeded",
})


class OpenAITransport:
    def __init__(self, settings: LLMSettings, api_key: str, ledger: Ledger, *, http_client: httpx2.Client | None = None) -> None:
        """``http_client``: for the tests, which answer in the provider's place."""
        self._prices, self._ledger = settings.prices, ledger
        self._sdk = openai.OpenAI(api_key=api_key, base_url=BASE_URL, max_retries=0, http_client=http_client)

    def send(self, request: LLMRequest, timeout: float) -> RawResponse:
        highest = highest_cost_usd(request, self._prices)
        if not self._fits(highest):
            raise TransportError("spend_limit")
        try:
            response, error = _within(timeout, lambda: self._ask(request, timeout))
        except BaseException:                   # Ctrl+C: the call goes on without us, and may be billed
            self._ledger.record(request, highest, None, highest)
            raise
        if error is not None and error.status_code is not None:
            self._ledger.release(highest)
            raise error
        cost = highest if response is None else cost_usd(response, self._prices)
        self._ledger.record(request, highest, response, cost)
        if response is not None:
            return response
        if error is None:
            raise RuntimeError("the response can't be read")        # a bug, or a change of the API: another try is no help
        raise error

    def _fits(self, highest: float) -> bool:
        """A ledger that can't be read or written allows nothing."""
        try:
            return self._ledger.reserve(highest)
        except InvalidFileError:
            return False

    def _ask(self, request: LLMRequest, timeout: float) -> tuple[RawResponse | None, TransportError | None]:
        """Neither: something came, or happened, that isn't known. No exception of the SDK leaves this function."""
        try:
            return _read(self._sdk.responses.create(**body(request), timeout=timeout)), None
        except openai.APITimeoutError:
            return None, TransportError("timeout")
        except openai.APIConnectionError:
            return None, TransportError("connection")
        except openai.APIStatusError as error:
            return None, _status(error)
        except Exception:
            return None, None


def body(request: LLMRequest) -> dict[str, Any]:
    """What is sent. The system prompt is first and always the same, so the provider's cache can find it."""
    return {
        "model": request.model,
        "input": [{"role": each.role, "content": each.content} for each in request.messages],
        "text": {"format": {"type": "json_schema", "name": request.schema_name, "schema": strict(request.json_schema),
                            "strict": True}},
        "reasoning": {"effort": request.reasoning_effort},
        "max_output_tokens": request.max_output_tokens,
        "store": False,
    }


def _status(error: openai.APIStatusError) -> TransportError:
    if error.status_code == 429 and {error.code, error.type} & _NO_MONEY:
        return TransportError("quota", 429)
    try:
        wait = float(error.response.headers.get("retry-after", ""))
    except ValueError:                          # none, or a date: the client's own wait is enough
        wait = None
    return TransportError("status", error.status_code, wait)


def _read(response: Response) -> RawResponse:
    usage = response.usage
    return RawResponse(
        text=response.output_text, finish=_finish(response), input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        cached_tokens=usage.input_tokens_details.cached_tokens,
        cache_write_tokens=usage.input_tokens_details.cache_write_tokens or 0,
        reasoning_tokens=usage.output_tokens_details.reasoning_tokens,
    )


def _finish(response: Response) -> Finish:
    parts = [part for item in response.output if item.type == "message" for part in item.content]
    if any(part.type == "refusal" for part in parts):
        return "refusal"
    if response.status == "completed":
        return "stop"
    cut = response.status == "incomplete" and response.incomplete_details.reason == "max_output_tokens"
    return "length" if cut else "other"


Answer = tuple[RawResponse | None, TransportError | None]


def _within(seconds: float, ask: Callable[[], Answer]) -> Answer:
    """The timeout of the SDK is of each read, and this one is of all the call (K37). A call that is late is left alone: its
    thread ends when the SDK gives up, and nobody reads what it brings."""
    answers: SimpleQueue[Answer] = SimpleQueue()
    Thread(target=lambda: answers.put(ask()), daemon=True).start()
    try:
        return answers.get(timeout=seconds)
    except Empty:
        return None, TransportError("timeout")
