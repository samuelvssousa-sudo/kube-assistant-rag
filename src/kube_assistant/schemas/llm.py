"""What goes to a model and what comes back (docs/02-architecture.md §3.5, D76): the types of ``llm/``.

``LLMRequest`` and ``RawResponse`` are what a transport sees. ``Completion`` and ``LLMTrace`` are what the rest of the
system sees: an output that was validated, and the account of the call, with no message and no key in it.
"""

from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

from pydantic import BaseModel, Field, NonNegativeInt, model_validator

from kube_assistant.strict_model import StrictModel

Purpose = Literal["answer", "summary", "judge"]
# Why the model stopped. Only `stop` is a whole answer.
Finish = Literal["stop", "length", "refusal", "other"]
FailureKind = Literal["timeout", "connection", "status", "unexpected"]
Outcome = Literal["ok", "invalid_output", "unavailable", "rejected", "budget"]

T = TypeVar("T", bound=BaseModel)


class Message(StrictModel):
    role: Literal["system", "user", "assistant"]
    content: str


class LLMRequest(StrictModel):
    """All that decides the answer, and nothing else: no key, no timeout. A recording is found by it (D78)."""

    provider: str
    model: str
    temperature: float
    max_output_tokens: int
    schema_name: str                        # `schema` is a method of pydantic's models
    json_schema: dict[str, Any]
    messages: tuple[Message, ...]


class RawResponse(StrictModel):
    """What a transport returns. Nobody outside ``llm/`` sees it."""

    text: str                               # the JSON that the model wrote, not validated
    finish: Finish
    input_tokens: NonNegativeInt
    output_tokens: NonNegativeInt


class Attempt(StrictModel):
    """One call to the transport."""

    waited_ms: NonNegativeInt               # before it
    duration_ms: NonNegativeInt
    error: FailureKind | None               # None: a response came
    status: int | None

    @model_validator(mode="after")
    def _consistent(self) -> Attempt:
        if (self.error == "status") != (self.status is not None):
            raise ValueError("an attempt has a status exactly when that is its error")
        return self


class LLMTrace(StrictModel):
    """One ``complete``, whatever its end. The messages are in other fields of the trace of the turn, and not here."""

    provider: str
    model: str
    purpose: Purpose
    schema_name: str
    outcome: Outcome
    attempts: tuple[Attempt, ...]           # none: the budget of the run stopped it before the first
    latency_ms: NonNegativeInt              # from beginning to end, with the waits
    input_tokens: NonNegativeInt | None     # None, like the next three: no response came
    output_tokens: NonNegativeInt | None
    cost_usd: float | None = Field(ge=0)
    finish: Finish | None
    raw_excerpt: str | None                 # only of an invalid output: redacted by R4, and then cut

    @model_validator(mode="after")
    def _consistent(self) -> LLMTrace:
        answered = self.outcome in ("ok", "invalid_output")
        if any((value is not None) != answered for value in (self.input_tokens, self.output_tokens, self.cost_usd, self.finish)):
            raise ValueError("the tokens, the cost and the finish are there exactly when a response came")
        if (self.raw_excerpt is not None) != (self.outcome == "invalid_output"):
            raise ValueError("only an invalid output has an excerpt")
        return self


class Completion(StrictModel, Generic[T]):
    output: T                               # validated against the schema that was asked for
    trace: LLMTrace
