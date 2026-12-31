"""The settings of the LLM (``config/llm.yaml``, D68). They say where the key is, never the key.

A file that contradicts itself is refused when it is loaded (``llm/settings.py``), not in the middle of a turn.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.schemas.llm import ReasoningEffort
from kube_assistant.strict_model import StrictModel

Provider = Literal["fake", "openai"]        # each one has its transport in llm/; `fake`: a test gives it


class Prices(StrictModel):
    """USD per million tokens. An input token has one of the first three, and never two."""

    checked_on: date                        # when somebody read them in the page of the provider
    input: float = Field(ge=0, allow_inf_nan=False)
    cached_input: float = Field(ge=0, allow_inf_nan=False)
    cache_write: float = Field(ge=0, allow_inf_nan=False)
    output: float = Field(ge=0, allow_inf_nan=False)                        # the reasoning too


class LLMSettings(StrictModel):
    version: Literal[1]
    provider: Provider
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")
    reasoning_effort: ReasoningEffort
    max_output_tokens: int = Field(ge=1, le=100_000)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)               # of one call
    total_budget_seconds: float = Field(gt=0, allow_inf_nan=False)          # of a turn's call with its retries (§3.7)
    retries: int = Field(ge=0, le=5)
    backoff_base_seconds: float = Field(ge=0, allow_inf_nan=False)
    api_key_env: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")             # the NAME of the variable
    prices: Prices
    run_budget_usd: float = Field(gt=0, allow_inf_nan=False)                # of one evaluation run (D79)
    spend_limit_usd: float = Field(gt=0, allow_inf_nan=False)               # of the project, over all its runs (D93)

    @model_validator(mode="after")
    def _fits_in_the_budget(self) -> LLMSettings:
        if self.worst_case_seconds > self.total_budget_seconds:
            raise ValueError(
                f"timeout_seconds x (retries + 1) and the backoff are {self.worst_case_seconds:g} s, "
                f"more than total_budget_seconds, {self.total_budget_seconds:g} s"
            )
        return self

    @model_validator(mode="after")
    def _a_paid_call_has_its_price(self) -> LLMSettings:
        if self.provider != "fake" and not all((self.prices.input, self.prices.cache_write, self.prices.output)):
            raise ValueError("a real provider needs its prices: with a price of 0, no limit stops anything")
        return self

    @property
    def worst_case_seconds(self) -> float:
        """Every call times out. The wait before each retry is twice the one before."""
        return self.timeout_seconds * (self.retries + 1) + self.backoff_base_seconds * (2 ** self.retries - 1)
