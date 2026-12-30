"""The settings of the LLM (``config/llm.yaml``, D68). They say where the key is, never the key.

A file that contradicts itself is refused when it is loaded (``llm/settings.py``), not in the middle of a turn.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.strict_model import StrictModel

Provider = Literal["fake"]                  # each one has its adapter in llm/


class Pricing(StrictModel):
    """USD per million tokens."""

    input_per_mtok: float = Field(ge=0, allow_inf_nan=False)
    output_per_mtok: float = Field(ge=0, allow_inf_nan=False)


class LLMSettings(StrictModel):
    version: Literal[1]
    provider: Provider
    model: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,79}$")
    temperature: float = Field(ge=0, le=2, allow_inf_nan=False)
    max_output_tokens: int = Field(ge=1, le=100_000)
    timeout_seconds: float = Field(gt=0, allow_inf_nan=False)               # of one call
    total_budget_seconds: float = Field(gt=0, allow_inf_nan=False)          # of a turn's call with its retries (§3.7)
    retries: int = Field(ge=0, le=5)
    backoff_base_seconds: float = Field(ge=0, allow_inf_nan=False)
    api_key_env: str = Field(pattern=r"^[A-Z][A-Z0-9_]{0,63}$")             # the NAME of the variable
    pricing: Pricing
    run_budget_usd: float = Field(gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def _fits_in_the_budget(self) -> LLMSettings:
        if self.worst_case_seconds > self.total_budget_seconds:
            raise ValueError(
                f"timeout_seconds x (retries + 1) and the backoff are {self.worst_case_seconds:g} s, "
                f"more than total_budget_seconds, {self.total_budget_seconds:g} s"
            )
        return self

    @property
    def worst_case_seconds(self) -> float:
        """Every call times out. The wait before each retry is twice the one before."""
        return self.timeout_seconds * (self.retries + 1) + self.backoff_base_seconds * (2 ** self.retries - 1)
