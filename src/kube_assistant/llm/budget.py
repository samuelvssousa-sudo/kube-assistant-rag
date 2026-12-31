"""The money of an evaluation run (D79). A conversation has no budget: it has no ``RunBudget``."""

from __future__ import annotations

import json
import math

from kube_assistant.schemas.llm import LLMRequest, Usage
from kube_assistant.schemas.llm_settings import Prices

BYTES_PER_TOKEN = 3                         # English has about 4: fewer means more tokens, and a higher estimate


class RunBudget:
    """One object per run, given to every client of it. For one thread: two calls at once could both fit."""

    def __init__(self, limit_usd: float) -> None:
        self.limit_usd = limit_usd
        self.spent_usd = 0.0

    def allows(self, cost_usd: float) -> bool:
        return self.spent_usd + cost_usd <= self.limit_usd

    def charge(self, cost_usd: float) -> None:
        self.spent_usd += cost_usd


def cost_usd(usage: Usage, prices: Prices) -> float:
    plain = usage.input_tokens - usage.cached_tokens - usage.cache_write_tokens
    return (plain * prices.input + usage.cached_tokens * prices.cached_input + usage.cache_write_tokens * prices.cache_write
            + usage.output_tokens * prices.output) / 1e6


def highest_cost_usd(request: LLMRequest, prices: Prices) -> float:
    """Before the call, so it is an estimate (K36). Bytes, and not characters: outside ASCII, one is often a token or
    more. The schema counts: it is sent too. Each token of the input has the highest price that one can have."""
    sent = [*(message.content for message in request.messages), json.dumps(request.json_schema)]
    tokens = math.ceil(sum(len(text.encode("utf-8")) for text in sent) / BYTES_PER_TOKEN)
    return (tokens * max(prices.input, prices.cache_write) + request.max_output_tokens * prices.output) / 1e6
