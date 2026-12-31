"""Shared by the tests of the calls to a model."""

from datetime import date

from kube_assistant.schemas.llm_settings import Prices


def prices(input: float, output: float) -> Prices:
    """With no discount for the cache, and no surcharge."""
    return Prices(checked_on=date(2026, 1, 1), input=input, cached_input=input, cache_write=input, output=output)
