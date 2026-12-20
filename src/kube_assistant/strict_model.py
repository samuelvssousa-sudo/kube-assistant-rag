"""Base for the configuration models and the data types that modules exchange."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Unknown keys are errors (a typo must not silently disable a setting), and loaded values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)
