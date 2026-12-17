"""Base for the configuration models of the rules layer."""

from pydantic import BaseModel, ConfigDict


class StrictModel(BaseModel):
    """Unknown keys are errors (a typo must not disable a rule), and loaded values are immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)
