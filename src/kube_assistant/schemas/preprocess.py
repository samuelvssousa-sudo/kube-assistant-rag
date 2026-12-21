"""What step 1 returns (rules/preprocess.py; docs/02-architecture.md §3), and its part of the trace."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from kube_assistant.schemas.confirmation import MessageOutcome
from kube_assistant.schemas.pasted import PastedBlock, check_blocks
from kube_assistant.schemas.secret import SecretKind
from kube_assistant.strict_model import StrictModel


class ConfirmationTrace(StrictModel):
    outcome: Literal["released", "cancelled", "wrong_token", "nothing_to_confirm", "proceed"]
    action_id: str | None                   # of the action the message met; None: there was none


class PreprocessTrace(StrictModel):
    """The ``preprocess`` field of the trace (§3.5). No text of the user."""

    secrets_redacted: dict[SecretKind, PositiveInt]
    pasted_blocks: NonNegativeInt
    confirmation: ConfirmationTrace


class Preprocessed(StrictModel):
    """No field has the message as the user sent it: ``text`` is the only form that leaves step 1."""

    confirmation: MessageOutcome
    reply: str | None = Field(min_length=1)             # the whole answer: the turn skips to step 10
    text: str                                           # redacted (R4)
    secrets: dict[SecretKind, PositiveInt]              # how many of each kind (D27)
    pasted: tuple[PastedBlock, ...]                     # positions in `text`

    @model_validator(mode="after")
    def _consistent(self) -> Preprocessed:
        if (self.reply is None) != (self.confirmation.outcome == "proceed"):
            raise ValueError("every outcome has a fixed reply, except `proceed`")
        check_blocks(self.pasted, self.text)
        return self

    @property
    def trace(self) -> PreprocessTrace:
        confirmation = ConfirmationTrace(outcome=self.confirmation.outcome, action_id=self.confirmation.action_id)
        return PreprocessTrace(secrets_redacted=self.secrets, pasted_blocks=len(self.pasted), confirmation=confirmation)
