"""What a user message does to the pending action (docs/02-architecture.md §3.3).

One type per outcome. ``slot`` is always the session's slot after the message: the orchestrator
stores it only if the turn ends (an aborted turn takes no turn, D20). No outcome has the user's
message, which is not redacted yet at this point. The trace gets ``outcome`` and ``action_id``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import Field, model_validator

from kube_assistant.schemas.guard import Pending, PendingType
from kube_assistant.strict_model import StrictModel


class ExpiredBy(StrEnum):
    TURNS = "turns"                         # this message took the last turn
    TIME = "time"                           # it was already too old, or the clock went back


class Released(StrictModel):
    """`confirm TOKEN`: code renders the commands, or saves the incident, and the turn skips to step 10."""

    outcome: Literal["released"] = "released"
    action: Pending
    slot: None = None

    @property
    def action_id(self) -> str:
        return self.action.action_id


class Cancelled(StrictModel):
    outcome: Literal["cancelled"] = "cancelled"
    action_id: str
    action_type: PendingType                # what was discarded: the reply names it
    slot: None = None


class NothingToConfirm(StrictModel):
    """`confirm …` or `cancel` with no valid action. A fixed reply, never the LLM."""

    outcome: Literal["nothing_to_confirm"] = "nothing_to_confirm"
    action_id: str | None = None            # the action that this message found too old
    expired_by: Literal[ExpiredBy.TIME] | None = None
    slot: None = None

    @model_validator(mode="after")
    def _consistent(self) -> NothingToConfirm:
        if (self.action_id is None) != (self.expired_by is None):
            raise ValueError("an action is named exactly when it expired")
        return self


class _TookATurn(StrictModel):
    """The message left the action waiting, with a turn less, or ended it."""

    action_id: str | None = None            # of the action before the message; None: there was none
    expired_by: ExpiredBy | None = None
    slot: Pending | None = None

    @model_validator(mode="after")
    def _consistent(self) -> _TookATurn:
        if self.slot is not None and (self.expired_by or self.slot.action_id != self.action_id):
            raise ValueError("the slot holds the same action, not expired")
        if (self.action_id is None) != (self.slot is None and self.expired_by is None):
            raise ValueError("an action is either waiting or expired")
        return self


class WrongToken(_TookATurn):
    """The form of a confirmation, but not the exact one (D34, D35). A fixed reply, never the LLM."""

    outcome: Literal["wrong_token"] = "wrong_token"
    action_id: str
    action_type: PendingType                # the reply names it, also when the slot is now empty
    expired_by: Literal[ExpiredBy.TURNS] | None = None


class Proceed(_TookATurn):
    """Any other message: a normal turn, the only outcome that reaches the LLM."""

    outcome: Literal["proceed"] = "proceed"


MessageOutcome = Annotated[
    Released | Cancelled | WrongToken | NothingToConfirm | Proceed, Field(discriminator="outcome")
]
