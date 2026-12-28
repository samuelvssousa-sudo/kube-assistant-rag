"""What step 1 returns (rules/preprocess.py; docs/02-architecture.md §3), and its part of the trace."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, NonNegativeInt, PositiveInt, model_validator

from kube_assistant.schemas.confirmation import MessageOutcome
from kube_assistant.schemas.pasted import PastedBlock, check_blocks
from kube_assistant.schemas.secret import SecretKind
from kube_assistant.schemas.session_command import CommandKind, SessionCommand, UnknownCommand
from kube_assistant.strict_model import StrictModel


class ConfirmationTrace(StrictModel):
    outcome: Literal["released", "cancelled", "wrong_token", "nothing_to_confirm", "proceed"]
    action_id: str | None                   # of the action the message met; None: there was none


class PreprocessTrace(StrictModel):
    """The ``preprocess`` field of the trace (§3.5). No text of the user."""

    secrets_redacted: dict[SecretKind, PositiveInt]
    pasted_blocks: NonNegativeInt
    confirmation: ConfirmationTrace
    command: CommandKind | None             # of the session (D56)


class Preprocessed(StrictModel):
    """No field has the message as the user sent it: ``text`` is the only form that leaves step 1."""

    confirmation: MessageOutcome
    command: SessionCommand | None                      # None: the message is not one
    # The whole answer: the turn skips to step 10. None for a command to run, whose reply says what it found.
    reply: str | None = Field(min_length=1)
    text: str                                           # redacted (R4)
    secrets: dict[SecretKind, PositiveInt]              # how many of each kind (D27)
    pasted: tuple[PastedBlock, ...]                     # positions in `text`

    @model_validator(mode="after")
    def _consistent(self) -> Preprocessed:
        proceeds = self.confirmation.outcome == "proceed"
        if self.command is not None and not proceeds:
            raise ValueError("a message is a confirmation or a command, not both")
        if (self.reply is None) != (proceeds and not isinstance(self.command, UnknownCommand)):
            raise ValueError("every outcome has a fixed reply, except `proceed`; and so has an unknown command")
        check_blocks(self.pasted, self.text)
        return self

    @property
    def to_run(self) -> SessionCommand | None:
        """The command that `memory/` runs (D58). With no ``reply`` either, the message goes to the LLM."""
        return None if isinstance(self.command, UnknownCommand) else self.command

    @property
    def trace(self) -> PreprocessTrace:
        confirmation = ConfirmationTrace(outcome=self.confirmation.outcome, action_id=self.confirmation.action_id)
        return PreprocessTrace(secrets_redacted=self.secrets, pasted_blocks=len(self.pasted), confirmation=confirmation,
                               command=self.command.kind if self.command else None)
