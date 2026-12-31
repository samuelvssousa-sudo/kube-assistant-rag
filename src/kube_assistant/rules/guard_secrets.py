"""No secret in what the model wrote (docs/02-architecture.md D94): R4, with the patterns of the input, on every text that
the user may read or the memory may keep. It comes before the other checks, so none of them, no event and no notice ever
has the value."""

from __future__ import annotations

from typing import Any

from kube_assistant.rules.secrets import SecretPatterns, redact
from kube_assistant.schemas.guard import GuardAction, GuardEvent, GuardReason
from kube_assistant.schemas.llm_output import LLMOutput
from kube_assistant.schemas.secret import redaction_mark

__all__ = ["without_secrets"]


def without_secrets(output: LLMOutput, patterns: SecretPatterns) -> tuple[LLMOutput, tuple[GuardEvent, ...]]:
    """The same output with the marks of R4, and one event for each. The event has the mark, and not what was there."""
    events: list[GuardEvent] = []

    def clean(value: Any, where: str) -> Any:
        if isinstance(value, str):
            found = redact(value, patterns)
            events.extend(GuardEvent(where=where, action=GuardAction.REDACTED, reason=GuardReason.SECRET,
                                     detail=redaction_mark(each.kind)) for each in found.findings)
            return found.text
        if isinstance(value, dict):             # of a command: what it is for is another text, with its own events
            return {name: clean(each, "purpose" if name == "purpose" else where) for name, each in value.items()}
        return [clean(each, where) for each in value] if isinstance(value, list | tuple) else value

    fields = output.model_dump()
    return LLMOutput.model_validate({name: clean(value, name) for name, value in fields.items()}), tuple(events)
