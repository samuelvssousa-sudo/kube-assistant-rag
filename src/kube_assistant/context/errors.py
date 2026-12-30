"""The turn that doesn't fit, and what the user reads then (D82)."""

from __future__ import annotations

# The whole answer of a turn that ``ContextTooLarge`` stopped. Only the message can be this long (``config/context.yaml``).
TOO_LARGE_REPLY = (
    "Your message is too long for me to read all of it, and leaving a part out could change what it says. "
    "Please send it again with only what matters, such as the lines with the error and a few around them."
)


class ContextTooLarge(Exception):
    """Not even the least that a turn needs fits. It has no text of the turn."""

    def __init__(self, estimated_tokens: int, budget_tokens: int) -> None:
        super().__init__(f"the turn needs about {estimated_tokens} tokens of input, and its budget is {budget_tokens}")
        self.estimated_tokens, self.budget_tokens = estimated_tokens, budget_tokens
