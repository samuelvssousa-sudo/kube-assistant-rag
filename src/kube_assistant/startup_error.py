"""What a user reads when the assistant can't start (docs/02-architecture.md D84). It is here because ``llm/`` raises it for
the key, and ``orchestrator/`` for all the rest."""


class StartupError(Exception):
    """The assistant can't start. The message is one line: what is wrong, and how to repair it."""
