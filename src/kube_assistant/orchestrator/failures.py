"""What the user reads when something failed (docs/02-architecture.md §3.7, D86). All the texts are here, or are the ones
that the module that failed has for it. None has a word of the exception."""

from __future__ import annotations

from kube_assistant.context import TOO_LARGE_REPLY, ContextTooLarge
from kube_assistant.llm import LLMError, LLMInvalidOutput
from kube_assistant.retrieval import ModelUnavailableError, UnusableIndexError
from kube_assistant.schemas.reply import DegradedKind, ReplyNotice

# --- the turn is aborted: the whole reply ------------------------------------------------------------

WITHHELD_REPLY = "Something went wrong while checking this answer, so it was withheld. Please ask again."
UNAVAILABLE_REPLY = (
    "The assistant is unavailable right now. Your message was not processed, and nothing was saved. Please try again in a "
    "moment."
)
INVALID_REPLY = "I couldn't produce a valid answer, and nothing was saved. Please ask again or rephrase."
SEARCH_DOWN_REPLY = "Documentation search is unavailable, so I can't answer technical questions right now."

# --- the memory failed: a command or a confirmation can't be done without it -----------------------------

NOT_DONE_REPLY = (
    "Memory is unavailable right now, so commands and confirmations don't work, and this one was not carried out. Please "
    "send it again in a moment."
)

# --- the memory failed: the answer goes on, and says what it lacks ----------------------------------------

MEMORY_NOT_USED = ReplyNotice(kind=DegradedKind.MEMORY_NOT_USED, text=(
    "Memory is unavailable for this answer: your profile, your past incidents and this conversation were not used, and "
    "nothing of this answer was saved."))
NOT_SAVED = ReplyNotice(kind=DegradedKind.NOT_SAVED, text=(
    "Memory is unavailable, so this wasn't saved: neither your message, nor this answer, nor anything to remember."))
CONFIRMATION_NOT_STORED = ReplyNotice(kind=DegradedKind.CONFIRMATION_NOT_STORED, text=(
    "I couldn't store the confirmation for the held commands, so they can't be confirmed. Please ask again."))


def aborted_text(error: Exception) -> str:
    """The row of the table, by the type of the error and never by the step: a bug can be in any step. What is in no row is
    one, and gets the first: withheld."""
    match error:
        case ContextTooLarge():
            return TOO_LARGE_REPLY
        case LLMInvalidOutput():
            return INVALID_REPLY
        case LLMError():
            return UNAVAILABLE_REPLY
        case UnusableIndexError() | ModelUnavailableError():
            return SEARCH_DOWN_REPLY
    return WITHHELD_REPLY
