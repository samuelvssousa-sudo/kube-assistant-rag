"""The summary of the turns that left the window (docs/02-architecture.md §4, D61, D62). Pure, but for the
function it is given, which calls the LLM.

The summary is text of the LLM that goes back into the context, so it is cleaned before it is stored: the
redaction of R4 again, no mark of a block's delimiter, and a length. It is never shown to the user, and never
a source of the profile or of an incident.

It is not critical (§3.7): when it can't be made, the turn keeps the old one, and the next turn summarizes
what is missing, because the summary says which turn it goes up to.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from kube_assistant.memory.settings import SessionSettings
from kube_assistant.rules import SecretPatterns, redact
from kube_assistant.schemas.context import NEUTRAL_MARKS
from kube_assistant.schemas.memory import Summary, Turn
from kube_assistant.schemas.memory_trace import SummaryTrace
from kube_assistant.strict_model import StrictModel

__all__ = ["Summarize", "SummaryUpdate", "summary_update"]

Summarize = Callable[[Summary | None, Sequence[Turn]], str]


class SummaryUpdate(StrictModel):
    summary: Summary | None                 # for ``TurnWrite``. None: the stored one stays
    trace: SummaryTrace


def summary_update(
    previous: Summary | None, falling_out: Sequence[Turn], summarize: Summarize, settings: SessionSettings,
    patterns: SecretPatterns,
) -> SummaryUpdate:
    """Step 9 of a normal turn. ``previous`` and ``falling_out``: as ``load_turn`` gave them."""
    through = 0 if previous is None else previous.through_turn
    turns = tuple(falling_out[:settings.summary_turns])
    if [turn.number for turn in turns] != list(range(through + 1, through + 1 + len(turns))):
        raise ValueError(f"the turns to summarize must follow turn {through}, the last one covered, with no gap")
    if not turns:
        return SummaryUpdate(summary=None, trace=SummaryTrace(status="current", through_turn=through))
    try:
        # Also inside: an empty text and one that can't be cleaned. A summary that is not sound covers nothing.
        text = _clean(summarize(previous, turns), settings.summary_length, patterns)
        summary = Summary(text=text, through_turn=turns[-1].number)
    except Exception as error:              # whatever the provider raises, the answer is worth more
        failed = SummaryTrace(status="stale", through_turn=through, error=type(error).__name__)
        return SummaryUpdate(summary=None, trace=failed)
    return SummaryUpdate(summary=summary, trace=SummaryTrace(status="updated", through_turn=summary.through_turn))


def _clean(text: str, length: int, patterns: SecretPatterns) -> str:
    """The cut is last: a secret cut in half would no longer be recognized."""
    text = redact(text, patterns).text.translate(NEUTRAL_MARKS).strip()
    if len(text) <= length:
        return text
    head = text[:length]
    if not text[length].isspace() and not head[-1].isspace():       # in the middle of a word, which goes too
        whole = head.rsplit(None, 1)
        head = whole[0] if len(whole) == 2 else head
    return head.rstrip()
