"""The blocks of the prompt, and what the trace says of them (docs/02-architecture.md §3.5, §4, D62, D81, D82).

``context/`` writes the delimiters, and whatever writes text that goes inside a block keeps their marks out of it. All
use these constants. A delimiter starts and ends with a mark that no text inside a block may have, so neutralizing the
marks is enough: no cut, redaction or other spelling can put a delimiter together again.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import Field, NonNegativeInt, PositiveInt

from kube_assistant.strict_model import StrictModel

BLOCK_MARKS = "⟦⟧"
# The code only writes and counts the two marks above, but who reads them is a model, and for it `〚/passage〛` may be a
# delimiter too. In pairs: the brackets of Unicode that are square, double or black. Escapes, as fonts mix them up.
LOOKALIKE_MARKS = (
    "\u2045\u2046" "\u27ec\u27ed" "\u2772\u2773"                                        # quill; tortoise shell
    "\u298b\u298c" "\u298d\u298e" "\u298f\u2990" "\u2997\u2998"                         # square, with bars and ticks
    "\u2e22\u2e23" "\u2e24\u2e25" "\u2e55\u2e56" "\u2e57\u2e58"                         # half brackets; with strokes
    "\u3010\u3011" "\u3014\u3015" "\u3016\u3017" "\u3018\u3019" "\u301a\u301b"          # of East Asian text
    "\ufe39\ufe3a" "\ufe3b\ufe3c" "\ufe47\ufe48" "\ufe5d\ufe5e" "\uff3b\uff3d"          # their other forms
)
ALL_MARKS = BLOCK_MARKS + LOOKALIKE_MARKS
NEUTRAL_MARKS = str.maketrans(ALL_MARKS, "[]" * (len(ALL_MARKS) // 2))      # for `str.translate`: no position moves


class BlockName(StrEnum):
    """Every name that a delimiter may have. The system prompt explains each one."""

    PROFILE = "profile"
    INCIDENTS = "incidents"
    INCIDENT = "incident"
    VERSION_FACTS = "version-facts"
    PASSAGES = "passages"
    PASSAGE = "passage"
    SUMMARY = "summary"
    CONVERSATION = "conversation"
    TURN = "turn"
    USER = "user"
    ASSISTANT = "assistant"
    MESSAGE = "message"
    PASTED = "pasted"


class BlockSize(StrictModel):
    name: BlockName
    tokens: PositiveInt                     # estimated


class ContextTrace(StrictModel):
    """What step 6 put together. No text of the user, of a passage or of the prompt: names, IDs, hashes and numbers."""

    prompt: str                             # its name
    prompt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    messages_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    estimated_tokens: PositiveInt           # of all the input: the prompt, the blocks and the schema of the output
    budget_tokens: PositiveInt
    blocks: tuple[BlockSize, ...]           # in their order in the message, each with what is inside it
    dropped_turns: NonNegativeInt
    dropped_chunk_ids: tuple[str, ...]      # in the order of their rank
