"""The delimiters of the blocks of the prompt (docs/02-architecture.md §4, D62).

``context/`` writes them, and whatever writes text that goes inside a block keeps them out of it. Both use
these constants. A delimiter starts and ends with a mark that no text inside a block may have, so
neutralizing the two marks is enough: no cut, redaction or other spelling can put a delimiter together again.
"""

from __future__ import annotations

BLOCK_MARKS = "⟦⟧"
NEUTRAL_MARKS = str.maketrans(BLOCK_MARKS, "[]")       # for `str.translate`

SUMMARY_START = "⟦summary⟧"
SUMMARY_END = "⟦/summary⟧"
