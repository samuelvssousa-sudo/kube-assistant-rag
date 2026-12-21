"""A part of the user's message that was pasted, not typed (rules/pasted.py; architecture §3, step 1c).

``context/`` delimits these blocks as untrusted data, and ``memory/`` asks them for more than a typed
text before it believes a version (§4). Both read the same answer to "typed or pasted?".
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.strict_model import StrictModel

PastedKind = Literal["code_block", "yaml", "kubectl_output", "log", "json"]


class PastedBlock(StrictModel):
    """Whole lines of the redacted text. ``end`` is before the last line's break."""

    kind: PastedKind
    start: int = Field(ge=0)
    end: int

    @model_validator(mode="after")
    def _not_empty(self) -> PastedBlock:
        if self.end <= self.start:
            raise ValueError(f"a block spans at least one character, not {self.start}..{self.end}")
        return self


def check_blocks(blocks: Sequence[PastedBlock], text: str) -> None:
    """Ordered, without overlap, and inside the text."""
    limits = [0, *(limit for block in blocks for limit in (block.start, block.end)), len(text)]
    if limits != sorted(limits):
        raise ValueError("pasted blocks must be ordered, without overlap, inside the text")
