"""How a block is written (D81). ``render`` is the only function that writes a delimiter, and all the text that isn't one
goes through it, so no caller has to remember to neutralize the marks."""

from __future__ import annotations

from dataclasses import dataclass

from kube_assistant.schemas.context import BLOCK_MARKS, NEUTRAL_MARKS, BlockName

_OPEN, _CLOSE = BLOCK_MARKS


@dataclass(frozen=True)
class Block:
    name: BlockName
    body: tuple[str | Block, ...]                   # a text here is data: it can't write a delimiter
    attributes: tuple[tuple[str, str], ...] = ()    # the names are of the code, the values are data
    separator: str = "\n"


def render(block: Block) -> str:
    attributes = "".join(f' {name}="{_attribute(value)}"' for name, value in block.attributes)
    inside = block.separator.join(
        render(each) if isinstance(each, Block) else each.translate(NEUTRAL_MARKS) for each in block.body)
    return f"{_OPEN}{block.name}{attributes}{_CLOSE}\n{inside}\n{_OPEN}/{block.name}{_CLOSE}"


def _attribute(value: str) -> str:
    """On one line, and with nothing that ends it."""
    line = " ".join(value.translate(NEUTRAL_MARKS).split())
    return line.replace("\\", "\\\\").replace('"', '\\"')
