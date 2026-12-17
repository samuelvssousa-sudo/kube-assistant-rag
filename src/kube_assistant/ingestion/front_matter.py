"""YAML front matter of a Hugo Markdown file (the block between the first two `---` lines)."""

from __future__ import annotations

import yaml

from kube_assistant.ingestion.shortcodes import ParseError

_DELIMITER = "---"


class FrontMatterError(ParseError):
    """A front matter block that is unterminated or isn't a YAML mapping."""


def split_front_matter(text: str, *, as_text: bool = False) -> tuple[dict, str]:
    """Return (front matter, body). A file without front matter gives ({}, text).

    ``as_text=True`` keeps every scalar as written: YAML would read the version `1.30` as the
    float 1.3, and `true` as a bool. Callers then convert the fields they need explicitly.
    """
    loader = yaml.BaseLoader if as_text else yaml.SafeLoader
    lines = text.splitlines(keepends=True)
    if not lines or lines[0].strip() != _DELIMITER:
        return {}, text
    for index in range(1, len(lines)):
        if lines[index].strip() == _DELIMITER:
            data = yaml.load("".join(lines[1:index]), Loader=loader) or {}  # noqa: S506 - Base/Safe only
            if not isinstance(data, dict):
                raise FrontMatterError("front matter is not a mapping")
            return data, "".join(lines[index + 1:])
    raise FrontMatterError("front matter is never closed")
