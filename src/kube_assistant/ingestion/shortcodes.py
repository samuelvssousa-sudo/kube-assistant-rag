"""Find Hugo shortcodes in a Markdown file of kubernetes/website. No rendering happens here.

Both forms are found: ``{{< name args >}}`` (inner text passed as is) and ``{{% name args %}}``
(inner text rendered as Markdown), opening and closing (``{{< /note >}}``), on one line or
across lines. Hugo expands shortcodes everywhere, fenced code included, so this scanner doesn't
skip code blocks. The escaped form ``{{</* name */>}}`` is literal text and is skipped.

Anything malformed raises :class:`ShortcodeSyntaxError`: ingestion fails loudly rather than guess
(docs/05-ingestion-notes.md §1).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Opening delimiter → closing delimiter.
_CLOSERS = {"<": ">}}", "%": "%}}"}
_OPENING = re.compile(r"\{\{([<%])")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
_QUOTES = ('"', "`")


class ParseError(ValueError):
    """Ingestion can't read the source with confidence: it stops instead of guessing."""


class ShortcodeSyntaxError(ParseError):
    """A shortcode that can't be read with confidence."""


class UnknownShortcode(ParseError):
    """A shortcode with no known handling. It may carry content, so it is never skipped."""


@dataclass(frozen=True)
class Shortcode:
    """One shortcode tag as written in the source."""

    name: str
    delimiter: str                                   # "<" or "%"
    closing: bool                                    # `{{< /note >}}`
    positional: tuple[str, ...] = ()
    named: dict[str, str] = field(default_factory=dict)
    line: int = 1                                    # 1-based line of the opening `{{`
    start: int = 0                                   # offset of the opening `{{`
    end: int = 0                                     # offset just after the closing `}}`


def find_shortcodes(text: str) -> list[Shortcode]:
    """Every shortcode tag in ``text``, in order of appearance."""
    found: list[Shortcode] = []
    position = 0
    while (match := _OPENING.search(text, position)) is not None:
        start, delimiter = match.start(), match.group(1)
        closer = _CLOSERS[delimiter]
        line = text.count("\n", 0, start) + 1
        body_start = match.end()
        if text.startswith("/*", body_start):
            # Escaped: `{{</* note */>}}` shows a shortcode without running it.
            end = text.find(f"*/{closer}", body_start)
            if end == -1:
                raise ShortcodeSyntaxError(f"line {line}: escaped shortcode is never closed")
            position = end + len(closer) + 2
            continue
        body_end = _find_closer(text, body_start, delimiter, line)
        position = body_end + len(closer)
        found.append(_parse_body(text[body_start:body_end], delimiter, line, start, position))
    return found


def _find_closer(text: str, start: int, delimiter: str, line: int) -> int:
    """Index of the closing delimiter, skipping quoted values. Rejects the other delimiter."""
    closer = _CLOSERS[delimiter]
    other = _CLOSERS["%" if delimiter == "<" else "<"]
    quote: str | None = None
    index = start
    while index < len(text):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
        elif char in _QUOTES:
            quote = char
        elif text.startswith(closer, index):
            return index
        elif text.startswith(other, index):
            raise ShortcodeSyntaxError(f"line {line}: shortcode opened with {{{{{delimiter} closed with {other}")
        index += 1
    problem = "has an unclosed quote" if quote else "is never closed"
    raise ShortcodeSyntaxError(f"line {line}: shortcode {problem}")


def _parse_body(body: str, delimiter: str, line: int, start: int, end: int) -> Shortcode:
    """`/name key="v" "positional" bare` → a Shortcode."""
    rest = body.strip()
    closing = rest.startswith("/")
    if closing:
        rest = rest[1:].lstrip()
    name_match = _NAME.match(rest)
    if name_match is None:
        raise ShortcodeSyntaxError(f"line {line}: shortcode without a name: {{{{{delimiter}{body}")
    positional: list[str] = []
    named: dict[str, str] = {}
    for key, value in _arguments(rest[name_match.end():], line):
        if key is None:
            positional.append(value)
        else:
            named[key] = value
    return Shortcode(
        name=name_match.group(),
        delimiter=delimiter,
        closing=closing,
        positional=tuple(positional),
        named=named,
        line=line,
        start=start,
        end=end,
    )


_ARGUMENT = re.compile(
    r"""\s*(?:(?P<key>[A-Za-z_][A-Za-z0-9_-]*)=)?"""
    r"""(?:"(?P<double>[^"]*)"|`(?P<raw>[^`]*)`|(?P<bare>[^\s"`=]+))"""
)


def _arguments(text: str, line: int) -> list[tuple[str | None, str]]:
    """Split the arguments: `key="value"`, `key=`raw``, `"value"`, `` `raw` `` or a bare word."""
    arguments: list[tuple[str | None, str]] = []
    position = 0
    text = text.rstrip()
    while position < len(text):
        match = _ARGUMENT.match(text, position)
        if match is None or match.end() == position:
            raise ShortcodeSyntaxError(f"line {line}: can't read shortcode arguments {text[position:]!r}")
        value = next(v for v in (match.group("double"), match.group("raw"), match.group("bare")) if v is not None)
        arguments.append((match.group("key"), value))
        position = match.end()
    return arguments
