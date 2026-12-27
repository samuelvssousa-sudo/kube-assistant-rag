"""Which parts of a message were pasted (architecture §3, step 1c; D38).

``find_pasted(text)`` is pure and the only answer to "typed or pasted?": ``context/`` delimits the
blocks as untrusted data, and ``memory/`` asks them for more than typed text (§4).

A closed list of signals, read line by line outside the Markdown fences (``answer_text`` finds those,
as for the guard). A signal opens a block; what comes after it, up to a blank line, belongs to it, so an
instruction injected in a log stays inside. It errs towards detecting: a typed line taken for data
only loses the force of an instruction, and no guarantee depends on this step (D38).

Linear in the length of the text: each line is matched once per signal, and brackets are paired in
one pass.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise

from kube_assistant.rules.answer_text import read_answer
from kube_assistant.schemas.pasted import PastedBlock, PastedKind

__all__ = ["find_pasted"]

# --- the signals ---------------------------------------------------------------------------------

_LOG = re.compile(
    r"""[ \t]*(?:
      \[?\d{4}[-/]\d{2}[-/]\d{2}[T ]\d{2}:\d{2}                          # ISO; nginx and Go use slashes
    | [IWEF]\d{4}[ ]\d{2}:\d{2}:\d{2}                                    # klog
    | [A-Z][a-z]{2}[ ]{1,2}\d{1,2}[ ]\d{2}:\d{2}:\d{2}                   # syslog
    | \[?\d{2}:\d{2}:\d{2}\b
    | \S+[ ]\S+[ ]\S+[ ]\[\d{2}/[A-Z][a-z]{2}/\d{4}:                     # HTTP access logs
    | (?:time|ts|timestamp|level|severity|lvl)=
    | \{"(?:time|ts|timestamp|level|severity|lvl)":
    | \[?(?:TRACE|DEBUG|INFO|NOTICE|WARN|WARNING|ERROR|FATAL|CRITICAL)(?:\]|:|[ ]{2}|\t)
    | Traceback[ ]\(most[ ]recent | Exception[ ]in[ ]thread[ ] | Caused[ ]by:[ ] | panic:[ ] | goroutine[ ]\d+[ ]\[
    | [A-Za-z_][\w.$]*(?:Error|Exception):[ ]
    )""",
    re.VERBOSE,
)
_STACK_FRAME = re.compile(r"[ \t]+at[ ]\S.*\)")                         # names the line above it too

_TABLE_STARTS = frozenset({"NAME", "NAMESPACE", "LAST", "REVISION", "CURRENT", "POD"})
_COLUMN = re.compile(r"[A-Z][A-Z-]*(?:%|\(\w+\))?")
_DESCRIBE = re.compile(
    r"[ \t]*(?:(?:Events|Conditions|Containers|Init Containers|State|Last State):(?:[ \t]{2}|[ \t]*$)"
    r"|(?:Client|Server) Version: (?:v?\d|version\.Info\{)"               # `kubectl version`, new and old
    r"|(?:Normal|Warning)[ \t]{2,}[A-Z]\w+[ \t]{2}"                       # a row of Events
    r"|Type[ \t]+Reason[ \t]+Age[ \t]+From[ \t]+Message)"
)
_FIELD = re.compile(r"[A-Z][\w /()-]*:(?:([ \t]{2,}\S)|[ \t]*$)")        # `Name:   web-7d4`: a line of `describe`
_MIN_FIELDS = 3                             # with their values in a column: `describe` without sections

_KEY = re.compile(r"[ \t]*(?:- +)*(?:[\w./-]+|\"[^\"]*\"|'[^']*'):(?=[ \t]|$)")
_NEXT_YAML = re.compile(r"---|#|[a-z][\w.-]*:(?:[ \t]|$)")               # what goes on after a blank line
_OBJECT = re.compile(r"[ \t]*(apiVersion|kind):[ \t]+\S")
_MIN_KEYS = 3

# A whole string (or up to the end of its line), a bracket, or a line break.
_JSON_TOKEN = re.compile(r'"(?:[^"\\\n]|\\.)*"?|[{}\[\]]')
_CLOSES = {"}": "{", "]": "["}


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    end: int                                # without its line break
    text: str

    @property
    def blank(self) -> bool:
        return not self.text or self.text.isspace()

    @property
    def indent(self) -> int:
        return len(self.text) - len(self.text.lstrip(" \t"))


@dataclass(frozen=True, slots=True)
class _Opener:
    """A line where a block starts. ``strong``: also when it is stuck to the end of another block."""

    kind: PastedKind
    strong: bool = False
    last: int | None = None                 # a JSON value ends at this line


def find_pasted(text: str) -> tuple[PastedBlock, ...]:
    """The pasted blocks, in order and without overlap."""
    blocks, position = [], 0
    for fence in read_answer(text).blocks:
        blocks += _unfenced(text, position, fence.start)
        end = fence.start + len(text[fence.start:fence.end].rstrip())    # an open fence: not the final blanks
        blocks.append(PastedBlock(kind="code_block", start=fence.start, end=end))
        position = fence.end
    return tuple([*blocks, *_unfenced(text, position, len(text))])


def _unfenced(text: str, start: int, end: int) -> Iterator[PastedBlock]:
    lines = _lines(text, start, end)
    openers = _openers(text, lines)
    kind: PastedKind | None = None                      # of the open block, from line `first` to `last`
    first = last = index = 0
    after_blank = False
    while index < len(lines):
        line, opener = lines[index], openers.get(index)
        if line.blank:
            after_blank = True
            index += 1
            continue
        if kind and _ends(kind, line, opener, after_blank):
            yield PastedBlock(kind=kind, start=lines[first].start, end=lines[last].end)
            kind = None
        if kind is None and opener:
            kind, first = opener.kind, index
            if opener.last is not None:
                yield PastedBlock(kind=kind, start=line.start, end=lines[opener.last].end)
                kind, index = None, opener.last
        last = index
        after_blank = False
        index += 1
    if kind:
        yield PastedBlock(kind=kind, start=lines[first].start, end=lines[last].end)


def _ends(kind: PastedKind, line: _Line, opener: _Opener | None, after_blank: bool) -> bool:
    """Is this line, which isn't blank, outside the open block?"""
    if opener and opener.kind != kind:
        return after_blank or (opener.strong and not line.indent)
    if not after_blank or opener or line.indent:
        return False
    return kind != "yaml" or not _NEXT_YAML.match(line.text)


def _lines(text: str, start: int, end: int) -> list[_Line]:
    lines = []
    while start < end:
        stop = text.find("\n", start, end)
        stop = end if stop < 0 else stop
        shown = stop - (text[start:stop].endswith("\r"))
        lines.append(_Line(start, shown, text[start:shown]))
        start = stop + 1
    return lines


def _openers(text: str, lines: list[_Line]) -> dict[int, _Opener]:
    """Where a block can start. A table header and a log line are signals on their own; YAML and
    `describe` are read on the lines between those, up to a blank one."""
    openers: dict[int, _Opener] = {}
    for index, line in enumerate(lines):
        if _is_table_header(line.text):
            openers[index] = _Opener("kubectl_output", strong=True)
        elif _LOG.match(line.text):
            openers[index] = _Opener("log", strong=True)
        elif _STACK_FRAME.match(line.text) and index and not lines[index - 1].blank:
            openers.setdefault(index - 1, _Opener("log", strong=True))
    first = 0
    for index in range(len(lines) + 1):
        if index == len(lines) or lines[index].blank or (index in openers and not lines[index].indent):
            describe, yaml = _describe_start(lines, first, index), _yaml_start(lines, first, index)
            if found := yaml if yaml and yaml[1].strong else describe or yaml:
                openers.setdefault(*found)
            first = index + 1
    return openers | {first: _Opener("json", strong=True, last=last) for first, last in _json_values(text, lines)}


def _holds_nothing(lines: list[_Line], index: int, following: int | None) -> bool:
    """`Manifest:` with nothing nested under it: a typed introduction, not a key. ``following``: the
    next line that looks like a part of the paste, so an injected sentence between them changes nothing."""
    line = lines[index]
    if not line.text.rstrip().endswith(":"):
        return False
    if following is None:
        return True
    after = lines[following]
    return after.indent < line.indent or (after.indent == line.indent and not after.text.lstrip().startswith("- "))


def _without_introduction(lines: list[_Line], parts: list[int]) -> list[int]:
    for position, index in enumerate(parts):
        if not _holds_nothing(lines, index, parts[position + 1] if position + 1 < len(parts) else None):
            return parts[position:]
    return []


# --- kubectl -------------------------------------------------------------------------------------

def _is_table_header(line: str) -> bool:
    if not line.lstrip().startswith(tuple(_TABLE_STARTS)):
        return False
    words = line.split()
    return words[0] in _TABLE_STARTS and len(words) > 1 and all(map(_COLUMN.fullmatch, words))


def _describe_start(lines: list[_Line], first: int, end: int) -> tuple[int, _Opener] | None:
    """The first line of `describe` or `version` output: the fields above a signal belong to it."""
    parts, signal, aligned = [], False, 0
    for index in range(first, end):
        line = lines[index]
        section, field = _DESCRIBE.match(line.text), _FIELD.match(line.text)
        if section or field or line.indent:
            parts.append(index)
        signal = signal or (section is not None and not line.text.rstrip().endswith(":"))
        aligned += field is not None and field[1] is not None
    bare = (
        _DESCRIBE.match(lines[index].text) and lines[following].indent > lines[index].indent
        for index, following in pairwise(parts)
    )
    if signal or aligned >= _MIN_FIELDS or any(bare):
        parts = _without_introduction(lines, parts)
        return (parts[0], _Opener("kubectl_output")) if parts else None
    return None


# --- YAML ----------------------------------------------------------------------------------------

def _yaml_start(lines: list[_Line], first: int, end: int) -> tuple[int, _Opener] | None:
    """The first key of an object (`apiVersion` and `kind`), or of keys with some nesting."""
    keys = _without_introduction(lines, [index for index in range(first, end) if _KEY.match(lines[index].text)])
    if {match[1] for index in keys if (match := _OBJECT.match(lines[index].text))} == {"apiVersion", "kind"}:
        return keys[0], _Opener("yaml", strong=True)
    indents = {lines[index].indent for index in keys}
    return (keys[0], _Opener("yaml")) if len(keys) >= _MIN_KEYS and len(indents) > 1 else None


# --- JSON ----------------------------------------------------------------------------------------

def _json_values(text: str, lines: list[_Line]) -> Iterator[tuple[int, int]]:
    """The outermost objects and lists that start a line and end on another: (first line, last line)."""
    found: list[tuple[int, int]] = []
    open_brackets: list[tuple[str, int, bool, int]] = []        # bracket, line, starts it, strings before
    strings = 0
    for index, line in enumerate(lines):
        for token in _JSON_TOKEN.finditer(line.text):
            bracket = token[0]
            if bracket in ("{", "["):
                open_brackets.append((bracket, index, token.start() == line.indent, strings))
            elif bracket not in _CLOSES:
                strings += 1
            elif open_brackets and open_brackets[-1][0] == _CLOSES[bracket]:
                _, first, starts_line, before = open_brackets.pop()
                if starts_line and first < index and strings > before:
                    while found and found[-1][0] >= first:
                        found.pop()                             # inside this one
                    found.append((first, index))
            else:
                open_brackets.clear()                           # not JSON: start again
    yield from found
