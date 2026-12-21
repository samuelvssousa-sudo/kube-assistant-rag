"""Secret redaction of step 1b: what of the user's text may leave step 1 (docs/04-rules-spec.md).

``redact(text, patterns)`` is pure and deterministic. Two kinds of detector find candidate spans:

* the one-line regexes of ``config/secrets.yaml`` (D25), loaded and checked by ``load_secret_patterns``;
* structural detectors, here, for what a line regex can't read: a PEM private-key block, the
  ``data``/``stringData`` of a ``kind: Secret`` (YAML by indentation, JSON by its objects), and the
  credentials under ``users:`` of a kubeconfig.

A candidate whose value is a placeholder (``<password>``, ``$TOKEN``, ``16 bytes``, a mark) is
dropped. Overlapping spans are joined, so no piece of either survives, and named by the first kind of
``SECRET_KINDS``. Each span becomes the fixed mark ``[REDACTED:<kind>]``. An error is never caught
here: the turn aborts (fail closed, architecture §3.7).
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, model_validator

from kube_assistant.schemas.secret import SECRET_KINDS, Redaction, SecretKind, redaction_mark
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model

__all__ = ["SecretPattern", "SecretPatterns", "load_secret_patterns", "redact"]

_FRAGMENT = re.compile(r"\{([a-z_]+)\}")


class SecretPattern(StrictModel):
    name: str = Field(pattern=r"^[a-z0-9-]+$")
    kind: SecretKind
    regex: str

    @model_validator(mode="wrap")
    @classmethod
    def _named(cls, data: object, handler):  # noqa: ANN206
        """An error names the pattern, not only its position in the list."""
        try:
            return handler(data)
        except ValidationError as error:
            name = data.get("name") if isinstance(data, dict) else None
            reasons = "; ".join(
                f"{'.'.join(map(str, detail['loc']))}: {detail['msg']}"
                for detail in error.errors(include_url=False, include_input=False)
            )
            raise ValueError(f"pattern {name!r}: {reasons}") from None


class SecretPatterns(StrictModel):
    """Typed view of ``config/secrets.yaml``. Every regex is compiled at load time."""

    version: Literal[1]
    fragments: dict[str, str] = Field(default_factory=dict)
    placeholders: tuple[str, ...] = Field(min_length=1)
    patterns: tuple[SecretPattern, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _compiles(self) -> SecretPatterns:
        names = [pattern.name for pattern in self.patterns]
        if duplicates := sorted({name for name in names if names.count(name) > 1}):
            raise ValueError(f"duplicate pattern names: {duplicates}")
        _ = self.compiled, self.placeholder
        return self

    @cached_property
    def compiled(self) -> tuple[tuple[SecretKind, re.Pattern[str]], ...]:
        compiled = []
        for pattern in self.patterns:
            regex = _compile(self._expand(pattern.regex, pattern.name), f"pattern {pattern.name!r}")
            if "value" not in regex.groupindex:
                raise ValueError(f"pattern {pattern.name!r}: the regex has no group named value")
            compiled.append((pattern.kind, regex))
        return tuple(compiled)

    @cached_property
    def placeholder(self) -> re.Pattern[str]:
        return _compile("|".join(f"(?:{text})" for text in self.placeholders), "placeholders")

    def _expand(self, regex: str, name: str, depth: int = 0) -> str:
        def fragment(match: re.Match[str]) -> str:
            if match[1] not in self.fragments or depth > 5:
                raise ValueError(f"pattern {name!r}: unknown or recursive fragment {{{match[1]}}}")
            return f"(?:{self._expand(self.fragments[match[1]], name, depth + 1)})"
        return _FRAGMENT.sub(fragment, regex)


def _compile(regex: str, what: str) -> re.Pattern[str]:
    try:
        return re.compile(regex)
    except re.error as error:
        raise ValueError(f"{what}: invalid regular expression: {error}") from None


def load_secret_patterns(path: Path) -> SecretPatterns:
    """Read and check the patterns. Raises InvalidFileError, one line, naming the pattern at fault."""
    return load_yaml_model(path, SecretPatterns)


# --- redact --------------------------------------------------------------------------------------

@dataclass(frozen=True, slots=True)
class _Span:
    start: int
    end: int
    kind: SecretKind


_PRIORITY = {kind: rank for rank, kind in enumerate(SECRET_KINDS)}


def redact(text: str, patterns: SecretPatterns) -> Redaction:
    """The text with every secret replaced by its mark, and where each one was (D27: no value)."""
    candidates = [*_line_patterns(text, patterns), *_private_keys(text), *_yaml_secrets(text), *_json_secrets(text)]
    values = (_value_only(text, candidate) for candidate in candidates)
    spans = _join(span for span in values if span and not patterns.placeholder.fullmatch(text, span.start, span.end))
    pieces, last = [], 0
    for span in spans:
        pieces += [text[last:span.start], redaction_mark(span.kind)]
        last = span.end
    return Redaction.model_validate({          # validated once: instances would be validated again
        "text": "".join([*pieces, text[last:]]),
        "findings": [{"kind": span.kind, "start": span.start, "end": span.end} for span in spans],
    })


def _value_only(text: str, span: _Span) -> _Span | None:
    """Without trailing blanks, and inside its quotes when it is quoted. None when nothing is left."""
    start, end = span.start, span.end
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    if end - start >= 2 and text[start] in "\"'" and text[end - 1] == text[start]:
        start, end = start + 1, end - 1
    return _Span(start, end, span.kind) if text[start:end].strip() else None


def _join(spans: Iterator[_Span]) -> list[_Span]:
    """Overlapping spans become one, named by the kind that comes first in SECRET_KINDS."""
    joined: list[_Span] = []
    for span in sorted(spans, key=lambda span: (span.start, -span.end)):
        if joined and span.start < joined[-1].end:
            last = joined[-1]
            kind = min(last.kind, span.kind, key=_PRIORITY.__getitem__)
            joined[-1] = _Span(last.start, max(last.end, span.end), kind)
        else:
            joined.append(span)
    return joined


def _line_patterns(text: str, patterns: SecretPatterns) -> Iterator[_Span]:
    for kind, regex in patterns.compiled:
        for match in regex.finditer(text):
            yield _Span(*match.span("value"), kind)


# --- PEM private keys ---------------------------------------------------------------------------

_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_END = re.compile(r"-----END [A-Z0-9 ]{0,40}PRIVATE KEY-----")
_FENCE = re.compile(r"^[ \t]*(?:```|~~~)", re.MULTILINE)


def _private_keys(text: str) -> Iterator[_Span]:
    """BEGIN to END. Without an END, to the end of the code block or of the message (fail closed)."""
    position, ends_left = 0, True
    while begin := _BEGIN.search(text, position):
        end = _END.search(text, begin.end()) if ends_left else None
        if end:
            stop = end.end()
        else:
            ends_left = False                       # none after this one either: search once
            fence = _FENCE.search(text, begin.end())
            stop = fence.start() if fence else len(text)
        yield _Span(begin.start(), stop, "private_key")
        position = max(stop, begin.end())


# --- YAML: kind: Secret and the users of a kubeconfig --------------------------------------------

@dataclass(slots=True)                  # not frozen: frozen fields are set one by one, slowly
class _Line:
    start: int          # of the content, after the indentation and a "- "
    end: int            # before \r\n
    col: int            # column of the content: the column of a key
    dash: bool          # a list item starts here
    blank: bool         # empty or a comment: no structure
    document: int       # -1 on a separator (---, a code fence)


_LINE = re.compile(r"^( *)((?:- +)?)(.*?)\r?$", re.MULTILINE)
_SEPARATOR = re.compile(r"(?:---|\.\.\.)(?:[ \t].*)?|(?:```|~~~).*")
_KEY = re.compile(r"(\"[^\"\r\n]*\"|'[^'\r\n]*'|[^\s\"'#:][^:\r\n]*?)[ \t]*:(?:[ \t]+|$)")
_KIND_SECRET = re.compile(r"^ *(?:- +)?kind:[ \t]*([\"']?)Secret\1[ \t]*(?:#[^\r\n]*)?\r?$", re.MULTILINE)
_USERS = re.compile(r"^users:[ \t]*(?:#[^\r\n]*)?\r?$", re.MULTILINE)
_DATA_KEYS = {"data", "stringData"}
_DATA_STARTS = tuple(quote + key for key in _DATA_KEYS for quote in ("", '"', "'"))
_USER_SECRETS = {"token", "password"}           # the other kubeconfig keys are config patterns


def _yaml_secrets(text: str) -> Iterator[_Span]:
    kinds = [match.start() for match in _KIND_SECRET.finditer(text)]
    users = [match.start() for match in _USERS.finditer(text)]
    if not kinds and not users:
        return
    lines = _lines(text)
    line_starts = [line.start - line.col for line in lines]
    yield from _manifests(text, lines, [bisect_right(line_starts, start) - 1 for start in kinds])
    yield from _kubeconfig_users(text, lines, [bisect_right(line_starts, start) - 1 for start in users])


def _lines(text: str) -> list[_Line]:
    lines, document = [], 0
    for line in _LINE.finditer(text):
        start, end = line.span(3)
        if text[start:start + 3] in ("---", "...", "```", "~~~") and _SEPARATOR.fullmatch(text, start, end):
            document += 1
            lines.append(_Line(start, end, start - line.start(), False, True, -1))
        else:
            blank = start == end or text[start] == "#"
            lines.append(_Line(start, end, start - line.start(), line.start(2) < line.end(2), blank, document))
    return lines


def _key(text: str, line: _Line) -> tuple[str, int] | None:
    """The key of a `key: value` line and where its value starts."""
    if line.blank or line.document < 0 or not (match := _KEY.match(text, line.start, line.end)):
        return None
    return match[1].strip("\"'"), match.end()


def _manifests(text: str, lines: list[_Line], kind_lines: list[int]) -> Iterator[_Span]:
    """Every value under data/stringData of a mapping that has kind: Secret, in the same document."""
    done: set[tuple[int, int]] = set()
    for index in kind_lines:
        line = lines[index]
        if (line.col, index) in done:
            continue
        first, last = _mapping(lines, index)
        done.update((line.col, member) for member in range(first, last + 1))
        for member in range(first, last + 1):
            sibling = lines[member]
            if (sibling.col == line.col and text.startswith(_DATA_STARTS, sibling.start)
                    and (key := _key(text, sibling)) and key[0] in _DATA_KEYS):
                yield from _data_values(text, lines, member, last, key[1])


def _mapping(lines: list[_Line], index: int) -> tuple[int, int]:
    """The lines of the mapping that holds line ``index``: same column, same list item, same document."""
    col, document = lines[index].col, lines[index].document
    first = last = index
    while not lines[first].dash and first > 0:
        above = lines[first - 1]
        if above.document != document or (not above.blank and above.col < col):
            break
        first -= 1
        if not above.blank and above.col == col and above.dash:
            break
    while last + 1 < len(lines):
        below = lines[last + 1]
        if below.document != document or (not below.blank and (below.col < col or below.col == col and below.dash)):
            break
        last += 1
    return first, last


def _data_values(text: str, lines: list[_Line], index: int, limit: int, value_start: int) -> Iterator[_Span]:
    """Each value of a data block. `data: {...}` on one line is one value: its keys go too (fail closed)."""
    if value_start < lines[index].end:
        yield _Span(value_start, _value_end(lines, index, limit), "secret_manifest")
        return
    entries = [member for member in range(index + 1, _value_last(lines, index, limit) + 1) if not lines[member].blank]
    if not entries:
        return
    col = lines[entries[0]].col
    for member in entries:
        line = lines[member]
        if line.col == col and not line.dash and (key := _key(text, line)):
            yield from _value(text, lines, member, limit, key[1], "secret_manifest")


def _value(text: str, lines: list[_Line], index: int, limit: int, value_start: int, kind: SecretKind) -> Iterator[_Span]:
    """The value of a key: the rest of its line, and the more indented lines below (a block scalar)."""
    end = _value_end(lines, index, limit)
    if value_start < lines[index].end and text[value_start] != "#":
        yield _Span(value_start, end, kind)
    elif end > lines[index].end:                                # `key:` alone, the value below it
        # By index: a slice would copy the rest of the lines for every key, O(N²) (a 1 MB paste, 73 s).
        below = next(lines[member] for member in range(index + 1, len(lines)) if not lines[member].blank)
        yield _Span(below.start, end, kind)


def _value_last(lines: list[_Line], index: int, limit: int) -> int:
    col, last = lines[index].col, index
    for member in range(index + 1, limit + 1):
        line = lines[member]
        if line.document != lines[index].document or (not line.blank and line.col <= col):
            break
        if not line.blank:
            last = member
    return last


def _value_end(lines: list[_Line], index: int, limit: int) -> int:
    return lines[_value_last(lines, index, limit)].end


def _kubeconfig_users(text: str, lines: list[_Line], users_lines: list[int]) -> Iterator[_Span]:
    """token and password anywhere under a top-level users: key."""
    for index in users_lines:
        last = _value_last(lines, index, len(lines) - 1)
        for member in range(index + 1, last + 1):
            if (user := _key(text, lines[member])) and user[0] in _USER_SECRETS:
                yield from _value(text, lines, member, last, user[1], "kubeconfig")


# --- JSON: kind Secret, last-applied copies, kubeconfig users ------------------------------------

_JSON_OUTSIDE = re.compile(r'\{|"((?:[^"\\\r\n]|\\.)*)"[ \t]*:')
_STRING = r'"((?:[^"\\\r\n]|\\.)*)"'
# Inside an object: a brace, a key with its string value if it has one, or any other string.
_JSON_TOKEN = re.compile(rf'[{{}}]|{_STRING}\s*:\s*(?:{_STRING})?|"(?:[^"\\\r\n]|\\.)*"?')
_LAST_APPLIED = "kubectl.kubernetes.io/last-applied-configuration"


@dataclass(slots=True)
class _Object:
    parent: int | None
    under: str | None           # the key whose value holds this object
    last_key: str | None = None
    secret: bool = False        # has "kind": "Secret"


def _json_secrets(text: str) -> Iterator[_Span]:
    """Read every JSON object of the text, then redact the string values that belong to a secret."""
    if '"kind"' not in text and '"users"' not in text:
        return
    objects, values = _json_objects(text)
    in_secret = [False] * len(objects)          # parents come before their children
    in_users = [False] * len(objects)
    for number, item in enumerate(objects):
        if item.parent is not None:
            in_secret[number] = objects[item.parent].secret or in_secret[item.parent]
            in_users[number] = in_users[item.parent]
        in_users[number] = in_users[number] or item.under == "users"
    for number, key, start, end in values:
        item = objects[number]
        if item.under in _DATA_KEYS and item.parent is not None and objects[item.parent].secret:
            yield _Span(start, end, "secret_manifest")
        elif key == _LAST_APPLIED and (item.secret or in_secret[number]):
            yield _Span(start, end, "secret_manifest")
        elif key in _USER_SECRETS and in_users[number]:
            yield _Span(start, end, "kubeconfig")


def _json_objects(text: str) -> tuple[list[_Object], list[tuple[int, str | None, int, int]]]:
    """Objects (with their parent and the key they are under) and string values, in one pass.

    Lenient: prose around JSON is skipped, a string ends at a line break, an object without its
    closing brace lasts to the end of the text.
    """
    objects: list[_Object] = []
    values: list[tuple[int, str | None, int, int]] = []
    stack: list[int] = []
    outside_key: str | None = None
    position = 0
    while True:
        if not stack:
            match = _JSON_OUTSIDE.search(text, position)
            if match and match[0] != "{":
                outside_key, position = match[1], match.end()
                continue
        else:
            match = _JSON_TOKEN.search(text, position)
        if not match:
            return objects, values
        token, position = match[0][0], match.end()
        if token == "{":
            parent = stack[-1] if stack else None
            under = objects[parent].last_key if parent is not None else outside_key
            objects.append(_Object(parent, under))
            stack.append(len(objects) - 1)
        elif token == "}":
            stack.pop()
        elif match[1] is not None:                              # "key": and maybe "value"
            current = objects[stack[-1]]
            current.last_key = match[1]
            if match[2] is not None:
                values.append((stack[-1], match[1], match.start(2), match.end(2)))
                current.secret = current.secret or (match[1] == "kind" and match[2] == "Secret")
