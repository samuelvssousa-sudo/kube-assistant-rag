"""Did the user state it? The provenance check of a profile candidate (architecture §4, D45-D48).

``check(candidate, sources, settings)`` is pure: the LLM proposes a value, and this decides from the
user's own messages, redacted, never from a reply or the summary. Finding the string is not enough
(`image: nginx:1.31` holds "1.31"); what counts is where it is:

* in a pasted block, only inside a pattern of the key (`Server Version: v1.31.4`);
* in typed text, as an isolated value (a version, or a word of the provider table), unless its sentence
  names another value of the key, has a negation before it or is a question: then it is ambiguous, and the
  user is asked (D45). Asking costs a message; a wrong fact costs every later session.

The newest message that states the key decides (D47). Each message is read again here, as step 1c read
it (``find_pasted``): deterministic, so nothing of it is stored.

Linear in the length of the messages: each sentence is read once per regex, and the negation of a
sentence is found once, not once per value in it.
"""

from __future__ import annotations

import re
from bisect import bisect_right
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from kube_assistant.memory.settings import ProfileSettings
from kube_assistant.rules import find_pasted, minor_version
from kube_assistant.schemas.llm_output import ProfileCandidate, ProfileKey
from kube_assistant.schemas.profile import Accepted, ProfileDecision, Rejected, Rejection, UserMessage

__all__ = ["check", "excerpt"]

# Typed: a Kubernetes version standing alone (`1.31`, `v1.31.4`, `(1.31)`, `1.31.` at the end of a
# sentence). Not a part of `11.31`, `1.310`, `nginx:1.31`, `app-1.31`, `1.31.4.5`, `v1.31-rc`, a path.
_TYPED_VERSION = re.compile(r"(?<![\w.:/\\@+~-])[vV]?1\.(\d{1,2})(?:\.(?:\d{1,3}|x))?(?![\w/\\+@-]|\.\w)")
# Pasted, outside the patterns: any 1.x whose digits are not part of a longer number.
_LOOSE_VERSION = re.compile(r"(?<![\d.])[vV]?1\.(\d{1,2})(?!\d)")
_URL = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://\S+|\bwww\.\S+")
_NEGATION = re.compile(r"\b(?:not|never|no\s+longer|instead\s+of|cannot)\b|n['’]t\b", re.IGNORECASE)
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)|\n")
# A `?` that ends its sentence, also inside a closing quote or bracket: `(is it 1.31?)`, `1.31?!`.
_QUESTION = re.compile(r"""\?(?=[)\]"'’”*_`!]{0,3}(?:\s|$))""")
_WORD = re.compile(r"\S+")
_MARK = re.compile(r"\[REDACTED:[a-z_]+\]")
_ELLIPSIS = " … "

Span = tuple[int, int]


@dataclass(frozen=True, slots=True)
class _Statement:
    """A value of the key stated in a message: by a pattern in a paste, or typed."""

    value: str
    ambiguous: bool                         # several values, a negation, or a question
    asked: bool                             # ambiguous only because its sentence is a question
    source: Span                            # the sentence, or the lines of the pattern's match
    evidence: Span                          # the value, or the match up to the end of the value
    found: Span                             # the value as written


@dataclass(frozen=True, slots=True)
class _Reading:
    statements: tuple[_Statement, ...]      # in the order of the text
    pasted: frozenset[str]                  # the values in pasted blocks, outside any pattern


def check(candidate: ProfileCandidate, sources: Sequence[UserMessage], settings: ProfileSettings) -> ProfileDecision:
    """``sources``: the user's messages of the session, oldest first, the current one last."""
    key = candidate.key
    value = _normalize(key, candidate.value, settings)
    if value is None:
        return Rejected(key=key, value=candidate.value, reason=Rejection.INVALID_VALUE)
    pasted_in: str | None = None
    for message in reversed(sources):
        reading = _read(message.text, key, settings)
        if reading.statements:
            return _decide(key, value, message, reading.statements, settings)
        if pasted_in is None and value in reading.pasted:
            pasted_in = message.message_id
    if pasted_in is not None:
        return Rejected(key=key, value=value, reason=Rejection.PASTED_WITHOUT_PATTERN, message_id=pasted_in)
    return Rejected(key=key, value=value, reason=Rejection.NOT_STATED)


def _decide(
    key: ProfileKey, value: str, message: UserMessage, statements: Sequence[_Statement], settings: ProfileSettings
) -> ProfileDecision:
    """The message that states the key decides: the value, ambiguous, or another value (D47)."""
    for statement in statements:
        if statement.value == value and not statement.ambiguous:
            text = excerpt(message.text, statement.source, statement.evidence, statement.found, settings.excerpt_length)
            return Accepted(key=key, value=value, source_message_id=message.message_id, excerpt=text)
    stated_otherwise = all(statement.value != value for statement in statements)
    # A question about another value contradicts, in silence: asking at each one would be noise (D47).
    clearly = any(not statement.ambiguous or statement.asked for statement in statements)
    reason = Rejection.CONTRADICTED if stated_otherwise and clearly else Rejection.AMBIGUOUS
    return Rejected(key=key, value=value, reason=reason, message_id=message.message_id)


def _normalize(key: ProfileKey, text: str, settings: ProfileSettings) -> str | None:
    if key == "cloud_provider":
        return settings.provider(text)
    try:
        return minor_version(text)
    except ValueError:
        return None


# --- reading a message ---------------------------------------------------------------------------

def _read(text: str, key: ProfileKey, settings: ProfileSettings) -> _Reading:
    blocks = [(block.start, block.end) for block in find_pasted(text)]
    statements: list[_Statement] = []
    pasted: set[str] = set()
    for start, end in blocks:
        for pattern in settings.patterns[key]:
            for match in pattern.compiled.finditer(text, start, end):
                value = _normalize(key, match["value"], settings)
                if value is not None:
                    found = match.span("value")
                    first = match.start() + len(match[0]) - len(match[0].lstrip())     # not its indentation
                    source = (text.rfind("\n", 0, first) + 1, _line_end(text, found[1], end))
                    statements.append(_Statement(value, False, False, source, (first, found[1]), found))
        pasted.update(value for _, value in _values(text, key, start, end, settings, loose=True))
    for start, end in _typed_parts(blocks, len(text)):
        statements += _typed(text, key, start, end, settings)
    return _Reading(tuple(sorted(statements, key=lambda statement: statement.found)), frozenset(pasted))


def _typed(text: str, key: ProfileKey, start: int, end: int, settings: ProfileSettings) -> Iterator[_Statement]:
    """The values typed in each sentence of ``text[start:end]``, ambiguous or not (D45)."""
    urls = [match.span() for match in _URL.finditer(text, start, end)]
    url_starts = [url_start for url_start, _ in urls]
    for sentence in _sentences(text, start, end):
        found = [
            (span, value) for span, value in _values(text, key, *sentence, settings, loose=False)
            if not _inside(span, urls, url_starts)
        ]
        if not found:
            continue
        several = len({value for _, value in found}) > 1
        negation = _NEGATION.search(text, *sentence)
        question = max((match.start() for match in _QUESTION.finditer(text, *sentence)), default=-1)
        for span, value in found:
            unclear = several or (negation is not None and negation.start() < span[0])
            asked = question >= span[1]
            yield _Statement(value, unclear or asked, asked and not unclear, sentence, span, span)


def _values(
    text: str, key: ProfileKey, start: int, end: int, settings: ProfileSettings, *, loose: bool
) -> Iterator[tuple[Span, str]]:
    if key == "cloud_provider":
        for match in settings.provider_words.finditer(text, start, end):
            provider = settings.provider(match[0])
            if provider is not None:
                yield match.span(), provider
        return
    for match in (_LOOSE_VERSION if loose else _TYPED_VERSION).finditer(text, start, end):
        yield match.span(), f"1.{int(match[1])}"


def _typed_parts(blocks: Sequence[Span], length: int) -> Iterator[Span]:
    position = 0
    for start, end in blocks:
        if position < start:
            yield position, start
        position = end
    if position < length:
        yield position, length


def _sentences(text: str, start: int, end: int) -> Iterator[Span]:
    """A sentence ends at a line break, or at `.`, `!` or `?` followed by a blank or the end."""
    position = start
    for match in _SENTENCE_END.finditer(text, start, end):
        if match.end() > position:
            yield position, match.end()
        position = match.end()
    if position < end:
        yield position, end


def _inside(span: Span, urls: Sequence[Span], url_starts: Sequence[int]) -> bool:
    index = bisect_right(url_starts, span[0]) - 1
    return index >= 0 and span[0] < urls[index][1]


def _line_end(text: str, position: int, limit: int) -> int:
    end = text.find("\n", position, limit)
    return limit if end < 0 else end


# --- the excerpt -------------------------------------------------------------------------------------

def excerpt(text: str, source: Span, evidence: Span, found: Span, length: int) -> str:
    """What stays of the source when the message is gone: one line of at most ``length`` characters,
    whitespace runs as one blank, around the evidence and cut at word edges (D48).

    Longer evidence than ``length`` (a YAML block): its first word, ``…``, and the context of the value.
    Edges that would cut the evidence (one long word): the window as it is, out of any redaction mark.
    """
    line, (evidence_start, _, value_start, value_end) = _collapse(text, source, (*evidence, *found))
    if len(line) <= length:
        return line
    if value_end - evidence_start <= length:
        return _window(line, evidence_start, value_end, length, 0)
    head_end = line.find(" ", evidence_start, value_start)
    if head_end < 0 or head_end - evidence_start > length // 2:     # no first word to keep: minified JSON
        return _window(line, value_start, value_end, length, 0)
    head = line[evidence_start:head_end]
    return head + _ELLIPSIS + _window(line, value_start, value_end, length - len(head) - len(_ELLIPSIS), head_end + 1)


def _collapse(text: str, source: Span, points: tuple[int, int, int, int]) -> tuple[str, tuple[int, int, int, int]]:
    """``text[source]`` as one line, and where each point went. Each point starts or ends a run of
    non-blank characters, the value or the evidence: (start, end, start, end)."""
    words = list(_WORD.finditer(text, *source))
    starts = [word.start() for word in words]
    offsets, position = [], 0
    for word in words:
        offsets.append(position)
        position += len(word[0]) + 1
    line = " ".join(word[0] for word in words)

    def where(point: int, is_end: bool) -> int:
        at = point - 1 if is_end else point
        index = bisect_right(starts, at) - 1
        return offsets[index] + at - starts[index] + is_end

    return line, tuple(where(point, index % 2 == 1) for index, point in enumerate(points))


def _window(line: str, start: int, end: int, length: int, low: int) -> str:
    """``length`` characters of ``line`` from ``low`` on, centered on ``start``..``end``, at word edges."""
    first = max(min((start + end - length) // 2, len(line) - length), low)
    last = min(first + length, len(line))
    cut_first, cut_last = first, last
    while not _edge(line, cut_first):
        cut_first += 1
    while not _edge(line, cut_last):
        cut_last -= 1
    if cut_first <= start and cut_last >= end:
        return line[cut_first:cut_last].strip()
    for mark in _MARK.finditer(line):                   # a word too long to keep whole: never half a mark
        if mark.start() < first < mark.end():
            first = mark.end()
        if mark.start() < last < mark.end():
            last = mark.start()
    return line[first:last].strip()


def _edge(line: str, position: int) -> bool:
    return position in (0, len(line)) or line[position - 1] == " " or line[position] == " "

