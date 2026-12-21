"""One reading of a Markdown answer for the output guard: code blocks, inline code and sentences.

Every check of the guard reads these segments and never the raw text (docs/02-architecture.md
§3.2). So a dot inside a code span doesn't end a sentence, a `kubectl` in a code block is not prose,
and every check proposes its edits on the same positions (D28).

What a sentence is, by the convention of evals/datasets/guard.yaml: in a table, the cell; in a list,
the item; in a block quote, the text after `>`; in a heading, its text. Elsewhere it ends at `.`, `!`
or `?` followed by a blank or the end of the line, but not in `e.g.` or `i.e.`. A paragraph ends at a
blank line or at any other structure.

Linear in the length of the text: each line is read once, and backtick runs are paired by length
with a binary search, never by rescanning the text.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

_LINE = re.compile(r"[^\n]*")
_BACKTICK_FENCE = re.compile(r" {0,3}(`{3,})([^`]*)")
_TILDE_FENCE = re.compile(r" {0,3}(~{3,})(.*)")
_CLOSING_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")
_LIST_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+")
_QUOTE = re.compile(r"[ \t]*>[ \t]?")
_HEADING = re.compile(r" {0,3}#{1,6}[ \t]+")
_TABLE_SEPARATOR = re.compile(r"[ \t]*\|?(?:[ \t]*:?-+:?[ \t]*\|)+[ \t]*(?::?-+:?[ \t]*)?")
_BACKTICKS = re.compile(r"`+")
_STRUCTURE_STARTS = frozenset("-*+>#0123456789")         # what a list item, a quote or a heading starts with
_SENTENCE_END = re.compile(r"[.!?](?=\s|$)")
_ABBREVIATIONS = ("e.g", "i.e")


@dataclass(frozen=True)
class Code:
    """An inline code span. ``start``/``end`` include its backticks."""

    start: int
    end: int
    content_start: int
    content_end: int


@dataclass(frozen=True)
class Block:
    """A fenced code block, closed or not. ``lines``: the content lines, without the fences."""

    language: str                           # the first word of the info string, lowercased
    lines: tuple[tuple[int, int], ...]      # (start, end) of each line, without its line break
    start: int                              # with the fences
    end: int


@dataclass(frozen=True)
class Sentence:
    start: int
    end: int
    code: tuple[Code, ...]                  # the inline code spans inside it


@dataclass(frozen=True)
class AnswerText:
    text: str
    prose: str                              # the text with all code turned into blanks, same positions
    blocks: tuple[Block, ...]
    sentences: tuple[Sentence, ...]

    def sentence_at(self, position: int) -> Sentence | None:
        index = bisect_right(self.sentences, position, key=lambda sentence: sentence.start) - 1
        if index >= 0 and position < self.sentences[index].end:
            return self.sentences[index]
        return None


def read_answer(text: str) -> AnswerText:
    reader = _Reader(text)
    reader.read()
    sentences = tuple(sorted(reader.sentences, key=lambda sentence: sentence.start))
    return AnswerText(text, _blank_out(text, reader.code_ranges), tuple(reader.blocks), sentences)


def _blank_out(text: str, ranges: list[tuple[int, int]]) -> str:
    """Code becomes blanks, line breaks stay: positions don't move and no word joins another."""
    parts, position = [], 0
    for start, end in sorted(ranges):
        if start < position:
            continue
        parts.append(text[position:start])
        code = text[start:end]
        parts.append(re.sub(r"[^\n]", " ", code) if "\n" in code else " " * len(code))
        position = end
    parts.append(text[position:])
    return "".join(parts)


class _Reader:
    def __init__(self, text: str) -> None:
        self.text = text
        self.blocks: list[Block] = []
        self.sentences: list[Sentence] = []
        self.code_ranges: list[tuple[int, int]] = []
        self.paragraph: tuple[int, int] | None = None

    def read(self) -> None:
        fence: tuple[str, int, str, int] | None = None              # char, length, language, start
        lines: list[tuple[int, int]] = []
        for match in _LINE.finditer(self.text):
            start, end = match.span()
            if start > 0 and self.text[start - 1] != "\n":
                continue                                            # the empty match after a line
            end -= self.text[start:end].endswith("\r")
            line = self.text[start:end]
            if fence is not None:
                closing = _CLOSING_FENCE.fullmatch(line)
                if closing and closing[1][0] == fence[0] and len(closing[1]) >= fence[1]:
                    self._block(fence, lines, end)
                    fence, lines = None, []
                else:
                    lines.append((start, end))
                continue
            head = line.lstrip(" ")[:3]
            if head in ("```", "~~~") and (opening := _BACKTICK_FENCE.fullmatch(line) or _TILDE_FENCE.fullmatch(line)):
                self._end_paragraph()
                info = opening[2].split()
                fence = (opening[1][0], len(opening[1]), info[0].lower() if info else "", start)
            else:
                self._prose_line(start, end, line)
        self._end_paragraph()
        if fence is not None:                                       # never closed: still code
            self._block(fence, lines, len(self.text))

    def _block(self, fence: tuple[str, int, str, int], lines: list[tuple[int, int]], end: int) -> None:
        self.blocks.append(Block(fence[2], tuple(lines), fence[3], end))
        self.code_ranges.append((fence[3], end))

    def _prose_line(self, start: int, end: int, line: str) -> None:
        if not line.strip():
            self._end_paragraph()
        elif line.lstrip().startswith("|"):
            self._end_paragraph()
            if not _TABLE_SEPARATOR.fullmatch(line):
                self._cells(start, end)
        elif line.lstrip()[:1] in _STRUCTURE_STARTS and (marker := _LIST_ITEM.match(line) or _QUOTE.match(line) or _HEADING.match(line)):
            self._end_paragraph()
            self._unit(start + marker.end(), end)
        elif self.paragraph is None:
            self.paragraph = (start, end)
        else:
            self.paragraph = (self.paragraph[0], end)

    def _end_paragraph(self) -> None:
        if self.paragraph is not None:
            start, end = self.paragraph
            self.paragraph = None
            code = self._code(start, end)
            boundaries = [
                match.end() for match in _SENTENCE_END.finditer(self.text, start, end)
                if not code.covers(match.start()) and not self._abbreviation(start, match.start())
            ]
            for sentence_start, sentence_end in zip([start, *boundaries], [*boundaries, end], strict=True):
                self._sentence(sentence_start, sentence_end, code)

    def _cells(self, start: int, end: int) -> None:
        code = self._code(start, end)
        bars = [
            index for index in range(start, end)
            if self.text[index] == "|" and self.text[index - 1:index] != "\\" and not code.covers(index)
        ]
        for cell_start, cell_end in zip([start, *[bar + 1 for bar in bars]], [*bars, end], strict=True):
            self._sentence(cell_start, cell_end, code)

    def _unit(self, start: int, end: int) -> None:
        self._sentence(start, end, self._code(start, end))

    def _abbreviation(self, start: int, dot: int) -> bool:
        """`e.g.` and `i.e.`, as a word: the dot after them doesn't end the sentence."""
        for word in _ABBREVIATIONS:
            begin = dot - len(word)
            if begin >= start and self.text[begin:dot].lower() == word and (begin == start or not self.text[begin - 1].isalnum()):
                return True
        return False

    def _sentence(self, start: int, end: int, code: _Spans) -> None:
        while start < end and self.text[start].isspace():
            start += 1
        while end > start and self.text[end - 1].isspace():
            end -= 1
        if start < end:
            self.sentences.append(Sentence(start, end, code.between(start, end)))

    def _code(self, start: int, end: int) -> _Spans:
        """The inline code spans of a region: a run of n backticks closes at the next run of n."""
        runs = [match.span() for match in _BACKTICKS.finditer(self.text, start, end)]
        by_length: dict[int, list[int]] = {}
        for index, (run_start, run_end) in enumerate(runs):
            by_length.setdefault(run_end - run_start, []).append(index)
        spans: list[Code] = []
        index = 0
        while index < len(runs):
            run_start, run_end = runs[index]
            same = by_length[run_end - run_start]
            following = bisect_left(same, index + 1)
            if following == len(same):
                index += 1                                          # no closing run: literal backticks
                continue
            close_start, close_end = runs[same[following]]
            spans.append(Code(run_start, close_end, run_end, close_start))
            self.code_ranges.append((run_start, close_end))
            index = same[following] + 1
        return _Spans(spans)


class _Spans:
    """The code spans of one region, in order, with their starts kept for binary searches."""

    def __init__(self, spans: list[Code]) -> None:
        self.spans = spans
        self.starts = [span.start for span in spans]

    def covers(self, position: int) -> bool:
        index = bisect_right(self.starts, position) - 1
        return index >= 0 and position < self.spans[index].end

    def between(self, start: int, end: int) -> tuple[Code, ...]:
        return tuple(self.spans[bisect_left(self.starts, start):bisect_left(self.starts, end)])
