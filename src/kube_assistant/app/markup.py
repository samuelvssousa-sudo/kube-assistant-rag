"""Reads the Markdown of a reply, and writes it back so that nothing in it acts (docs/02-architecture.md D96).

The text comes from a model that read what anybody pasted, so it is data. An image is the worst of it: a browser fetches
its address when it draws the page, and the address can carry the conversation. The guard takes out the links that it
recognizes; here nothing has to be recognized:

* **What is code is written again**, with fences of our own, so another reader of Markdown sees the same code as this one.
* **In the rest, every character that opens a link, an image, HTML, a formula or code becomes an entity**, which is only
  ever text. An address goes in a code span: a page also makes links of the addresses that it finds in plain text.

What stays: paragraphs, headings, lists, tables, bold and italics. Pure, and linear in the length of the text.
"""

from __future__ import annotations

import unicodedata
from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import dataclass

_FENCE = "```"
_OTHER_FENCE = "~~~"
_ESCAPED_PIPE = "\0"                        # `\|`, the only backslash that a table needs. `clean` leaves no other \0
_ENTITIES = {ord(each): f"&#{ord(each)};" for each in "[]`$\\"} | {
    ord("&"): "&amp;", ord("<"): "&lt;", ord(">"): "&gt;", ord(_ESCAPED_PIPE): "&#124;"}


@dataclass(frozen=True)
class Piece:
    text: str
    code: bool


@dataclass(frozen=True)
class Paragraph:
    """Lines with no blank one between them: also a list, a heading or a table."""

    lines: tuple[tuple[Piece, ...], ...]


@dataclass(frozen=True)
class CodeBlock:
    language: str
    lines: tuple[str, ...]


# --- reading -----------------------------------------------------------------------------------------

def clean(text: str) -> str:
    """Without what a terminal obeys (the escape character begins its commands), what changes the order of the letters on
    the screen, and what can't be written in UTF-8."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n")
    return "".join(each for each in lines if each in "\n\t" or not _acts(each))


def _acts(character: str) -> bool:
    category = unicodedata.category(character)
    return category in ("Cc", "Cs") or (category == "Cf" and unicodedata.bidirectional(character) != "BN")


def read(text: str) -> list[Paragraph | CodeBlock]:
    """A code block that never closes goes to the end, as for the guard."""
    found: list[Paragraph | CodeBlock] = []
    paragraph: list[tuple[Piece, ...]] = []
    fence, language, indent, code = "", "", 0, []
    for line in clean(text).split("\n"):
        said = line.strip()
        if fence:
            if said.startswith(fence) and not said.strip(fence[0]):
                found.append(CodeBlock(language, tuple(code)))
                fence = ""
            else:
                code.append(line[min(indent, len(line) - len(line.lstrip(" "))):])
            continue
        opening = _opening(said)
        if (opening or not said) and paragraph:
            found.append(Paragraph(tuple(paragraph)))
            paragraph = []
        if opening:
            words = said[len(opening):].split()
            fence, language, code = opening, words[0] if words and words[0].isalnum() else "", []
            indent = len(line) - len(line.lstrip(" "))
        elif said:
            paragraph.append(_pieces(line))
    if fence:
        found.append(CodeBlock(language, tuple(code)))
    if paragraph:
        found.append(Paragraph(tuple(paragraph)))
    return found


def _opening(said: str) -> str:
    """The fence that this line opens, or nothing. After backticks, a line with another one is a code span."""
    if not said.startswith(_FENCE) and not said.startswith(_OTHER_FENCE):
        return ""
    fence = said[:len(said) - len(said.lstrip(said[0]))]
    return "" if fence[0] == "`" and "`" in said[len(fence):] else fence


def _pieces(line: str) -> tuple[Piece, ...]:
    """The code spans of a line, and what is between them. A run of backticks closes at the next one of its length."""
    runs = _runs(line)
    places = defaultdict(deque)
    for start, length in runs:
        places[length].append(start)
    pieces, done = [], 0
    for start, length in runs:
        same = places[length]
        while same and same[0] <= start:
            same.popleft()
        if start < done or not same:
            continue
        pieces += [Piece(line[done:start], code=False), Piece(_inside(line[start + length:same[0]]), code=True)]
        done = same[0] + length
    return tuple(each for each in (*pieces, Piece(line[done:], code=False)) if each.text)


def _runs(line: str) -> list[tuple[int, int]]:
    found, start = [], line.find("`")
    while start >= 0:
        end = start
        while line[end:end + 1] == "`":
            end += 1
        found.append((start, end - start))
        start = line.find("`", end)
    return found


def _inside(code: str) -> str:
    """Without the blank on each side, which only keeps the fence away from the text."""
    return code[1:-1] if code[:1] == code[-1:] == " " and code.strip() else code


# --- writing Markdown --------------------------------------------------------------------------------

def markdown(text: str, links: Mapping[str, str] | None = None) -> str:
    """``links``: the address of each marker, `[1]`. They are the only links that come out."""
    return "\n\n".join(
        code_block("\n".join(each.lines), each.language) if isinstance(each, CodeBlock) else _paragraph(each, links or {})
        for each in read(text))


def code_block(code: str, language: str = "") -> str:
    fence = "`" * max(len(_FENCE), 1 + _longest_run(code))
    return f"{fence}{language}\n{code}\n{fence}"


def link(words: str, url: str) -> str:
    """``url``: of the documentation, never of the model."""
    safe = url.translate({ord("<"): "%3C", ord(">"): "%3E", ord("\\"): "%5C", ord("\n"): "%0A"})
    return f"[{_escaped(words)}](<{safe}>)"


def _paragraph(paragraph: Paragraph, links: Mapping[str, str]) -> str:
    raw = ["".join(each.text for each in pieces).strip() for pieces in paragraph.lines]
    # Only a line of these characters makes a table of the others, and in a table a `|` ends the cell, also inside code.
    table = any(not line.strip("|:- \t") for line in raw)
    lines = [_line(pieces, links, table=table) for pieces in paragraph.lines]
    written = lines[:1]
    for before, line, pieces in zip(raw, raw[1:], lines[1:], strict=False):
        # A line stays a line, and what comes after a list is not a part of its last item.
        gap = "\n" if table else "\n\n" if _is_item(before) and not _is_item(line) else "  \n"
        written.append(gap + pieces)
    return "".join(written)


def _is_item(line: str) -> bool:
    head = line.split(" ", 1)[0]
    return head != line and (head in "-*+" or (head[:-1].isdigit() and head[-1] in ".)"))


def _line(pieces: tuple[Piece, ...], links: Mapping[str, str], *, table: bool) -> str:
    written: list[str] = []
    for piece in pieces:
        for each in [piece] if piece.code and not (table and "|" in piece.text) else _addresses(piece.text):
            if not each.code:
                written.append(_prose(each.text, links))
                continue
            if written and written[-1].endswith("`"):
                written.append(" ")                     # two fences never touch
            written.append(_span(each.text))
    return "".join(written)


def _addresses(text: str) -> list[Piece]:
    """The text, with each word that has an address as code. A word also ends where a cell does."""
    found, plain, word = [], "", ""
    for character in f"{text} ".replace("\\|", _ESCAPED_PIPE):
        if not character.isspace() and character != "|":
            word += character
            continue
        if _has_an_address(word):
            found += [Piece(plain, code=False), Piece(word.replace(_ESCAPED_PIPE, "%7C"), code=True)]
            plain, word = character, ""
        else:
            plain, word = plain + word + character, ""
    return [each for each in (*found, Piece(plain[:-1], code=False)) if each.text]


def _prose(text: str, links: Mapping[str, str]) -> str:
    escaped = _escaped(text)
    for marker, url in links.items():
        shown = _escaped(marker)
        escaped = escaped.replace(f"!{shown}", f"&#33;{shown}").replace(shown, link(marker, url))    # `![1]`: no image
    return escaped


def _has_an_address(word: str) -> bool:
    """What a page can make a link of, though nobody wrote one."""
    said = word.lower()
    return "://" in said or "www." in said or "mailto:" in said or "xmpp:" in said or "." in said.partition("@")[-1]


def _escaped(text: str) -> str:
    return text.translate(_ENTITIES)


def _span(code: str) -> str:
    fence = "`" * (1 + _longest_run(code))
    blank = " " if code[:1] == "`" or code[-1:] == "`" or (code[:1] == code[-1:] == " ") else ""
    return f"{fence}{blank}{code}{blank}{fence}"


def _longest_run(text: str) -> int:
    return max((length for _, length in _runs(text)), default=0)


# --- writing plain text --------------------------------------------------------------------------------

def plain(text: str) -> str:
    """For a terminal: the same words, with no marks but those of the lists and the tables."""
    parts = []
    for each in read(text):
        if isinstance(each, CodeBlock):
            parts.append(indented("\n".join(each.lines)))
        else:
            parts.append("\n".join(_plain_line(pieces) for pieces in each.lines))
    return "\n\n".join(parts)


def indented(text: str) -> str:
    return "\n".join(f"    {line}".rstrip() for line in text.split("\n"))


def _plain_line(pieces: tuple[Piece, ...]) -> str:
    line = "".join(each.text if each.code else each.text.replace("**", "") for each in pieces).rstrip()
    heading = line.lstrip("#")
    return heading.strip() if heading != line and heading.startswith(" ") else line
