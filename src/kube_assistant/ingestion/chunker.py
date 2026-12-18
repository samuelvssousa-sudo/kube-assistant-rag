"""Chunker (step 4.3): the parsed sections of a page → chunks (docs/02-architecture.md §2, D12).

Rules, in order:

1. **The unit is the section.** A chunk covers one section, a part of one, or adjacent small
   sections, and lists every section it covers in ``section_anchors``.
2. **Empty sections** (a title only) make no chunk: their title is in the context header of
   their children.
3. **Small sections** (body under ``min_chars``, see ``is_small``) are merged with a neighbour of the same topic:
   a section followed by its first child merges forward with it; a leaf merges forward with its
   next sibling, or, when it is the last one, backward with its previous sibling. A merge never
   crosses a page, never crosses another heading (only adjacent sections merge, so an empty or
   higher heading between them blocks it) and never goes over ``max_chars``. A merged chunk can
   merge again while it is still small.
4. **Large sections** are split between paragraphs, never inside a code block; the last short
   paragraph of a part is repeated at the start of the next one (overlap). A paragraph that
   introduces a code block (it ends with `:`, or it is an `Example file:` line) stays with it.
   A long list is cut between its top-level items, and the parts are balanced so the last one
   is not a tiny leftover. A code block longer than ``max_chars`` stays whole by default
   (D12 b: such chunks are counted by ``oversize_chunks``); the experiment
   ``split_long_code_blocks`` cuts command outputs by lines instead, closing and reopening the
   block in each part (D12 a). Manifests (YAML, JSON) are never cut.
5. **Every chunk starts with its context header**, the path of titles (`Page › Section › Sub`).
   Its ID is `<page-slug>:<first anchor>:<n>` (n counts the parts of a split section), its URL
   points to its first section, ``min_version`` is the page's, and ``feature_states`` is the
   union of the states that apply to its sections (D8).

Everything here is a pure function of the parsed pages and the settings: two runs give the same
chunks, and ``render_chunks`` the same bytes.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kube_assistant.ingestion.parser import OVERVIEW_ANCHOR, ParsedPage, Section, feature_states_for
from kube_assistant.schemas.chunk import Chunk, FeatureState
from kube_assistant.yaml_files import load_yaml_model

HEADER_SEPARATOR = " › "
PARAGRAPH_BREAK = "\n\n"

_FENCE_OPEN = re.compile(r"^[ \t]*(`{3,}|~{3,})")
_EXAMPLE_LINE = re.compile(r"^Example file: `[^`]+`$")     # written by the parser (D11)

# Code blocks never cut, even in the split experiment: a manifest cut in two is two invalid files.
MANIFEST_LANGUAGES = frozenset({"yaml", "yml", "json"})


class ChunkingSettings(BaseModel):
    """Sizes in characters (config/chunking.yaml). Starting values; step 5 compares alternatives."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    max_chars: int = Field(gt=0)
    min_chars: int = Field(ge=0)
    overlap_chars: int = Field(ge=0)
    # D12: off = (b) long code blocks stay whole and are measured; on = (a) the experiment that
    # cuts long command outputs by lines. Step 5 decides by Recall@5 on the dev split.
    split_long_code_blocks: bool = False

    @model_validator(mode="after")
    def _consistent(self) -> ChunkingSettings:
        if self.min_chars >= self.max_chars:
            raise ValueError("min_chars must be below max_chars")
        if self.overlap_chars >= self.max_chars:
            raise ValueError("overlap_chars must be below max_chars")
        return self


def load_chunking_settings(path: Path) -> ChunkingSettings:
    return load_yaml_model(path, ChunkingSettings)


# --- entry points ------------------------------------------------------------------------------

def chunk_pages(pages: Iterable[ParsedPage], settings: ChunkingSettings) -> list[Chunk]:
    """Chunks of every page, in page order. Pages are chunked independently: never merged."""
    return [chunk for page in pages for chunk in chunk_page(page, settings)]


def chunk_page(page: ParsedPage, settings: ChunkingSettings) -> list[Chunk]:
    groups = _merge_small_sections(page, settings)
    return [chunk for group in groups for chunk in _group_chunks(page, group, settings)]


def chunk_body(text: str) -> str:
    """A chunk's text without its context header: what the chunk says, as opposed to where it is."""
    return text.partition(PARAGRAPH_BREAK)[2]


def is_small(text: str, settings: ChunkingSettings) -> bool:
    """Is this chunk text (header included) small? Its body is under min_chars.

    The one measure of "small": the merge rules use it on the text a group would have, and the
    report uses it on the chunks written (``undersize_chunks``). The header is left out: a long
    path of titles doesn't make two lines of text worth a retrieval slot.
    """
    return len(chunk_body(text)) < settings.min_chars


def undersize_chunks(chunks: Iterable[Chunk], settings: ChunkingSettings) -> list[str]:
    """IDs of the chunks that are still small after the merge rules (no merge was allowed)."""
    return [chunk.chunk_id for chunk in chunks if is_small(chunk.text, settings)]


def oversize_chunks(chunks: Iterable[Chunk], settings: ChunkingSettings) -> list[str]:
    """IDs of the chunks over ``max_chars``: their end may not reach the embedding model (D12)."""
    return [chunk.chunk_id for chunk in chunks if len(chunk.text) > settings.max_chars]


def is_code_kept_whole(text: str, settings: ChunkingSettings) -> bool:
    """Is this chunk one unit the chunker never cuts, holding code? The D12 (b) exception.

    A unit is a paragraph, or a code block with what is glued to it (its introduction, a command
    block right before its output). A part over max_chars can only be such a unit alone.
    """
    header, _, body = text.partition(PARAGRAPH_BREAK)
    budget = settings.max_chars - len(header) - len(PARAGRAPH_BREAK)
    units = _units(body, budget)
    if settings.split_long_code_blocks:
        units = [piece for unit in units for piece in _split_code_unit(unit, budget)]
    return len(units) == 1 and _has_fence(units[0])


def render_chunks(chunks: Iterable[Chunk]) -> str:
    """data/chunks.jsonl: one JSON object per line, fields in schema order, UTF-8."""
    return "".join(chunk.model_dump_json() + "\n" for chunk in chunks)


# --- small sections ----------------------------------------------------------------------------

# A group is a list of indices into page.sections: the sections one chunk (or one split) covers.
Group = list[int]


def _merge_small_sections(page: ParsedPage, settings: ChunkingSettings) -> list[Group]:
    """Start with one group per non-empty section, then merge small groups until none can merge."""
    groups: list[Group] = [[index] for index, section in enumerate(page.sections) if section.text]
    merged = True
    while merged:
        merged = False
        for position, group in enumerate(groups):
            if not is_small(_group_text(page, group), settings):
                continue
            target = _merge_target(page, groups, position, settings)
            if target is not None:
                first, second = sorted((position, target))
                groups[first:second + 1] = [groups[first] + groups[second]]
                merged = True
                break           # positions changed: start again from the first group
    return groups


def _merge_target(page: ParsedPage, groups: list[Group], position: int, settings: ChunkingSettings) -> int | None:
    """The neighbouring group a small group merges with, or None if it stays alone."""
    group = groups[position]
    last = group[-1]
    has_child_next = _is_child(page, last, last + 1)
    if position + 1 < len(groups):
        following = groups[position + 1]
        adjacent = following[0] == last + 1          # no empty heading between them
        related = has_child_next or _is_sibling(page, last, following[0])
        if adjacent and related and _fits(page, group + following, settings):
            return position + 1
    if position > 0 and not has_child_next:          # a leaf: backward, to its previous sibling
        preceding = groups[position - 1]
        adjacent = preceding[-1] == group[0] - 1
        if adjacent and _is_sibling(page, preceding[-1], group[0]) and _fits(page, preceding + group, settings):
            return position - 1
    return None


def _is_child(page: ParsedPage, parent: int, child: int) -> bool:
    """Is section ``child`` a direct child of ``parent``? Top-level sections are the overview's."""
    if child >= len(page.sections):
        return False
    parent_section, child_section = page.sections[parent], page.sections[child]
    if parent_section.anchor == OVERVIEW_ANCHOR:
        return child_section.ancestors == ()
    return child_section.ancestors[-1:] == (parent_section.anchor,)


def _is_sibling(page: ParsedPage, one: int, other: int) -> bool:
    sections = page.sections
    if OVERVIEW_ANCHOR in (sections[one].anchor, sections[other].anchor):
        return False
    return sections[one].ancestors == sections[other].ancestors


def _fits(page: ParsedPage, group: Group, settings: ChunkingSettings) -> bool:
    return len(_group_text(page, group)) <= settings.max_chars


# --- chunk text --------------------------------------------------------------------------------

def _header(section: Section) -> str:
    return HEADER_SEPARATOR.join(section.path)


def _group_text(page: ParsedPage, group: Group) -> str:
    """Header of the first section, its text, then each further section under its own heading."""
    first = page.sections[group[0]]
    parts = [_header(first), first.text]
    for index in group[1:]:
        section = page.sections[index]
        parts += [f"{'#' * section.level} {section.title}", section.text]
    return PARAGRAPH_BREAK.join(parts)


def _group_chunks(page: ParsedPage, group: Group, settings: ChunkingSettings) -> list[Chunk]:
    text = _group_text(page, group)
    if len(text) <= settings.max_chars or len(group) > 1:     # merges never go over max_chars
        texts = [text]
    else:
        section = page.sections[group[0]]
        texts = _split(_header(section), section.text, settings)
    sections = [page.sections[index] for index in group]
    first = sections[0]
    url = page.url if first.anchor == OVERVIEW_ANCHOR else f"{page.url}#{first.anchor}"
    states = _union(state for section in sections for state in feature_states_for(page, section))
    return [
        Chunk(
            chunk_id=f"{page.slug}:{first.anchor}:{number}",
            page_slug=page.slug,
            url=url,
            section_anchors=[section.anchor for section in sections],
            alternative_anchors=[anchor for section in sections for anchor in section.alternative_anchors],
            feature_states=states,
            min_version=page.min_version,
            text=part,
        )
        for number, part in enumerate(texts)
    ]


def _union(states: Iterable[FeatureState]) -> list[FeatureState]:
    """Each state once, in order of first appearance."""
    unique: list[FeatureState] = []
    for state in states:
        if state not in unique:
            unique.append(state)
    return unique


# --- splitting a large section -----------------------------------------------------------------

def _split(header: str, body: str, settings: ChunkingSettings) -> list[str]:
    """Pack paragraphs into parts of at most max_chars (header included), with overlap.

    Greedy packing can leave a tiny last part (a closing sentence alone would waste a retrieval
    slot). When it does, the same units are packed again under smaller budgets, and the first
    packing with the same number of parts and no tiny last part wins: the parts get balanced.
    """
    budget = settings.max_chars - len(header) - len(PARAGRAPH_BREAK)
    units = _units(body, budget)
    if settings.split_long_code_blocks:
        units = [piece for unit in units for piece in _split_code_unit(unit, budget)]
    parts = _pack(header, units, settings.max_chars, settings)
    step = max(1, settings.max_chars // 20)
    for budget in range(settings.max_chars - step, settings.max_chars // 2, -step):
        if not _ends_tiny(parts, settings):
            break
        candidate = _pack(header, units, budget, settings)
        if len(candidate) == len(parts) and not _ends_tiny(candidate, settings):
            parts = candidate
    return [PARAGRAPH_BREAK.join([header, *part.units]) for part in parts]


class _Part:
    """The units of one part; ``repeated`` when its first unit is the previous part's last."""

    def __init__(self, units: list[str], repeated: bool) -> None:
        self.units = units
        self.repeated = repeated

    @property
    def new_content(self) -> str:
        return PARAGRAPH_BREAK.join(self.units[1:] if self.repeated else self.units)


def _pack(header: str, units: list[str], budget: int, settings: ChunkingSettings) -> list[_Part]:
    """Greedy packing under ``budget``; the overlap is added only where max_chars allows it."""

    def size(candidate: list[str]) -> int:
        return len(header) + len(PARAGRAPH_BREAK) + len(PARAGRAPH_BREAK.join(candidate))

    parts: list[_Part] = []
    current = _Part([], repeated=False)
    for unit in units:
        if current.units and size([*current.units, unit]) > budget:
            parts.append(current)
            last = current.units[-1]
            repeat = (
                len(last) <= settings.overlap_chars
                and not _has_fence(last)
                and size([last, unit]) <= settings.max_chars
            )
            current = _Part([last] if repeat else [], repeated=repeat)
        current.units.append(unit)      # a unit larger than the budget gets a part of its own, whole
    if current.units:
        parts.append(current)
    return parts


def _ends_tiny(parts: list[_Part], settings: ChunkingSettings) -> bool:
    # Not ``is_small``: the question is whether the last part brings enough *new* text, so the
    # paragraph repeated from the previous part (overlap) doesn't count.
    return len(parts) > 1 and len(parts[-1].new_content) < settings.min_chars


def _units(body: str, budget: int) -> list[str]:
    """Paragraphs, with each code block whole and glued to the paragraph that introduces it.

    A paragraph longer than ``budget`` that is a list (and holds no code) is cut between its
    top-level items: a list written without blank lines is one paragraph of the source.
    """
    units: list[str] = []
    for block in _blocks(body):
        if units and _starts_with_fence(block) and _introduces_code(units[-1]):
            units[-1] = f"{units[-1]}{PARAGRAPH_BREAK}{block}"
        elif len(block) > budget and not _has_fence(block):
            units += _list_items(block)
        else:
            units.append(block)
    return units


_LIST_ITEM = re.compile(r"^([ \t]*)(?:[-*+]|\d+[.)])[ \t]+")


def _list_items(block: str) -> list[str]:
    """Cut a block at its top-level list items; lines before the first item stay with it."""
    lines = block.split("\n")
    first_item = next((match for line in lines if (match := _LIST_ITEM.match(line))), None)
    if first_item is None:
        return [block]                  # prose without a list: kept whole
    indent = first_item.group(1)
    items: list[list[str]] = []
    seen_item = False
    for line in lines:
        match = _LIST_ITEM.match(line)
        starts_item = match is not None and match.group(1) == indent
        if starts_item and seen_item:
            items.append([line])
        elif items:
            items[-1].append(line)
        else:
            items.append([line])
        seen_item = seen_item or starts_item
    return ["\n".join(item) for item in items]


# --- experiment D12 (a): long command outputs cut by lines -----------------------------------

def _split_code_unit(unit: str, budget: int) -> list[str]:
    """Cut the longest non-manifest code block of an oversize unit into fenced pieces.

    Each piece reopens the block with the same opening line and closes it, so every part is
    valid Markdown. What comes before the block (an introduction, the command) stays with the
    first piece when it is short; what comes after is handled again on its own.
    """
    if len(unit) <= budget:
        return [unit]
    lines = unit.split("\n")
    span = _longest_splittable_fence(lines)
    if span is None:
        return [unit]
    start, end = span
    prefix = "\n".join(lines[:start]).strip("\n")
    rest = "\n".join(lines[end + 1:]).strip("\n")
    keep_prefix = bool(prefix) and len(prefix) <= budget // 2
    units: list[str] = []
    if prefix and not keep_prefix:
        units += _split_code_unit(prefix, budget)
    first_room = budget - len(prefix) - 1 if keep_prefix else budget
    pieces = _line_pieces(lines[start], lines[end], lines[start + 1:end], first_room, budget)
    if keep_prefix:
        pieces[0] = f"{prefix}\n{pieces[0]}"
    units += pieces
    if rest:
        units += _split_code_unit(rest, budget)
    return units


def _longest_splittable_fence(lines: list[str]) -> tuple[int, int] | None:
    """(opening line, closing line) of the longest closed code block that isn't a manifest."""
    best: tuple[int, int] | None = None
    best_size = 0
    opening: int | None = None
    for index, line in enumerate(lines):
        if opening is None:
            if _FENCE_OPEN.match(line):
                opening = index
        elif _closes(line, _FENCE_OPEN.match(lines[opening]).group(1)):
            size = len("\n".join(lines[opening:index + 1]))
            if _language(lines[opening]) not in MANIFEST_LANGUAGES and size > best_size:
                best, best_size = (opening, index), size
            opening = None
    return best


def _language(opening_line: str) -> str:
    info = opening_line.strip().lstrip("`~").strip()
    return info.split()[0].lower() if info else ""


def _line_pieces(opening: str, closing: str, body: list[str], first_room: int, budget: int) -> list[str]:
    """The body lines packed into fenced pieces; a single line longer than the room stays whole."""

    def size(candidate: list[str]) -> int:
        return len(opening) + len(closing) + len("\n".join(candidate)) + 2

    pieces: list[list[str]] = []
    current: list[str] = []
    room = first_room
    for line in body:
        if current and size([*current, line]) > room:
            pieces.append(current)
            current, room = [], budget
        current.append(line)
    pieces.append(current)
    return ["\n".join([opening, *piece, closing]) for piece in pieces]


def _blocks(body: str) -> list[str]:
    """Split on blank lines outside code fences (a code block may contain blank lines)."""
    blocks: list[str] = []
    current: list[str] = []
    fence: str | None = None
    for line in body.split("\n"):
        if fence is None and not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
            continue
        current.append(line)
        if fence is None:
            if (opening := _FENCE_OPEN.match(line)) is not None:
                fence = opening.group(1)
        elif _closes(line, fence):
            fence = None
    if current:
        blocks.append("\n".join(current))
    return blocks


def _closes(line: str, fence: str) -> bool:
    stripped = line.strip()
    return stripped.startswith(fence) and set(stripped) == {fence[0]}


def _starts_with_fence(block: str) -> bool:
    return _FENCE_OPEN.match(block) is not None


def _has_fence(block: str) -> bool:
    return any(_FENCE_OPEN.match(line) for line in block.split("\n"))


def _introduces_code(block: str) -> bool:
    last_line = block.rstrip().split("\n")[-1].strip()
    return last_line.endswith(":") or _EXAMPLE_LINE.match(last_line) is not None
