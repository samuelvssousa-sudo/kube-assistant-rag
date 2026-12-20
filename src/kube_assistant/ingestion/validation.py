"""Build checks (step 4.4): what must hold before the knowledge base is written.

``validate`` runs every check of ``BUILD_CHECKS`` and returns every problem they find (an empty
list means the build may be written), so one run shows all of them. Each check has a name and a
description, and the ingestion report lists them from the same tuple. What the use-case checks
require and which documents hold labels come from config/ingestion-checks.yaml.

**Labels** follow docs/03-evaluation.md §3: `<page-slug>#<section-anchor>`, where the anchor is a
heading anchor (or `_overview`). A legacy `<a id>` anchor is not a label. A chunk ID written as an
example (`pod-lifecycle:restart-policy:0`) must be an existing chunk ID: its anchor existing is not
enough, the part number may be past the last part, or the section may be merged into a chunk whose
ID starts with another anchor.

In a YAML document (a golden set), a list item written as a label must name a known page too: in
prose `other#x` may be anything, in a list of labels it is a typo that would count as a miss.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from kube_assistant.ingestion.chunker import ChunkingSettings, chunk_body, is_code_kept_whole
from kube_assistant.ingestion.parser import ParsedPage
from kube_assistant.schemas.chunk import VERSION_PATTERN, Chunk
from kube_assistant.yaml_files import load_yaml_model

# --- configuration -----------------------------------------------------------------------------

class FeatureStateCheck(BaseModel):
    """Every chunk of ``page`` (or of its ``section``) must carry a state for ``gate``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page: str
    section: str | None = None
    gate: str


class MinVersionCheck(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    page: str
    version: str = Field(pattern=VERSION_PATTERN)


class IngestionChecks(BaseModel):
    """config/ingestion-checks.yaml."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    label_documents: list[str] = Field(min_length=1)       # globs, relative to the project root
    feature_states: list[FeatureStateCheck] = Field(default_factory=list)
    min_versions: list[MinVersionCheck] = Field(default_factory=list)


def load_ingestion_checks(path: Path) -> IngestionChecks:
    return load_yaml_model(path, IngestionChecks)


def read_label_documents(root: Path, checks: IngestionChecks) -> dict[str, str]:
    """The documents to scan for labels, by path relative to ``root``, in a stable order."""
    paths = sorted({path for pattern in checks.label_documents for path in root.glob(pattern) if path.is_file()})
    return {path.relative_to(root).as_posix(): path.read_text(encoding="utf-8") for path in paths}


# --- labels in documents -----------------------------------------------------------------------

@dataclass(frozen=True)
class Label:
    where: str          # document:line
    text: str           # as written: `page#anchor` or `page:anchor:n`
    page: str
    anchor: str
    kind: Literal["label", "chunk_id"]


def find_labels(document: str, text: str, slugs: set[str]) -> list[Label]:
    """`page#anchor` labels and `page:anchor:n` chunk IDs of known pages, in reading order.

    Only a page slug that starts a word counts: `…/service/#x` (a URL) and `other-page#x` don't.
    """
    names = "|".join(re.escape(slug) for slug in sorted(slugs, key=len, reverse=True))
    pattern = re.compile(
        rf"(?<![\w/.#:-])(?P<page>{names})"
        rf"(?:#(?P<label>[A-Za-z0-9_-]+)|:(?P<chunk>[A-Za-z0-9_-]+):\d+\b)"
    )
    labels = []
    for number, line in enumerate(text.split("\n"), start=1):
        for match in pattern.finditer(line):
            kind = "label" if match.group("label") else "chunk_id"
            anchor = match.group("label") or match.group("chunk")
            labels.append(Label(f"{document}:{number}", match.group(0), match.group("page"), anchor, kind))
    return labels


def document_labels(documents: Mapping[str, str], slugs: set[str]) -> list[Label]:
    return [label for name, text in documents.items() for label in find_labels(name, text, slugs)]


_LABEL_ITEM = re.compile(r"^\s*-\s+(?P<page>[A-Za-z0-9-]+)#(?P<anchor>\S+)\s*$")


def labels_of_unknown_pages(documents: Mapping[str, str], slugs: set[str]) -> list[str]:
    """`where: label` of every label item of a YAML document whose page doesn't exist."""
    return [
        f"{name}:{number}: {match['page']}#{match['anchor']}"
        for name, text in documents.items() if name.endswith((".yaml", ".yml"))
        for number, line in enumerate(text.splitlines(), start=1)
        if (match := _LABEL_ITEM.match(line)) and match["page"] not in slugs
    ]


# --- validation --------------------------------------------------------------------------------

@dataclass(frozen=True)
class BuildInput:
    """What every check reads: the build's result, its settings and the documents with labels."""

    pages: list[ParsedPage]
    chunks: list[Chunk]
    settings: ChunkingSettings
    checks: IngestionChecks
    documents: Mapping[str, str]

    @cached_property
    def by_page(self) -> dict[str, list[Chunk]]:
        grouped: dict[str, list[Chunk]] = defaultdict(list)
        for chunk in self.chunks:
            grouped[chunk.page_slug].append(chunk)
        return grouped

    @cached_property
    def slugs(self) -> set[str]:
        return {page.slug for page in self.pages}


@dataclass(frozen=True)
class Check:
    """One build check: a name, what it guarantees, and the function that finds its problems."""

    name: str
    description: str
    run: Callable[[BuildInput], Iterable[str]]


def validate(
    pages: list[ParsedPage],
    chunks: list[Chunk],
    settings: ChunkingSettings,
    checks: IngestionChecks,
    documents: Mapping[str, str],
) -> list[str]:
    """Every problem of the build, check by check (BUILD_CHECKS); empty when it may be written."""
    build = BuildInput(pages, chunks, settings, checks, documents)
    return [problem for check in BUILD_CHECKS for problem in check.run(build)]


def _pages_have_chunks(build: BuildInput) -> Iterable[str]:
    for page in build.pages:
        if not build.by_page.get(page.slug):
            yield f"{page.slug}: no chunks"


def _unique_ids(build: BuildInput) -> Iterable[str]:
    seen: set[str] = set()
    for chunk in build.chunks:
        if chunk.chunk_id in seen:
            yield f"duplicate chunk_id {chunk.chunk_id}"
        seen.add(chunk.chunk_id)


def _no_empty_chunk(build: BuildInput) -> Iterable[str]:
    for chunk in build.chunks:
        if not chunk_body(chunk.text).strip():
            yield f"{chunk.chunk_id}: no text after the context header"


def _max_size(build: BuildInput) -> Iterable[str]:
    # D12 (b): over max_chars only as one unit the chunker never cuts, holding code.
    limit = build.settings.max_chars
    for chunk in build.chunks:
        if len(chunk.text) > limit and not is_code_kept_whole(chunk.text, build.settings):
            yield f"{chunk.chunk_id}: {len(chunk.text)} characters, over max_chars ({limit}) without a code block that explains it"


def _sections_covered(build: BuildInput) -> Iterable[str]:
    """Each section with text is in one chunk, or in the parts of one split (same anchors)."""
    for page in build.pages:
        groups: dict[str, set[tuple[str, ...]]] = defaultdict(set)
        for chunk in build.by_page.get(page.slug, []):
            for anchor in chunk.section_anchors:
                groups[anchor].add(tuple(chunk.section_anchors))
        for section in page.sections:
            if not section.text:
                continue
            if not groups.get(section.anchor):
                yield f"{page.slug}#{section.anchor}: in no chunk"
            elif len(groups[section.anchor]) > 1:
                yield f"{page.slug}#{section.anchor}: in more than one chunk"


def _feature_states(build: BuildInput) -> Iterable[str]:
    for check in build.checks.feature_states:
        targets = [
            chunk for chunk in build.by_page.get(check.page, [])
            if check.section is None or check.section in chunk.section_anchors
        ]
        if not targets:
            yield f"{check.page}#{check.section or '*'}: no chunk to check for gate {check.gate}"
        for chunk in targets:
            if not any(state.gate == check.gate for state in chunk.feature_states):
                yield f"{chunk.chunk_id}: no feature state for gate {check.gate}"


def _min_versions(build: BuildInput) -> Iterable[str]:
    by_slug = {page.slug: page for page in build.pages}
    for check in build.checks.min_versions:
        page = by_slug.get(check.page)
        if page is None:
            yield f"{check.page}: page not in the knowledge base"
        elif page.min_version != check.version:
            yield f"{check.page}: min_version is {page.min_version}, expected {check.version}"


def _labels_exist(build: BuildInput) -> Iterable[str]:
    labels = document_labels(build.documents, build.slugs)
    if not labels:
        where = ", ".join(build.documents) or "the label documents"
        yield f"no page#section label found in {where}: nothing was checked"
    for item in labels_of_unknown_pages(build.documents, build.slugs):
        yield f"{item}: no such page"
    anchors = {(chunk.page_slug, anchor) for chunk in build.chunks for anchor in chunk.section_anchors}
    chunk_ids = {chunk.chunk_id for chunk in build.chunks}
    for label in labels:
        if label.kind == "chunk_id":
            if label.text not in chunk_ids:
                yield f"{label.where}: {label.text}: no such chunk"
        elif (label.page, label.anchor) not in anchors:
            yield f"{label.where}: {label.text}: no such section in the chunks"


# The checks of `build`, in the order they run. The ingestion report lists them from here: a check
# added to this list is run and reported; one not in it is neither.
BUILD_CHECKS: tuple[Check, ...] = (
    Check("pages-have-chunks", "Every page of the knowledge base has chunks.", _pages_have_chunks),
    Check("unique-chunk-ids", "Chunk IDs are unique.", _unique_ids),
    Check("no-empty-chunk", "Every chunk has text after its context header.", _no_empty_chunk),
    Check(
        "max-size",
        "No chunk is over max_chars, except a code block kept whole with what is glued to it (D12 b).",
        _max_size,
    ),
    Check(
        "sections-covered",
        "Every section with text is in exactly one chunk, or in the parts of one split.",
        _sections_covered,
    ),
    Check(
        "feature-states",
        "The feature states required in config/ingestion-checks.yaml are on their chunks (UC5).",
        _feature_states,
    ),
    Check(
        "min-versions",
        "The minimum versions required in config/ingestion-checks.yaml are on their pages (UC5).",
        _min_versions,
    ),
    Check(
        "labels",
        "Every page#section label and chunk ID written in the label documents exists (evaluation §3).",
        _labels_exist,
    ),
)
