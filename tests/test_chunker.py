"""Chunker (step 4.3): parsed sections → chunks with header, deterministic ID, URL and versions.

The tests use a small ``ChunkingSettings`` so the texts stay readable; the real values are in
config/chunking.yaml. Real-page tests run only when the snapshot has been fetched.
"""

import hashlib
import re
from pathlib import Path

import pytest
from pydantic import ValidationError

from kube_assistant.ingestion.chunker import (
    ChunkingSettings,
    chunk_body,
    chunk_page,
    chunk_pages,
    load_chunking_settings,
    oversize_chunks,
    render_chunks,
    undersize_chunks,
)
from kube_assistant.ingestion.parser import ParsedPage, parse_page
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import PageSource, load_knowledge_base_source
from kube_assistant.schemas.chunk import Chunk

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ingestion"
SITE = SiteData.from_directory(FIXTURES / "site")
SETTINGS = ChunkingSettings(max_chars=400, min_chars=60, overlap_chars=100)
URL = "https://kubernetes.io/docs/tasks/demo/page/"

SHORT = "A short sentence."                                                          # < min_chars
NORMAL = "A paragraph long enough to stand on its own as a chunk of the knowledge base."  # >= min_chars


def _page(body: str, front_matter: str = "") -> ParsedPage:
    text = f"---\ntitle: Page\n{front_matter}---\n\n{body}"
    return parse_page(PageSource(path="content/en/docs/tasks/demo/page.md"), text, SITE)


def _chunks(body: str, front_matter: str = "", settings: ChunkingSettings = SETTINGS) -> list[Chunk]:
    return chunk_page(_page(body, front_matter), settings)


def _anchors(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [tuple(chunk.section_anchors) for chunk in chunks]


def _fences_balanced(text: str) -> bool:
    open_fence = None
    for line in text.split("\n"):
        stripped = line.strip()
        if open_fence is None and (match := re.match(r"(`{3,}|~{3,})", stripped)):
            open_fence = match.group(1)
        elif open_fence and stripped.startswith(open_fence) and set(stripped) == {open_fence[0]}:
            open_fence = None
    return open_fence is None


# --- one section, one chunk --------------------------------------------------------------------

def test_a_small_page_section_becomes_one_chunk() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## Restart policy {{#restart-policy}}\n\n{NORMAL}\n")
    assert len(chunks) == 2
    chunk = chunks[1]
    assert chunk.chunk_id == "page:restart-policy:0"
    assert chunk.page_slug == "page"
    assert chunk.url == f"{URL}#restart-policy"
    assert chunk.section_anchors == ["restart-policy"]
    assert chunk.text == f"Page › Restart policy\n\n{NORMAL}"


def test_the_overview_chunk_has_no_fragment() -> None:
    chunk = _chunks(f"{NORMAL}\n")[0]
    assert (chunk.chunk_id, chunk.url, chunk.section_anchors) == ("page:_overview:0", URL, ["_overview"])
    assert chunk.text == f"Page\n\n{NORMAL}"


def test_the_context_header_is_the_full_path_of_titles() -> None:
    chunks = _chunks(f"## Pods\n\n{NORMAL}\n\n### Container restart policy\n\n{NORMAL}\n")
    assert chunks[1].text.split("\n")[0] == "Page › Pods › Container restart policy"


# --- large sections ----------------------------------------------------------------------------

def _paragraph(number: int) -> str:
    return f"Paragraph {number} explains one more detail of the feature in a sentence or two of text."


def test_a_large_section_is_split_by_paragraph_with_a_small_overlap() -> None:
    paragraphs = [_paragraph(n) for n in range(1, 10)]
    chunks = _chunks("## Big\n\n" + "\n\n".join(paragraphs) + "\n")
    big = [c for c in chunks if c.section_anchors == ["big"]]
    assert [c.chunk_id for c in big] == [f"page:big:{n}" for n in range(len(big))]
    assert len(big) >= 3
    for chunk in big:
        assert len(chunk.text) <= SETTINGS.max_chars
        assert chunk.text.startswith("Page › Big\n\n")
        assert chunk.url == f"{URL}#big"
    for before, after in zip(big, big[1:]):           # the last paragraph is repeated, once
        last = before.text.split("\n\n")[-1]
        assert after.text.split("\n\n")[1] == last
    bodies = "\n\n".join(c.text.split("\n\n", 1)[1] for c in big)
    assert all(p in bodies for p in paragraphs)       # nothing is lost


def test_no_chunk_cuts_a_code_block() -> None:
    code = "```yaml\n" + "\n".join(f"key{n}: value number {n}" for n in range(8)) + "\n\nafter: blank line\n```"
    body = "## Big\n\n" + "\n\n".join([_paragraph(1), _paragraph(2), code, _paragraph(3), code, _paragraph(4)])
    for chunk in _chunks(body + "\n"):
        assert _fences_balanced(chunk.text), chunk.text
    assert sum(c.text.count(code) for c in _chunks(body + "\n")) == 2   # each block whole, never repeated


def test_a_code_block_larger_than_the_limit_stays_whole() -> None:
    code = "```yaml\n" + "\n".join(f"key{n}: value number {n}" for n in range(40)) + "\n```"
    chunks = _chunks(f"## Big\n\n{_paragraph(1)}\n\n{code}\n\n{_paragraph(2)}\n")
    holding = [c for c in chunks if code in c.text]
    assert len(holding) == 1 and len(holding[0].text) > SETTINGS.max_chars
    assert all(_fences_balanced(c.text) for c in chunks)


def test_a_long_list_is_split_between_items_never_inside_one() -> None:
    items = [f"- Item {n} says one thing about the feature,\n  on two lines of the source." for n in range(12)]
    chunks = _chunks("## Big\n\nThe rules:\n" + "\n".join(items) + "\n")
    big = [c for c in chunks if c.section_anchors == ["big"]]
    assert len(big) >= 2
    assert all(len(c.text) <= SETTINGS.max_chars for c in big)
    for item in items:                                  # every item whole in some chunk
        assert any(item in c.text for c in big)


def test_a_split_never_ends_with_a_tiny_part_when_it_can_balance() -> None:
    # Greedy packing would leave "The end." alone: parts are balanced instead.
    # Three paragraphs of 127 characters fill a part (397 of 400): "The end." would be alone.
    long_paragraphs = [(f"Paragraph {n} is long enough not to be repeated as overlap; " * 3)[:126] + "." for n in range(6)]
    assert all(len(p) > SETTINGS.overlap_chars for p in long_paragraphs)
    chunks = _chunks("## Big\n\n" + "\n\n".join([*long_paragraphs, "The end."]) + "\n")
    big = [c for c in chunks if c.section_anchors == ["big"]]
    assert len(big) == 3
    assert all(len(c.text.split("\n\n", 1)[1]) >= SETTINGS.min_chars for c in big)
    assert big[-1].text.endswith("The end.")


def test_an_introduction_ending_in_a_colon_stays_with_its_code_block() -> None:
    code = "```yaml\n" + "\n".join(f"key{n}: value number {n}" for n in range(8)) + "\n```"
    body = "\n\n".join([_paragraph(1), _paragraph(2), _paragraph(3), "Here is the manifest:", code])
    chunks = _chunks(f"## Big\n\n{body}\n")
    holding = next(c for c in chunks if code in c.text)
    assert f"Here is the manifest:\n\n{code}" in holding.text


def test_an_inlined_example_stays_with_its_path_line() -> None:
    body = "\n\n".join([_paragraph(1), _paragraph(2), _paragraph(3), '{{% code_sample file="pods/probe/exec-liveness.yaml" %}}'])
    chunks = _chunks(f"## Big\n\n{body}\n")
    holding = next(c for c in chunks if "```yaml" in c.text)
    assert "Example file: `pods/probe/exec-liveness.yaml`\n\n```yaml" in holding.text


# --- long code blocks: measured by default (D12 b), split only in the experiment (D12 a) -------

SPLIT_CODE = SETTINGS.model_copy(update={"split_long_code_blocks": True})
OUTPUT_LINES = [f"  Normal  Event{n:02d}  {n}s  kubelet  Container image pulled, step {n}" for n in range(20)]
LONG_OUTPUT = "```none\n" + "\n".join(OUTPUT_LINES) + "\n```"
LONG_MANIFEST = "```yaml\n" + "\n".join(f"key{n}: value number {n}" for n in range(40)) + "\n```"


def _code_parts(chunks: list[Chunk]) -> list[Chunk]:
    return [c for c in chunks if "```" in c.text]


def test_by_default_a_long_command_output_stays_whole_and_is_counted() -> None:
    chunks = _chunks(f"## Events\n\n{_paragraph(1)}\n\n{LONG_OUTPUT}\n")
    assert sum(LONG_OUTPUT in c.text for c in chunks) == 1
    assert oversize_chunks(chunks, SETTINGS) == [c.chunk_id for c in chunks if LONG_OUTPUT in c.text]


def test_the_experiment_splits_a_long_output_by_lines_reopening_the_block() -> None:
    chunks = _chunks(f"## Events\n\n{_paragraph(1)}\n\n{LONG_OUTPUT}\n", settings=SPLIT_CODE)
    parts = _code_parts(chunks)
    assert len(parts) >= 3
    for chunk in parts:
        assert chunk.text.startswith("Page › Events\n\n")          # header repeated in every part
        assert len(chunk.text) <= SETTINGS.max_chars
        assert _fences_balanced(chunk.text) and "```none\n" in chunk.text
    seen = [line for c in parts for line in c.text.split("\n") if line.startswith("  Normal")]
    assert seen == OUTPUT_LINES                                       # every line once, in order
    assert oversize_chunks(chunks, SPLIT_CODE) == []


def test_the_experiment_keeps_manifests_whole() -> None:
    chunks = _chunks(f"## Manifest\n\n{LONG_MANIFEST}\n", settings=SPLIT_CODE)
    assert sum(LONG_MANIFEST in c.text for c in chunks) == 1


def test_the_experiment_keeps_the_introduction_and_the_command_with_the_first_lines() -> None:
    command = "```shell\nkubectl describe pod web\n```"
    body = f"## Events\n\nThe output looks like this:\n\n{command}\n{LONG_OUTPUT}\n"
    first = _code_parts(_chunks(body, settings=SPLIT_CODE))[0]
    assert f"The output looks like this:\n\n{command}\n```none\n{OUTPUT_LINES[0]}" in first.text


def test_the_experiment_is_deterministic_and_off_by_default() -> None:
    assert ChunkingSettings(max_chars=400, min_chars=60, overlap_chars=100).split_long_code_blocks is False
    body = f"## Events\n\n{LONG_OUTPUT}\n"
    assert render_chunks(_chunks(body, settings=SPLIT_CODE)) == render_chunks(_chunks(body, settings=SPLIT_CODE))


def test_the_experiment_settings_differ_only_by_the_flag() -> None:
    default = load_chunking_settings(REPO_ROOT / "config" / "chunking.yaml")
    experiment = load_chunking_settings(REPO_ROOT / "config" / "experiments" / "chunking-split-long-code.yaml")
    assert default.split_long_code_blocks is False and experiment.split_long_code_blocks is True
    assert experiment.model_copy(update={"split_long_code_blocks": False}) == default


# --- small and empty sections ------------------------------------------------------------------

def test_an_empty_section_makes_no_chunk_and_titles_its_children() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## What's next\n\n### For app developers\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview",), ("for-app-developers",)]
    assert chunks[1].text.startswith("Page › What's next › For app developers\n\n")


def test_a_small_section_merges_forward_with_its_first_child() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## Probes\n\n{SHORT}\n\n### Liveness\n\n{NORMAL}\n\n### Readiness\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview",), ("probes", "liveness"), ("readiness",)]
    merged = chunks[1]
    assert merged.chunk_id == "page:probes:0"
    assert merged.url == f"{URL}#probes"                        # the first section of the chunk
    assert merged.text == f"Page › Probes\n\n{SHORT}\n\n### Liveness\n\n{NORMAL}"


def test_a_small_overview_merges_with_the_first_top_level_section() -> None:
    chunks = _chunks(f"{SHORT}\n\n## First\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview", "first")]
    assert chunks[0].url == URL


def test_a_small_leaf_merges_forward_with_the_next_sibling() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{SHORT}\n\n## B\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview",), ("a", "b")]
    assert chunks[1].text == f"Page › A\n\n{SHORT}\n\n## B\n\n{NORMAL}"


def test_the_last_small_leaf_merges_backward_with_the_previous_sibling() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{NORMAL}\n\n## B\n\n{SHORT}\n")
    assert _anchors(chunks) == [("_overview",), ("a", "b")]
    assert chunks[1].chunk_id == "page:a:0"


def test_small_merges_chain_while_still_small() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## P\n\n{SHORT}\n\n### C1\n\n{SHORT}\n\n### C2\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview",), ("p", "c1", "c2")]


def test_a_merge_never_crosses_a_higher_heading() -> None:
    # C is the last child of A and its previous section is not a sibling: it stays alone.
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{NORMAL}\n\n### C\n\n{SHORT}\n\n## B\n\n{NORMAL}\n")
    assert _anchors(chunks) == [("_overview",), ("a",), ("c",), ("b",)]


def test_a_merge_never_crosses_an_empty_heading() -> None:
    # Without the empty section, C would look like a child of A: they are not adjacent.
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{SHORT}\n\n## Empty\n\n### C\n\n{NORMAL}\n")
    assert ("a",) in _anchors(chunks) and ("c",) in _anchors(chunks)


def test_a_merge_never_exceeds_the_maximum_size() -> None:
    big = "\n\n".join(_paragraph(n) for n in range(1, 6))         # B alone is already split
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{SHORT}\n\n## B\n\n{big}\n")
    assert ("a",) in _anchors(chunks)
    assert all(len(c.text) <= SETTINGS.max_chars for c in chunks)


def test_pages_are_never_merged() -> None:
    first = _page(f"{NORMAL}\n\n## Last\n\n{SHORT}\n")
    second = parse_page(PageSource(path="content/en/docs/tasks/demo/other.md"), f"---\ntitle: Other\n---\n\n{SHORT}\n", SITE)
    chunks = chunk_pages([first, second], SETTINGS)
    # "Last" is small, but its neighbours are its parent and another page: it stays alone.
    assert [(c.page_slug, tuple(c.section_anchors)) for c in chunks] == [
        ("page", ("_overview",)), ("page", ("last",)), ("other", ("_overview",))
    ]


# --- versions ----------------------------------------------------------------------------------

def test_min_version_applies_to_every_chunk_of_the_page() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{NORMAL}\n", front_matter="min-kubernetes-server-version: 1.30\n")
    assert [c.min_version for c in chunks] == ["1.30", "1.30"]
    assert all(c.min_version is None for c in _chunks(f"{NORMAL}\n"))


def test_feature_states_follow_d8_and_merges_take_the_union() -> None:
    body = (
        f'{{{{< feature-state feature_gate_name="PodLevelResources" >}}}}\n\n{NORMAL}\n\n'
        f"## A\n\n{SHORT}\n\n"
        f'## B\n\n{{{{< feature-state for_k8s_version="v1.29" state="beta" >}}}}\n\n{NORMAL}\n\n'
        f"## C\n\n{NORMAL}\n"
    )
    chunks = _chunks(body)
    assert _anchors(chunks) == [("_overview",), ("a", "b"), ("c",)]
    states = [[(s.source, s.gate) for s in c.feature_states] for c in chunks]
    assert states == [
        [("gate", "PodLevelResources")],
        [("gate", "PodLevelResources"), ("inline", None)],     # A inherits, B adds its own
        [("gate", "PodLevelResources")],
    ]


def test_alternative_anchors_are_the_union_of_the_chunk_sections() -> None:
    body = f'{NORMAL}\n\n## A\n\n<a id="old-a" />\n{SHORT}\n\n## B\n\n<a id="old-b" />\n{NORMAL}\n\n## C\n\n{NORMAL}\n'
    chunks = _chunks(body)
    assert [(tuple(c.section_anchors), tuple(c.alternative_anchors)) for c in chunks] == [
        (("_overview",), ()), (("a", "b"), ("old-a", "old-b")), (("c",), ())
    ]


def test_small_is_measured_on_the_body_without_the_context_header() -> None:
    # One measure for the merge rules and the report: the header can't make a small chunk look big.
    chunks = _chunks(f"{NORMAL}\n\n## A section title long enough to pass min chars alone\n\n{SHORT}\n")
    small = chunks[-1]
    assert chunk_body(small.text) == SHORT
    assert len(small.text) >= SETTINGS.min_chars > len(chunk_body(small.text))
    assert undersize_chunks(chunks, SETTINGS) == [small.chunk_id]


# --- determinism and output --------------------------------------------------------------------

def test_ids_are_stable_between_runs() -> None:
    body = f"{SHORT}\n\n## A\n\n" + "\n\n".join(_paragraph(n) for n in range(9)) + f"\n\n## B\n\n{SHORT}\n"
    first, second = _chunks(body), _chunks(body)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    assert render_chunks(first) == render_chunks(second)
    assert len({c.chunk_id for c in first}) == len(first)


def test_rendered_file_is_one_json_object_per_line() -> None:
    chunks = _chunks(f"{NORMAL}\n\n## A\n\n{NORMAL}\n")
    rendered = render_chunks(chunks)
    assert rendered.endswith("\n") and rendered.count("\n") == len(chunks)
    assert [Chunk.model_validate_json(line) for line in rendered.splitlines()] == chunks


# --- settings and schema -----------------------------------------------------------------------

def test_the_committed_settings_load() -> None:
    settings = load_chunking_settings(REPO_ROOT / "config" / "chunking.yaml")
    assert settings.min_chars < settings.max_chars


@pytest.mark.parametrize(
    "values",
    [
        {"max_chars": 100, "min_chars": 100, "overlap_chars": 10},     # min must be below max
        {"max_chars": 100, "min_chars": 10, "overlap_chars": 100},     # overlap must be below max
        {"max_chars": 0, "min_chars": 0, "overlap_chars": 0},
        {"max_chars": 100, "min_chars": 10, "overlap_chars": 10, "extra": 1},
    ],
)
def test_invalid_settings_are_refused(values: dict) -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings(**values)


@pytest.mark.parametrize(
    "changes",
    [
        {"section_anchors": []},
        {"chunk_id": "page:other:0"},                 # not the first anchor
        {"url": f"{URL}#other"},                      # not the first anchor
        {"url": "https://example.com/page/#a"},
    ],
)
def test_the_chunk_schema_keeps_id_url_and_anchors_consistent(changes: dict) -> None:
    valid = {"chunk_id": "page:a:0", "page_slug": "page", "url": f"{URL}#a", "section_anchors": ["a"], "text": "x"}
    Chunk(**valid)
    with pytest.raises(ValidationError):
        Chunk(**{**valid, **changes})


# --- the 13 real pages (only when the snapshot is on disk) ------------------------------------

SNAPSHOT_FILES = REPO_ROOT / "data" / "snapshot" / "files"
needs_snapshot = pytest.mark.skipif(not SNAPSHOT_FILES.exists(), reason="snapshot not fetched")


@pytest.fixture(scope="module")
def real_pages() -> list[ParsedPage]:
    site = SiteData.from_directory(SNAPSHOT_FILES)
    source = load_knowledge_base_source(REPO_ROOT / "config" / "knowledge-base.yaml")
    return [parse_page(p, (SNAPSHOT_FILES / p.path).read_text(encoding="utf-8"), site) for p in source.pages]


@needs_snapshot
def test_real_chunks_cover_every_section_once(real_pages: list[ParsedPage]) -> None:
    settings = load_chunking_settings(REPO_ROOT / "config" / "chunking.yaml")
    chunks = chunk_pages(real_pages, settings)
    covered = {(c.page_slug, a) for c in chunks for a in c.section_anchors}
    expected = {(p.slug, s.anchor) for p in real_pages for s in p.sections if s.text}
    assert covered == expected
    for chunk in chunks:
        assert chunk.url.startswith("https://kubernetes.io/docs/") and chunk.page_slug and chunk.section_anchors
        assert _fences_balanced(chunk.text), chunk.chunk_id
    rendered = render_chunks(chunks)
    assert hashlib.sha256(rendered.encode()).digest() == hashlib.sha256(
        render_chunks(chunk_pages(real_pages, settings)).encode()
    ).digest()
