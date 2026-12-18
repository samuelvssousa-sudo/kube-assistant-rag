"""Parser (step 4.2): one Hugo Markdown page → sections with anchor, path, clean text, versions.

Each fixture in tests/fixtures/ingestion/pages exercises one thing. The real-page tests at the end
run only when the snapshot has been fetched (`python -m kube_assistant.ingestion fetch`).
"""

from pathlib import Path

import pytest
import yaml

from kube_assistant.ingestion.parser import (
    PAGE_SHORTCODES,
    ParsedPage,
    ParseError,
    feature_states_for,
    parse_page,
    slugify,
)
from kube_assistant.ingestion.shortcodes import UnknownShortcode
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import SHORTCODE_FILES, PageSource, load_knowledge_base_source
from kube_assistant.schemas.chunk import FeatureStage, FeatureState

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ingestion"
SITE = SiteData.from_directory(FIXTURES / "site")

POD_LEVEL_RESOURCES = FeatureState(
    source="gate",
    gate="PodLevelResources",
    removed=False,
    stages=(
        FeatureStage(stage="alpha", from_version="1.32", to_version="1.33", default_enabled=False),
        FeatureStage(stage="beta", from_version="1.34", to_version="1.37", default_enabled=True),
        FeatureStage(stage="stable", from_version="1.38", to_version=None, default_enabled=True),
    ),
)
INLINE_BETA = FeatureState(
    source="inline",
    gate=None,
    removed=False,
    stages=(FeatureStage(stage="beta", from_version="1.29", to_version=None, default_enabled=None),),
)
IN_PLACE_DEMO = FeatureState(
    source="gate",
    gate="InPlaceDemo",
    removed=True,
    stages=(FeatureStage(stage="alpha", from_version="1.30", to_version="1.31", default_enabled=False),),
)


def _parse(name: str) -> ParsedPage:
    page = PageSource(path=f"content/en/docs/tasks/demo/{name.replace('_', '-')}.md")
    text = (FIXTURES / "pages" / f"{name}.md").read_text(encoding="utf-8")
    return parse_page(page, text, SITE)


def _parse_text(text: str) -> ParsedPage:
    return parse_page(PageSource(path="content/en/docs/tasks/demo/inline.md"), text, SITE)


def _section(page: ParsedPage, anchor: str):
    return next(section for section in page.sections if section.anchor == anchor)


# --- front matter ------------------------------------------------------------------------------

def test_front_matter() -> None:
    page = _parse("front_matter")
    assert page.title == "Front Matter Demo"
    assert page.content_type == "task"
    assert page.description == "A page to test front matter."
    assert page.slug == "front-matter"
    assert page.url == "https://kubernetes.io/docs/tasks/demo/front-matter/"


def test_min_version_is_read_as_text() -> None:
    # YAML would read `1.30` as the float 1.3: the version must stay "1.30".
    assert _parse("front_matter").min_version == "1.30"
    assert _parse("headings").min_version is None


def test_layout_comments_are_removed_and_the_overview_is_a_section() -> None:
    page = _parse("front_matter")
    assert [(s.anchor, s.text) for s in page.sections] == [
        ("_overview", "This page has an overview."),
        ("first-section", "Body text."),
    ]
    overview = page.sections[0]
    assert (overview.title, overview.level, overview.path, overview.ancestors) == (
        "Front Matter Demo", 1, ("Front Matter Demo",), ()
    )


# --- sections and anchors ----------------------------------------------------------------------

def test_sections_anchors_levels_and_titles() -> None:
    page = _parse("headings")
    assert [(s.anchor, s.level, s.title) for s in page.sections] == [
        ("_overview", 1, "Headings Demo"),
        ("restart-policy", 2, "Container restarts"),                          # explicit ID
        ("monitoring-compute-memory-resource-usage", 3, "Monitoring compute & memory resource usage"),
        ("my-pods-are-pending-with-failedscheduling", 3, "My Pods are pending with FailedScheduling"),
        ("does-the-service-exist", 2, "Does the Service exist?"),
        ("does-the-service-exist-1", 2, "Does the Service exist?"),            # duplicate → -1
        ("deep-linked-heading", 4, "Deep linked heading"),                    # link text only
        ("what-s-next", 2, "What's next"),                                    # i18n, then slug
    ]


def test_paths_and_ancestors() -> None:
    page = _parse("headings")
    assert _section(page, "monitoring-compute-memory-resource-usage").path == (
        "Headings Demo", "Container restarts", "Monitoring compute & memory resource usage"
    )
    deep = _section(page, "deep-linked-heading")          # a level-4 heading right under a level 2
    assert deep.path == ("Headings Demo", "Does the Service exist?", "Deep linked heading")
    assert deep.ancestors == ("does-the-service-exist-1",)
    assert _section(page, "restart-policy").ancestors == ()


def test_hash_lines_inside_code_fences_are_not_headings() -> None:
    page = _parse("headings")
    assert "# this is a comment, not a heading" in _section(page, "my-pods-are-pending-with-failedscheduling").text
    assert "## still a comment inside an indented fence" in _section(page, "does-the-service-exist").text


@pytest.mark.parametrize(
    ("title", "anchor"),
    [
        ("Pod lifetime", "pod-lifetime"),
        ("Does the Service exist?", "does-the-service-exist"),
        ("Monitoring compute & memory resource usage", "monitoring-compute-memory-resource-usage"),
        ("What's next", "what-s-next"),
        ("My Pods are pending with event message `FailedScheduling`", "my-pods-are-pending-with-event-message-failedscheduling"),
        ("`type: ClusterIP`", "type-clusterip"),
        ("Edge case: A Pod fails to reach itself", "edge-case-a-pod-fails-to-reach-itself"),
        ("HTTP/2 cleartext (h2c)", "http-2-cleartext-h2c"),
    ],
)
def test_slugify_follows_hugo_blackfriday(title: str, anchor: str) -> None:
    assert slugify(title) == anchor


def test_an_explicit_overview_anchor_is_refused() -> None:
    with pytest.raises(ParseError, match="_overview"):
        _parse_text("---\ntitle: X\n---\n\n## Intro {#_overview}\n\nText.\n")


# --- feature states ----------------------------------------------------------------------------

def test_feature_states_are_attached_where_they_are_declared() -> None:
    page = _parse("feature_state")
    assert _section(page, "_overview").feature_states == (POD_LEVEL_RESOURCES,)
    assert _section(page, "resizing").feature_states == (INLINE_BETA,)      # mid-section, after text
    assert _section(page, "in-place").feature_states == (IN_PLACE_DEMO,)     # written across lines
    assert _section(page, "unrelated").feature_states == ()


def test_feature_state_shortcodes_leave_no_text() -> None:
    page = _parse("feature_state")
    assert _section(page, "_overview").text == "Overview text."
    assert _section(page, "resizing").text == "Some text first.\n\nMore text."


def test_feature_state_scope_d8() -> None:
    # The overview's state covers the whole page; a section's covers its subsections; the nearest
    # declaration of a gate wins.
    page = _parse("feature_state")
    assert feature_states_for(page, _section(page, "unrelated")) == (POD_LEVEL_RESOURCES,)
    assert feature_states_for(page, _section(page, "in-place")) == (POD_LEVEL_RESOURCES, INLINE_BETA, IN_PLACE_DEMO)
    assert feature_states_for(page, _section(page, "also-in-place")) == (INLINE_BETA, POD_LEVEL_RESOURCES)
    assert feature_states_for(page, _section(page, "_overview")) == (POD_LEVEL_RESOURCES,)


def test_unquoted_gate_versions_stay_text() -> None:
    assert IN_PLACE_DEMO.stages[0].from_version == "1.30"     # the fixture writes it unquoted
    assert _section(_parse("feature_state"), "in-place").feature_states[0].stages[0].from_version == "1.30"


# --- content shortcodes ------------------------------------------------------------------------

def test_notes_keep_their_content_marked_as_notes() -> None:
    page = _parse("notes")
    assert _section(page, "callouts").text == (
        "> **Note:** Pods are **ephemeral**.\n"
        ">\n"
        "> A second paragraph.\n"
        "\n"
        "> **Caution:** Deleting a namespace deletes everything in it.\n"
        "\n"
        "> **Warning:** This is a warning.\n"
        "\n"
        "> **Note:** An alert with a title."
    )


def test_tabs_keep_each_tab_name() -> None:
    page = _parse("notes")
    assert _section(page, "tabs").text == "**Tab: AWS**\n\nUse an NLB.\n\n**Tab: GCP**\n\nUse an internal LB."


def test_tooltips_become_their_visible_text() -> None:
    page = _parse("tooltip")
    assert _section(page, "terms").text == "If a Node dies, its Pods move.\nA StatefulSet keeps identity."


def test_glossary_definition_is_expanded_with_its_prepend() -> None:
    page = _parse("tooltip")
    assert _section(page, "_overview").text == (
        "In Kubernetes, a Service is a method for exposing a network application that is running as one or more\n"
        "Pods in your cluster."
    )


def _example_block(path: str) -> str:
    yaml_text = (FIXTURES / "site" / "content" / "en" / "examples" / path).read_text(encoding="utf-8")
    return f"Example file: `{path}`\n\n```yaml\n{yaml_text.rstrip()}\n```"


def test_examples_are_inlined_as_code_blocks_and_recorded() -> None:
    # D11: the steps of a task page are about its manifest ("you can see in the configuration file").
    section = _section(_parse("example"), "define-a-probe")
    assert section.text == (
        "Here is the manifest:\n\n"
        f"{_example_block('pods/probe/exec-liveness.yaml')}\n\n"
        "Apply it.\n\n"
        f"{_example_block('pods/resource/memory-request-limit.yaml')}"
    )
    assert section.examples == ("pods/probe/exec-liveness.yaml", "pods/resource/memory-request-limit.yaml")


def test_an_inlined_example_is_never_read_as_headings_or_comments() -> None:
    page = _parse("example")
    assert [s.anchor for s in page.sections] == ["_overview", "define-a-probe"]
    assert "# a comment, not a heading" in _section(page, "define-a-probe").text


def test_an_example_containing_a_fence_gets_a_longer_fence() -> None:
    files = {
        "hugo.toml": '[params]\nversion = "v1.38"\nlatest = "v1.38"\n',
        "content/en/examples/odd.yaml": "data:\n  readme: |\n    ```sh\n    ls\n    ```\n",
    }
    page = parse_page(
        PageSource(path="content/en/docs/tasks/demo/inline.md"),
        '---\ntitle: X\n---\n\n{{% code_sample file="odd.yaml" %}}\n',
        SiteData(files),
    )
    assert page.sections[0].text.split("\n")[2] == "````yaml"
    assert page.sections[0].text.endswith("\n````")


def test_a_missing_example_file_fails() -> None:
    with pytest.raises(ParseError, match="not in the snapshot"):
        _parse_text('---\ntitle: X\n---\n\n{{% code_sample file="pods/nope.yaml" %}}\n')


def test_site_values_includes_and_comments() -> None:
    page = _parse("site_values")
    assert _section(page, "_overview").text == "Intro."                       # editorial comment gone
    prerequisites = _section(page, "before-you-begin")
    assert prerequisites.title == "Before you begin"
    assert prerequisites.text == (
        "You need to have a Kubernetes cluster. Your Kubernetes server must be at or later than version 1.34.\n\n"
        "To check the version, enter `kubectl version`."
    )
    assert _section(page, "versions").text == (
        "In Kubernetes 1.38, latest is v1.38.\n"
        "See PodStatus in the v1.38 reference.\n"
        "Read the Deployment to understand the API.\n\n"
        "Figure 1. A Pod with a sidecar.\n\n"
        "```html\n<!-- a comment inside a code block stays -->\n```"
    )


def test_version_check_without_a_minimum_only_says_how_to_check() -> None:
    page = _parse_text("---\ntitle: X\n---\n\n{{< version-check >}}\n")
    assert page.sections[0].text == "To check the version, enter `kubectl version`."


# --- links and legacy anchors -----------------------------------------------------------------

def test_links_keep_only_their_text() -> None:
    # Link targets were ~5% of the base: BM25 noise ("docs", "concepts") and relative paths
    # the model could copy. Code is literal: it keeps its brackets.
    assert _section(_parse("links"), "links").text == (
        "A Pod runs on a node.\n"
        "See the restart\npolicy and `.spec.restartPolicy`.\n"
        "Logos: Kubernetes logo.\n"
        "The regex `[a-z]([a-z0-9])` is code, and so is `[text](not-a-link)`.\n\n"
        "```markdown\nA [link in a code block](/docs/stays/) as written.\n```"
    )


def test_legacy_html_anchors_are_removed_and_kept_as_alternative_anchors() -> None:
    page = _parse("legacy_anchors")
    dns, vip = _section(page, "dns"), _section(page, "virtual-ip-addressing-mechanism")
    assert dns.text == "DNS text."
    # Tags right before a heading land the browser on that heading: they belong to the next section.
    assert dns.alternative_anchors == ()
    assert vip.alternative_anchors == ("proxy-modes", "proxy-mode-iptables", "ips-and-vips")
    assert vip.text == (
        "The text this old anchor points to.\n\n```html\n<a id=\"not-an-anchor-in-code\" />\n```"
    )


def test_a_legacy_anchor_in_the_middle_of_a_section_stays_there() -> None:
    page = _parse_text('---\ntitle: X\n---\n\n## A\n\nOne.\n<a id="old-a" />\nTwo.\n\n## B\n\nThree.\n')
    assert _section(page, "a").alternative_anchors == ("old-a",)
    assert _section(page, "a").text == "One.\nTwo."


@pytest.mark.parametrize(
    "body",
    [
        '## A\n\n<a id="a" />\nText.\n',            # same as a heading anchor: a duplicate ID
        '<a id="_overview" />\nText.\n',              # the reserved overview anchor
        '## A\n\n<a id="x" />\n\n## B\n\n<a id="x" />\nText.\n',
    ],
)
def test_conflicting_legacy_anchors_fail(body: str) -> None:
    with pytest.raises(ParseError, match="anchor"):
        _parse_text(f"---\ntitle: X\n---\n\n{body}")


# --- the safety principle: never skip what isn't understood ------------------------------------

def test_an_unknown_shortcode_stops_the_parse_with_its_location() -> None:
    with pytest.raises(UnknownShortcode, match=r"unknown-shortcode\.md:8: unknown shortcode 'mermaid'"):
        _parse("unknown_shortcode")


@pytest.mark.parametrize(
    ("text", "problem"),
    [
        ("{{< note >}}\nNever closed.\n", "never closed"),
        ("{{< note >}}\nText.\n{{< /caution >}}\n", "closes"),
        ("Text {{< /note >}}\n", "closes"),
        ("{{< glossary_tooltip /tooltip >}}", "missing"),
        ("{{< feature-state state=\"gamma\" for_k8s_version=\"v1.29\" >}}", "state"),
        ("{{< feature-state state=\"beta\" >}}", "for_k8s_version"),
        ("{{< skew futureVersion >}}", "skew"),
        ("{{< param \"nope\" >}}", "param"),
    ],
)
def test_malformed_or_unresolvable_shortcodes_fail(text: str, problem: str) -> None:
    with pytest.raises(ParseError, match=problem):
        _parse_text(f"---\ntitle: X\n---\n\n{text}")


def test_fetch_and_parse_know_the_same_shortcodes() -> None:
    # A shortcode the fetch accepts but the parser can't render (or the reverse) is a gap.
    assert set(PAGE_SHORTCODES) == set(SHORTCODE_FILES)


# --- the 13 real pages (only when the snapshot is on disk) ------------------------------------

SNAPSHOT_FILES = REPO_ROOT / "data" / "snapshot" / "files"
needs_snapshot = pytest.mark.skipif(not SNAPSHOT_FILES.exists(), reason="snapshot not fetched")


@pytest.fixture(scope="module")
def real_pages() -> dict[str, ParsedPage]:
    site = SiteData.from_directory(SNAPSHOT_FILES)
    source = load_knowledge_base_source(REPO_ROOT / "config" / "knowledge-base.yaml")
    return {
        page.slug: parse_page(page, (SNAPSHOT_FILES / page.path).read_text(encoding="utf-8"), site)
        for page in source.pages
    }


@needs_snapshot
def test_real_pages_parse_without_unknown_shortcodes(real_pages: dict[str, ParsedPage]) -> None:
    assert len(real_pages) == 13
    for page in real_pages.values():
        for section in page.sections:
            assert "{{<" not in section.text and "{{%" not in section.text, (page.slug, section.anchor)


@needs_snapshot
def test_real_anchors_match_the_published_site(real_pages: dict[str, ParsedPage]) -> None:
    published = yaml.safe_load((FIXTURES / "published_anchors.yaml").read_text(encoding="utf-8"))
    for slug, anchors in published.items():
        parsed = [s.anchor for s in real_pages[slug].sections if s.anchor != "_overview"]
        assert parsed == anchors, slug


@needs_snapshot
def test_real_version_metadata(real_pages: dict[str, ParsedPage]) -> None:
    page = real_pages["assign-pod-level-resources"]
    assert page.min_version == "1.34"
    assert [s.gate for s in page.sections[0].feature_states] == ["PodLevelResources"]
    # D8: every section of page 13 is covered by the gate declared in its overview.
    assert all(
        "PodLevelResources" in [s.gate for s in feature_states_for(page, section)] for section in page.sections
    )
    resize = next(s for s in real_pages["pod-lifecycle"].sections if s.anchor == "pod-resize")
    assert [s.gate for s in resize.feature_states] == [
        "InPlacePodVerticalScaling", "InPlacePodLevelResourcesVerticalScaling"
    ]
    assert real_pages["assign-memory-resource"].min_version is None
