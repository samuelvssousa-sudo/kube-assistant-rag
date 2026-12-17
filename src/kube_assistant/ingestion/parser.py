"""Parser (step 4.2): a Hugo Markdown page of kubernetes/website → sections.

Each section has its published anchor, its level, its path of titles, its clean text and the
version metadata declared in it. The order of work follows Hugo's:

1. **Front matter**: title, content type, description, minimum server version (as text: YAML
   would turn `1.30` into 1.3).
2. **Shortcodes**, everywhere (Hugo expands them in code blocks too), with a handler per known
   name (``PAGE_SHORTCODES``). Content shortcodes keep their content (notes as quotes, tabs with
   their name); text shortcodes become their visible text; examples are inlined as code blocks
   under their path (decision D11); feature states become metadata. **An unknown shortcode stops the parse**: it is never dropped.
3. **Sections**: split on ATX headings outside code fences, after removing HTML comments outside
   code fences. Anchors follow Hugo (explicit ``{#id}``, else the blackfriday slug of the rendered
   title, ``-1``/``-2`` for duplicates). The text before the first heading is ``_overview``.
   Legacy HTML anchors (``<a id="proxy-modes" />``, kept by the site so old URLs still work)
   leave the text and become the ``alternative_anchors`` of the section they lead to.
4. **Links** keep only their text, outside code: ``[Pods](/docs/concepts/workloads/pods/)`` →
   ``Pods``. Their targets were ~5% of the text, noise for BM25 ("docs", "concepts" in almost
   every chunk) and relative paths a model could copy (answers only cite chunk URLs).

See docs/05-ingestion-notes.md for the source findings behind each rule.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from pydantic import ValidationError

from kube_assistant.ingestion.front_matter import split_front_matter
from kube_assistant.ingestion.shortcodes import (
    ParseError,
    Shortcode,
    ShortcodeSyntaxError,
    UnknownShortcode,
    find_shortcodes,
)
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import PageSource
from kube_assistant.schemas.chunk import OVERVIEW_ANCHOR, FeatureStage, FeatureState

__all__ = [
    "OVERVIEW_ANCHOR",
    "PAGE_SHORTCODES",
    "ParseError",
    "ParsedPage",
    "Section",
    "feature_states_for",
    "parse_page",
    "slugify",
]

MAX_EXPANSION_DEPTH = 4            # include → glossary definition → tooltip ... never loops forever

# Placeholders left in the expanded text, resolved once the section of each one is known.
_FEATURE_MARK = "\ue020{}\ue021"
_EXAMPLE_MARK = "\ue022{}\ue023"
_MARKS = re.compile("\ue020(\\d+)\ue021|\ue022(\\d+)\ue023")


# --- result ------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Section:
    anchor: str                                  # published anchor, or "_overview"
    title: str                                   # plain text (the page title for the overview)
    level: int                                   # 1 for the overview, 2..6 for `##`..`######`
    path: tuple[str, ...]                        # titles from the page title down to this one
    ancestors: tuple[str, ...]                   # anchors of the enclosing sections, outermost first
    text: str                                    # clean Markdown, without the heading line
    feature_states: tuple[FeatureState, ...] = ()    # declared in this section (scope: D8)
    examples: tuple[str, ...] = ()               # example files inlined (D11), relative to examples/
    alternative_anchors: tuple[str, ...] = ()    # legacy `<a id>` anchors that lead to this section


@dataclass(frozen=True)
class ParsedPage:
    slug: str
    url: str
    title: str
    content_type: str | None
    description: str | None
    min_version: str | None                      # from `min-kubernetes-server-version`, no `v`
    sections: tuple[Section, ...]                # the overview first, then in document order


def feature_states_for(page: ParsedPage, section: Section) -> tuple[FeatureState, ...]:
    """The feature states that apply to ``section`` (decision D8).

    The overview's states cover the whole page; a section's cover its subsections. States add up
    from the outside in, one per gate: a gate declared again closer to the section replaces the
    outer declaration (and moves to its position).
    """
    by_anchor = {s.anchor: s for s in page.sections}
    chain = [page.sections[0], *(by_anchor[a] for a in section.ancestors)]
    if section.anchor != OVERVIEW_ANCHOR:
        chain.append(section)
    applicable: dict[tuple, FeatureState] = {}
    for declaring in chain:
        for state in declaring.feature_states:
            key = ("gate", state.gate) if state.gate else ("inline", state.stages)
            applicable.pop(key, None)
            applicable[key] = state
    return tuple(applicable.values())


# --- entry point -------------------------------------------------------------------------------

def parse_page(page: PageSource, markdown: str, site: SiteData) -> ParsedPage:
    """Parse one page. Raises ParseError (UnknownShortcode included) instead of guessing."""
    front_matter, body = split_front_matter(markdown, as_text=True)
    title = front_matter.get("title")
    if not title:
        raise ParseError(f"{page.path}: front matter has no title")
    body_line_offset = markdown[: len(markdown) - len(body)].count("\n")
    min_version = front_matter.get("min-kubernetes-server-version")

    context = _Context(site=site, min_version=min_version)
    expanded = _expand(body, context, page.path, body_line_offset, depth=0)
    sections = _split_sections(expanded, title.strip(), page.path, context)
    return ParsedPage(
        slug=page.slug,
        url=page.url,
        title=title.strip(),
        content_type=front_matter.get("content_type"),
        description=(front_matter.get("description") or "").strip() or None,
        min_version=_normalize_version(min_version) if min_version else None,
        sections=tuple(sections),
    )


# --- shortcode expansion -----------------------------------------------------------------------

@dataclass
class _Context:
    site: SiteData
    min_version: str | None
    feature_states: list[FeatureState] = field(default_factory=list)
    examples: list[tuple[str, str]] = field(default_factory=list)    # (path, file content)


@dataclass
class _Node:
    """A shortcode in the tree: a single tag, or an opening tag with the content up to its closing."""

    tag: Shortcode
    location: str
    children: list[str | _Node] | None = None    # None: not a paired shortcode


# Shortcodes with content between an opening and a closing tag.
_PAIRED = frozenset({"note", "caution", "warning", "alert", "tabs", "tab"})


def _expand(text: str, context: _Context, where: str, line_offset: int, depth: int) -> str:
    """Replace every shortcode of ``text`` by its rendering. ``where`` names the file for errors."""
    if depth > MAX_EXPANSION_DEPTH:
        raise ParseError(f"{where}: shortcodes nested deeper than {MAX_EXPANSION_DEPTH} levels")
    try:
        tags = find_shortcodes(text)
    except ShortcodeSyntaxError as error:
        raise ShortcodeSyntaxError(f"{where}: {error}") from None

    root: list[str | _Node] = []
    open_nodes: list[_Node] = []
    position = 0
    for tag in tags:
        current = open_nodes[-1].children if open_nodes else root
        current.append(text[position:tag.start])
        position = tag.end
        location = f"{where}:{tag.line + line_offset}"
        if tag.name not in PAGE_SHORTCODES:
            raise UnknownShortcode(f"{location}: unknown shortcode {tag.name!r}; decide how to parse it first")
        if tag.closing:
            if not open_nodes:
                raise ParseError(f"{location}: {{{{< /{tag.name} >}}}} closes nothing that is open")
            if open_nodes[-1].tag.name != tag.name:
                opened = open_nodes[-1]
                raise ParseError(f"{location}: /{tag.name} closes {opened.tag.name!r} opened at {opened.location}")
            open_nodes.pop()
        elif tag.name in _PAIRED:
            node = _Node(tag, location, children=[])
            current.append(node)
            open_nodes.append(node)
        else:
            current.append(_Node(tag, location))
    if open_nodes:
        raise ParseError(f"{open_nodes[-1].location}: {open_nodes[-1].tag.name!r} is never closed")
    (open_nodes[-1].children if open_nodes else root).append(text[position:])
    return "".join(_render(item, context, depth) for item in root)


def _render(item: str | _Node, context: _Context, depth: int) -> str:
    if isinstance(item, str):
        return item
    inner = None
    if item.children is not None:
        inner = "".join(_render(child, context, depth) for child in item.children)
    handler = PAGE_SHORTCODES[item.tag.name]
    return handler(_Call(item.tag, item.location, context, depth, inner))


@dataclass(frozen=True)
class _Call:
    """What a handler gets: the tag, where it is, the shared context, and its rendered content."""

    tag: Shortcode
    location: str
    context: _Context
    depth: int
    inner: str | None

    def named(self, key: str) -> str:
        value = self.tag.named.get(key)
        if not value:
            raise ParseError(f"{self.location}: {self.tag.name} is missing `{key}`")
        return value

    def first(self) -> str:
        if not self.tag.positional:
            raise ParseError(f"{self.location}: {self.tag.name} is missing its argument")
        return self.tag.positional[0]

    @property
    def site(self) -> SiteData:
        return self.context.site


# --- handlers: text shortcodes -----------------------------------------------------------------

def _glossary_tooltip(call: _Call) -> str:
    """The visible word: `text=`, else the term's title (`term_id="node"` → "Node")."""
    term_id = call.named("term_id")
    return call.tag.named.get("text") or call.site.glossary_term(term_id).title


def _glossary_definition(call: _Call) -> str:
    """The term's definition: its first paragraph (`short`) or all of it, with `prepend`."""
    term_id = call.named("term_id")
    length = call.named("length")
    if length not in {"short", "long", "all"}:
        raise ParseError(f"{call.location}: glossary_definition length {length!r} is not short, long or all")
    body = call.site.glossary_term(term_id).body.replace("<!--more-->", "")
    text = _expand(body, call.context, call.site.glossary_path(term_id), 0, call.depth + 1).strip()
    paragraphs = re.split(r"\n\s*\n", text)
    if length == "short":
        paragraphs = paragraphs[:1]
    prepend = call.tag.named.get("prepend")
    if prepend and paragraphs[0]:
        first = paragraphs[0]
        paragraphs[0] = f"{prepend} {first[0].lower()}{first[1:]}"
    return "\n\n".join(paragraphs)


def _include(call: _Call) -> str:
    name = call.first()
    return _expand(call.site.include(name), call.context, call.site.include_path(name), 0, call.depth + 1).strip()


def _heading(call: _Call) -> str:
    return call.site.translate(f"{call.first()}_heading")


def _version_check(call: _Call) -> str:
    """As the site's template: the minimum (if the page sets one), then how to check."""
    minimum = call.context.min_version
    to_check = f"{call.site.translate('version_check_tocheck')}`kubectl version`."
    if not minimum:
        return to_check
    key = "version_check_mustbe" if minimum == call.site.params.get("version") else "version_check_mustbeorlater"
    return f"{call.site.translate(key)}{minimum}.\n\n{to_check}"


def _skew(call: _Call) -> str:
    """Version numbers computed from `params.latest` / `params.version`, as layouts/shortcodes/skew.html."""
    which = call.first()
    latest = str(call.site.params.get("latest", "")).removeprefix("v")
    major, _, minor = latest.partition(".")
    if which == "currentVersion":
        return str(call.site.params.get("version", "")).removeprefix("v")
    if which == "latestVersion":
        return latest
    offsets = {"nextMinorVersion": 1, "prevMinorVersion": -1, "oldestMinorVersion": -2}
    if which not in offsets or not minor.isdigit():
        raise ParseError(f"{call.location}: skew {which!r} is not a known version name")
    return f"{major}.{int(minor) + offsets[which]}"


def _param(call: _Call) -> str:
    name = call.first()
    if name not in call.site.params:
        raise ParseError(f"{call.location}: param {name!r} is not a site parameter")
    return str(call.site.params[name])


def _api_reference(call: _Call) -> str:
    """The link text: `text=`, else `anchor=`, else the API kind of the reference page."""
    page = call.named("page")
    return call.tag.named.get("text") or call.tag.named.get("anchor") or call.site.api_kind(page)


def _figure(call: _Call) -> str:
    parts = [call.tag.named.get("title"), call.tag.named.get("caption")]
    return " ".join(part.strip() for part in parts if part)


# --- handlers: examples and versions (resolved per section) ------------------------------------

def _code_sample(call: _Call) -> str:
    """The example file, inlined as a code block when its section is known (decision D11).

    Read now, so a missing file fails with the shortcode's location. `options` (line highlights)
    only change the page's look and are not kept.
    """
    path = call.named("file")
    call.context.examples.append((path, call.site.example(path)))
    return _EXAMPLE_MARK.format(len(call.context.examples) - 1)


# Code block language by example file extension; the 27 examples at the pinned commit are YAML.
_EXAMPLE_LANGUAGES = {".yaml": "yaml", ".yml": "yaml", ".json": "json"}


def _example_block(path: str, content: str) -> str:
    """`Example file: <path>` then the file in a fence longer than any backtick run inside it."""
    longest = max((len(run) for run in re.findall(r"`+", content)), default=0)
    fence = "`" * max(3, longest + 1)
    language = _EXAMPLE_LANGUAGES.get(path[path.rfind("."):].lower(), "") if "." in path else ""
    return f"Example file: `{path}`\n\n{fence}{language}\n{content.rstrip()}\n{fence}"


def _feature_state(call: _Call) -> str:
    """Metadata only: the gate's history (gate form) or one stage and a "since" (inline form)."""
    gate = call.tag.named.get("feature_gate_name")
    try:
        state = _gate_state(call, gate) if gate else _inline_state(call)
    except ValidationError as error:
        raise ParseError(f"{call.location}: invalid feature-state: {error}") from None
    call.context.feature_states.append(state)
    return _FEATURE_MARK.format(len(call.context.feature_states) - 1)


def _inline_state(call: _Call) -> FeatureState:
    stage = FeatureStage(
        stage=call.named("state"),
        from_version=_normalize_version(call.named("for_k8s_version")),
    )
    return FeatureState(source="inline", stages=(stage,))


def _gate_state(call: _Call, gate: str) -> FeatureState:
    front_matter = call.site.feature_gate(gate)
    raw_stages = front_matter.get("stages") or []
    if not isinstance(raw_stages, list) or not raw_stages:
        raise ParseError(f"{call.location}: feature gate {gate} has no stages")
    stages = tuple(
        FeatureStage(
            stage=raw["stage"],
            from_version=_normalize_version(raw["fromVersion"]),
            to_version=_normalize_version(raw["toVersion"]) if raw.get("toVersion") else None,
            default_enabled=_boolean(raw.get("defaultValue"), call.location),
        )
        for raw in raw_stages
    )
    removed = _boolean(front_matter.get("removed", "false"), call.location)
    return FeatureState(source="gate", gate=gate, stages=stages, removed=bool(removed))


# --- handlers: content shortcodes --------------------------------------------------------------

def _callout(label_key: str) -> Callable[[_Call], str]:
    """note / caution / warning: the content as a Markdown quote, labeled like the site."""

    def render(call: _Call) -> str:
        return _quote(call.site.translate(label_key), call.inner or "")

    return render


def _alert(call: _Call) -> str:
    title = (call.tag.named.get("title") or call.site.translate("note")).strip()
    return _quote(title if title.endswith(":") else f"{title}:", call.inner or "")


def _quote(label: str, content: str) -> str:
    lines = content.strip().split("\n")
    quoted = [f"> **{label}** {lines[0]}".rstrip()]
    quoted += [f"> {line}".rstrip() for line in lines[1:]]
    return "\n\n" + "\n".join(quoted) + "\n\n"


def _tabs(call: _Call) -> str:
    return call.inner or ""


def _tab(call: _Call) -> str:
    return f"\n\n**Tab: {call.named('name')}**\n\n{(call.inner or '').strip()}\n\n"


# Every shortcode the parser knows. Must name the same shortcodes as SHORTCODE_FILES in
# snapshot.py: what is fetched is what can be parsed (a test checks it).
PAGE_SHORTCODES: dict[str, Callable[[_Call], str]] = {
    "glossary_tooltip": _glossary_tooltip,
    "glossary_definition": _glossary_definition,
    "include": _include,
    "heading": _heading,
    "version-check": _version_check,
    "skew": _skew,
    "param": _param,
    "api-reference": _api_reference,
    "figure": _figure,
    "code_sample": _code_sample,
    "feature-state": _feature_state,
    "note": _callout("note"),
    "caution": _callout("caution"),
    "warning": _callout("warning"),
    "alert": _alert,
    "tabs": _tabs,
    "tab": _tab,
}


# --- sections ----------------------------------------------------------------------------------

_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*$")
_CLOSING_HASHES = re.compile(r"[ \t]+#+$")
_EXPLICIT_ID = re.compile(r"[ \t]*\{#([^}\s]+)\}$")
_FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})")
# An inline link or image: [text](target "title"). The text may hold one level of brackets and
# span lines; the target may hold one level of parentheses. Reference links don't occur.
_LINK = re.compile(r'!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\((?:[^()\s]|\([^()]*\))*(?:\s+"[^"]*")?\)')
_CODE_SPAN = re.compile(r"(`+)(?:(?!\1).)+?\1", re.DOTALL)
# A legacy anchor: an <a> with only an id (or name), empty, as the site keeps for old URLs.
_LEGACY_ANCHOR = re.compile(r"<a\s+(?:id|name)\s*=\s*[\"']([^\"']+)[\"']\s*/?>(?:\s*</a>)?")


@dataclass
class _Draft:
    anchor: str
    title: str
    level: int
    path: tuple[str, ...]
    ancestors: tuple[str, ...]
    lines: list[str] = field(default_factory=list)
    alternative_anchors: list[str] = field(default_factory=list)
    trailing_anchors: list[str] = field(default_factory=list)   # legacy anchors not yet followed by text

    def add_line(self, line: str) -> None:
        """Add a line; text after legacy anchors makes them anchors of this section."""
        self.lines.append(line)
        if line.strip():
            self.alternative_anchors += self.trailing_anchors
            self.trailing_anchors = []


def _split_sections(text: str, page_title: str, where: str, context: _Context) -> list[Section]:
    drafts = [_Draft(OVERVIEW_ANCHOR, page_title, 1, (page_title,), ())]
    used_anchors = {OVERVIEW_ANCHOR}
    open_headings: list[tuple[int, str, str]] = []       # (level, anchor, title) enclosing the line
    fence: str | None = None                             # the opening fence while inside a code block
    in_comment = False

    for line in text.split("\n"):
        if fence is not None:
            drafts[-1].add_line(line)
            stripped = line.strip()
            if stripped.startswith(fence[0] * len(fence)) and set(stripped) == {fence[0]}:
                fence = None
            continue
        line, in_comment = _without_comments(line, in_comment)
        if (opening := _FENCE.match(line)) is not None:
            fence = opening.group(1)
            drafts[-1].add_line(line)
            continue
        if (heading := _HEADING.match(line)) is None:
            legacy = _LEGACY_ANCHOR.findall(line)
            if legacy:
                drafts[-1].trailing_anchors += legacy
                line = _LEGACY_ANCHOR.sub("", line)
                if not line.strip():
                    continue            # a line that held only anchors: no blank line left behind
            drafts[-1].add_line(line)
            continue

        level = len(heading.group(1))
        raw_title = _CLOSING_HASHES.sub("", heading.group(2))
        explicit = _EXPLICIT_ID.search(raw_title)
        title = _plain(_EXPLICIT_ID.sub("", raw_title))
        anchor = explicit.group(1) if explicit else _unique(slugify(title), used_anchors)
        if anchor == OVERVIEW_ANCHOR:
            raise ParseError(f"{where}: a heading declares {{#{OVERVIEW_ANCHOR}}}, the reserved overview anchor")
        used_anchors.add(anchor)
        while open_headings and open_headings[-1][0] >= level:
            open_headings.pop()
        drafts.append(_Draft(
            anchor=anchor,
            title=title,
            level=level,
            path=(page_title, *(t for _, _, t in open_headings), title),
            ancestors=tuple(a for _, a, _ in open_headings),
            # Anchors right before a heading land the browser on it: they lead to this section.
            alternative_anchors=drafts[-1].trailing_anchors,
        ))
        drafts[-2].trailing_anchors = []
        open_headings.append((level, anchor, title))

    drafts[-1].alternative_anchors += drafts[-1].trailing_anchors
    _check_alternative_anchors(drafts, used_anchors, where)
    return [_finish(draft, context) for draft in drafts]


def _check_alternative_anchors(drafts: list[_Draft], heading_anchors: set[str], where: str) -> None:
    """An ID is unique on a page: a legacy anchor can't repeat a heading anchor or another one."""
    seen: set[str] = set()
    for draft in drafts:
        for anchor in draft.alternative_anchors:
            if anchor in heading_anchors or anchor in seen:
                raise ParseError(f"{where}: legacy anchor {anchor!r} is not unique on the page")
            seen.add(anchor)


def _finish(draft: _Draft, context: _Context) -> Section:
    """Resolve the placeholders of a section and normalize its blank lines."""
    states: list[FeatureState] = []
    examples: list[str] = []

    def resolve(match: re.Match[str]) -> str:
        if match.group(1) is not None:
            states.append(context.feature_states[int(match.group(1))])
            return ""
        path, content = context.examples[int(match.group(2))]
        examples.append(path)
        return _example_block(path, content)

    text = _MARKS.sub(resolve, _without_links("\n".join(draft.lines)))
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return Section(
        anchor=draft.anchor,
        title=draft.title,
        level=draft.level,
        path=draft.path,
        ancestors=draft.ancestors,
        text=text,
        feature_states=tuple(states),
        examples=tuple(examples),
        alternative_anchors=tuple(draft.alternative_anchors),
    )


def _without_links(text: str) -> str:
    """Replace each link by its text, outside code blocks (code spans are handled below)."""
    segments: list[str] = []
    prose: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        if fence is None and (opening := _FENCE.match(line)) is not None:
            if prose:
                segments.append(_prose_without_links("\n".join(prose)))
            prose, fence = [], opening.group(1)
            segments.append(line)
        elif fence is not None:
            segments.append(line)
            stripped = line.strip()
            if stripped.startswith(fence[0] * len(fence)) and set(stripped) == {fence[0]}:
                fence = None
        else:
            prose.append(line)
    if prose:
        segments.append(_prose_without_links("\n".join(prose)))
    return "\n".join(segments)


def _prose_without_links(text: str) -> str:
    """Links → their text; code spans are set aside first (`[a-z]([a-z0-9])` is not a link)."""
    spans: list[str] = []

    def hide(match: re.Match[str]) -> str:
        spans.append(match.group(0))
        return f"\ue030{len(spans) - 1}\ue031"

    hidden = _CODE_SPAN.sub(hide, text)
    linked = _LINK.sub(lambda match: match.group(1), hidden)
    return re.sub("\ue030(\\d+)\ue031", lambda match: spans[int(match.group(1))], linked)

def _without_comments(line: str, in_comment: bool) -> tuple[str, bool]:
    """Remove HTML comments (outside code blocks), including ones that span lines."""
    kept = []
    position = 0
    while position <= len(line):
        if in_comment:
            end = line.find("-->", position)
            if end == -1:
                return "".join(kept), True
            position, in_comment = end + 3, False
        else:
            start = line.find("<!--", position)
            if start == -1:
                kept.append(line[position:])
                break
            kept.append(line[position:start])
            position, in_comment = start + 4, True
    return "".join(kept), in_comment


# --- anchors -----------------------------------------------------------------------------------

def slugify(title: str) -> str:
    """Hugo's `blackfriday` heading IDs: letters and digits kept (lowercased), any other run → `-`."""
    anchor: list[str] = []
    pending_dash = False
    for char in title:
        if char.isalnum():
            if pending_dash and anchor:
                anchor.append("-")
            pending_dash = False
            anchor.append(char.lower())
        else:
            pending_dash = True
    return "".join(anchor)


def _unique(anchor: str, used: set[str]) -> str:
    """Hugo suffixes repeated automatic IDs: `x`, `x-1`, `x-2`."""
    if anchor not in used:
        return anchor
    number = 1
    while f"{anchor}-{number}" in used:
        number += 1
    return f"{anchor}-{number}"


def _plain(title: str) -> str:
    """The rendered heading text: link text only, no code backticks."""
    return _LINK.sub(r"\1", title).replace("`", "").strip()


# --- small conversions -------------------------------------------------------------------------

def _normalize_version(value: str) -> str:
    """"v1.29" → "1.29"; the schema then checks the shape."""
    return str(value).strip().removeprefix("v")


def _boolean(value: object, where: str) -> bool | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "false"}:
        return text == "true"
    raise ParseError(f"{where}: {value!r} is not true or false")
