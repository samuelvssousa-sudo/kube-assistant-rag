"""The documentation snapshot: which files to fetch, discovered from the pages themselves.

Two phases (docs/05-ingestion-notes.md §6):

1. the pages listed in ``config/knowledge-base.yaml``, at a pinned commit of kubernetes/website;
2. every file their shortcodes reference (examples, includes, glossary terms, feature gates, i18n
   strings, site config), followed recursively through Markdown files (a glossary term has
   tooltips of its own).

Nothing is listed by hand, and nothing is skipped: an unknown shortcode, a reference to a file
that doesn't exist, or a site that documents another release fails the whole snapshot.

Network access is not here: :func:`build_snapshot` takes a ``fetch`` function, so the logic is
tested offline. ``ingestion/github.py`` provides the real one.
"""

from __future__ import annotations

import hashlib
import posixpath
import re
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from kube_assistant.ingestion import shortcodes as _shortcodes
from kube_assistant.ingestion.front_matter import split_front_matter
from kube_assistant.ingestion.shortcodes import Shortcode, find_shortcodes
from kube_assistant.schemas.release import KubernetesRelease
from kube_assistant.yaml_files import load_yaml_model

# --- where things live in kubernetes/website ---------------------------------------------------

DOCS_DIR = "content/en/docs"
EXAMPLES_DIR = "content/en/examples"
INCLUDES_DIR = "content/en/includes"
GLOSSARY_DIR = "content/en/docs/reference/glossary"
FEATURE_GATES_DIR = "content/en/docs/reference/command-line-tools-reference/feature-gates"
API_REFERENCE_DIR = "content/en/docs/reference/kubernetes-api"
SITE_CONFIG_PATH = "hugo.toml"          # `params.latest`: the release the site documents
I18N_PATH = "i18n/en/en.toml"           # text of `heading` and `version-check`
SITE_URL = "https://kubernetes.io"
# One URL per file, with the full commit SHA in it: the bytes behind it can never change.
RAW_URL = "https://raw.githubusercontent.com/{repository}/{commit}/{path}"

# Files the snapshot always needs, whatever the pages use: the release check reads the site config.
_SITE_FILES = (SITE_CONFIG_PATH,)
_SOURCE_REFERENCE = "(knowledge base source)"

FileRole = Literal["page", "site", "dependency"]


# --- errors ------------------------------------------------------------------------------------

class SnapshotError(ValueError):
    """The snapshot can't be built with confidence. Nothing is written."""


class MissingFiles(SnapshotError):
    """Referenced files that don't exist at the pinned commit: {path: (referenced by, ...)}."""

    def __init__(self, missing: dict[str, tuple[str, ...]]) -> None:
        self.missing = missing
        lines = [f"  {path}  (referenced by {', '.join(referrers)})" for path, referrers in missing.items()]
        super().__init__("files not found at the pinned commit:\n" + "\n".join(lines))


class UnknownShortcode(SnapshotError, _shortcodes.UnknownShortcode):
    """A shortcode with no known handling: it may carry content, so it is never skipped."""


class FeatureGateMismatch(SnapshotError):
    """A feature-gate file whose `title` isn't the gate (Hugo matches gates by title)."""


class VersionMismatch(SnapshotError):
    """The site documents another release than config/kubernetes-release.yaml."""


# --- the source list ---------------------------------------------------------------------------

class PageSource(BaseModel):
    """One page of the knowledge base, by its path in kubernetes/website."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = Field(pattern=rf"^{re.escape(DOCS_DIR)}/[a-z0-9/_-]+\.md$")

    @property
    def slug(self) -> str:
        """`pod-lifecycle`: the page part of every `page#section` label."""
        return posixpath.basename(self.path).removesuffix(".md")

    @property
    def url(self) -> str:
        """The published URL: the path under content/en/docs, without `.md`, with a trailing `/`."""
        relative = self.path.removeprefix(f"{DOCS_DIR}/").removesuffix(".md")
        return f"{SITE_URL}/docs/{relative}/"


class KnowledgeBaseSource(BaseModel):
    """``config/knowledge-base.yaml``: the repository, the pinned commit and the pages."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]
    repository: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    commit: str = Field(pattern=r"^[0-9a-f]{40}$")     # a full commit: branches and tags move
    pages: tuple[PageSource, ...] = Field(min_length=1)

    @field_validator("pages")
    @classmethod
    def _unique_slugs(cls, pages: tuple[PageSource, ...]) -> tuple[PageSource, ...]:
        slugs = [page.slug for page in pages]
        duplicates = sorted({slug for slug in slugs if slugs.count(slug) > 1})
        if duplicates:
            raise ValueError(f"duplicate page slugs: {duplicates}")
        return pages


def load_knowledge_base_source(path: Path) -> KnowledgeBaseSource:
    return load_yaml_model(path, KnowledgeBaseSource)


# --- shortcode → files -------------------------------------------------------------------------

def _required(shortcode: Shortcode, where: str, *, key: str | None = None) -> str:
    """The shortcode's argument (named ``key``, or the first positional one)."""
    value = shortcode.named.get(key) if key else (shortcode.positional[0] if shortcode.positional else None)
    if not value:
        argument = f"`{key}`" if key else "its argument"
        raise SnapshotError(f"{where}: {shortcode.name} is missing {argument}")
    return value


def _inside(directory: str, relative: str, where: str) -> str:
    """``directory/relative``, refusing anything that would leave ``directory``."""
    joined = posixpath.normpath(posixpath.join(directory, relative))
    if relative.startswith("/") or "\\" in relative or not joined.startswith(f"{directory}/"):
        raise SnapshotError(f"{where}: {relative!r} points outside {directory}")
    return joined


def _named_file(directory: str, name: str, where: str) -> str:
    """``directory/name.md`` for a glossary term or a gate: one name, never a path."""
    if "/" in name or "\\" in name or name in {".", ".."}:
        raise SnapshotError(f"{where}: {name!r} points outside {directory}: a single name is expected")
    return f"{directory}/{name}.md"


def _no_files(shortcode: Shortcode, where: str) -> list[str]:
    return []


def _example(shortcode: Shortcode, where: str) -> list[str]:
    return [_inside(EXAMPLES_DIR, _required(shortcode, where, key="file"), where)]


def _include(shortcode: Shortcode, where: str) -> list[str]:
    # Hugo also accepts a name prefix; the source uses full file names, so only those are accepted.
    return [_inside(INCLUDES_DIR, _required(shortcode, where), where)]


def _glossary_term(shortcode: Shortcode, where: str) -> list[str]:
    # Hugo finds the term with `Resources.GetMatch`, which ignores case, and every glossary file
    # name is lowercase: `term_id="StatefulSet"` is `statefulset.md` (found by the first real fetch).
    term_id = _required(shortcode, where, key="term_id")
    return [_named_file(GLOSSARY_DIR, term_id.lower(), where)]


def _feature_gate(shortcode: Shortcode, where: str) -> list[str]:
    # The inline form (`state=... for_k8s_version=...`) has no file: decision D7.
    gate = shortcode.named.get("feature_gate_name")
    return [_named_file(FEATURE_GATES_DIR, gate, where)] if gate else []


def _api_reference(shortcode: Shortcode, where: str) -> list[str]:
    # Without `text=`/`anchor=`, the link text is `api_metadata.kind` of the API reference page.
    return [_inside(API_REFERENCE_DIR, f"{_required(shortcode, where, key='page')}.md", where)]


def _i18n(shortcode: Shortcode, where: str) -> list[str]:
    return [I18N_PATH]


def _site_config(shortcode: Shortcode, where: str) -> list[str]:
    return [SITE_CONFIG_PATH]


# Every shortcode the ingestion knows, and the files it reads. A name missing here fails the
# snapshot (UnknownShortcode): add it only after deciding how the parser treats it.
SHORTCODE_FILES: dict[str, Callable[[Shortcode, str], list[str]]] = {
    "code_sample": _example,
    "include": _include,
    "glossary_tooltip": _glossary_term,
    "glossary_definition": _glossary_term,
    "feature-state": _feature_gate,
    "heading": _i18n,
    "version-check": _i18n,
    "skew": _site_config,
    "param": _site_config,
    "api-reference": _api_reference,
    # Content stays in the page: callouts, tabs, figure caption.
    "note": _no_files,
    "caution": _no_files,
    "warning": _no_files,
    "alert": _no_files,
    "tabs": _no_files,
    "tab": _no_files,
    "figure": _no_files,
}

# Markdown files read only for their front matter: their body is never rendered into a chunk, so
# their shortcodes don't matter (a gate's description, a generated API reference page).
_FRONT_MATTER_ONLY = (FEATURE_GATES_DIR, API_REFERENCE_DIR)


# --- the manifest ------------------------------------------------------------------------------

# A commit date as GitHub returns it: UTC, second precision. Not the download time, which would
# make two fetches of the same commit differ.
_ISO_UTC = r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$"


class ManifestFile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    role: FileRole
    referenced_by: tuple[str, ...] = ()     # files whose shortcodes pulled this one in
    shortcodes: tuple[str, ...] = ()        # the shortcodes that did


class SnapshotManifest(BaseModel):
    """``data/snapshot/manifest.yaml``: exactly which bytes the knowledge base was built from."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    repository: str
    commit: str                                                   # full SHA
    commit_date: str = Field(pattern=_ISO_UTC)                    # committer date, from GitHub
    documents_minor: str                    # the Kubernetes minor `main` documented (`params.latest`)
    raw_url: str                            # how each file was downloaded: `{path}` filled per file
    files: tuple[ManifestFile, ...]


@dataclass(frozen=True)
class Snapshot:
    files: dict[str, bytes]
    manifest: SnapshotManifest


@dataclass
class _Discovery:
    """Bookkeeping of the fetch: what was fetched, who referenced it, through which shortcode."""

    files: dict[str, bytes] = field(default_factory=dict)
    referrers: dict[str, list[str]] = field(default_factory=dict)
    shortcodes: dict[str, set[str]] = field(default_factory=dict)
    missing: dict[str, list[str]] = field(default_factory=dict)
    gates: dict[str, str] = field(default_factory=dict)      # gate file → gate name

    def note(self, path: str, referrer: str | None, shortcode: str | None) -> None:
        referrers = self.referrers.setdefault(path, [])
        if referrer is not None and referrer not in referrers:
            referrers.append(referrer)
        if shortcode is not None:
            self.shortcodes.setdefault(path, set()).add(shortcode)


Fetch = Callable[[str], "bytes | None"]


def build_snapshot(
    source: KnowledgeBaseSource, release: KubernetesRelease, fetch: Fetch, commit_date: str
) -> Snapshot:
    """Fetch the pages, then every file they reference, and check the result.

    ``fetch(path)`` returns the file's bytes at the pinned commit, or None if it doesn't exist; a
    network error propagates, and nothing has been written. ``commit_date`` is the commit's
    committer date (ISO 8601, UTC).
    """
    if re.fullmatch(_ISO_UTC, commit_date) is None:
        raise SnapshotError(f"commit date {commit_date!r} is not an ISO 8601 UTC timestamp")
    discovery = _Discovery()
    queue: list[tuple[str, str | None, str | None]] = [(path, None, None) for path in _SITE_FILES]
    queue += [(page.path, _SOURCE_REFERENCE, None) for page in source.pages]

    while queue:
        path, referrer, shortcode = queue.pop(0)
        discovery.note(path, referrer, shortcode)
        if path in discovery.files or path in discovery.missing:
            if path in discovery.missing and referrer is not None:
                discovery.missing[path].append(referrer)
            continue
        data = fetch(path)
        if data is None:
            discovery.missing[path] = [referrer] if referrer is not None else []
            continue
        discovery.files[path] = data
        if path.endswith(".md") and not path.startswith(_FRONT_MATTER_ONLY):
            queue += _references(path, data.decode("utf-8"), discovery)

    if discovery.missing:
        raise MissingFiles({path: tuple(referrers) for path, referrers in discovery.missing.items()})
    _check_release(discovery.files[SITE_CONFIG_PATH], release)
    _check_feature_gates(discovery)
    return Snapshot(files=discovery.files, manifest=_manifest(source, release, discovery, commit_date))


def _references(path: str, text: str, discovery: _Discovery) -> list[tuple[str, str, str]]:
    """The files the shortcodes of one Markdown file read: (file, referrer, shortcode)."""
    references: list[tuple[str, str, str]] = []
    for shortcode in find_shortcodes(text):
        where = f"{path}:{shortcode.line}"
        resolve = SHORTCODE_FILES.get(shortcode.name)
        if resolve is None:
            raise UnknownShortcode(f"{where}: unknown shortcode {shortcode.name!r}; decide how to parse it first")
        if shortcode.closing:
            continue
        for dependency in resolve(shortcode, where):
            if shortcode.name == "feature-state":
                discovery.gates[dependency] = shortcode.named["feature_gate_name"]
            references.append((dependency, path, shortcode.name))
    return references


def _check_release(site_config: bytes, release: KubernetesRelease) -> None:
    latest = tomllib.loads(site_config.decode("utf-8")).get("params", {}).get("latest")
    if latest != f"v{release.minor}":
        raise VersionMismatch(
            f"{SITE_CONFIG_PATH} documents {latest}, the project documents {release.minor} "
            "(config/kubernetes-release.yaml): pin a commit of the right release"
        )


def _check_feature_gates(discovery: _Discovery) -> None:
    for path, gate in discovery.gates.items():
        front_matter, _ = split_front_matter(discovery.files[path].decode("utf-8"))
        if front_matter.get("title") != gate:
            raise FeatureGateMismatch(f"{path} declares {front_matter.get('title')!r}, expected {gate!r}")


def _manifest(
    source: KnowledgeBaseSource, release: KubernetesRelease, discovery: _Discovery, commit_date: str
) -> SnapshotManifest:
    pages = {page.path for page in source.pages}

    def role(path: str) -> FileRole:
        if path in pages:
            return "page"
        return "site" if path in (SITE_CONFIG_PATH, I18N_PATH) else "dependency"

    entries = [
        ManifestFile(
            path=path,
            sha256=hashlib.sha256(data).hexdigest(),
            role=role(path),
            referenced_by=tuple(r for r in discovery.referrers.get(path, []) if r != _SOURCE_REFERENCE),
            shortcodes=tuple(sorted(discovery.shortcodes.get(path, set()))),
        )
        for path, data in sorted(discovery.files.items())
    ]
    return SnapshotManifest(
        repository=source.repository,
        commit=source.commit,
        commit_date=commit_date,
        documents_minor=release.minor,
        raw_url=RAW_URL.format(repository=source.repository, commit=source.commit, path="{path}"),
        files=tuple(entries),
    )


MANIFEST_HEADER = (
    "# GENERATED by `python -m kube_assistant.ingestion fetch`. Do not edit by hand.\n"
    "# The exact files the knowledge base is built from: the pages of config/knowledge-base.yaml\n"
    "# and every file their shortcodes reference (discovered, not listed), with sha256 hashes.\n"
)


# The repair for a snapshot on disk that doesn't match its manifest, or a broken manifest.
RESTORE_HINT = "run `python -m kube_assistant.ingestion fetch` to restore it"


def load_manifest(path: Path) -> SnapshotManifest:
    """Read ``data/snapshot/manifest.yaml`` back: the inverse of ``render_manifest``."""
    return load_yaml_model(path, SnapshotManifest, hint=RESTORE_HINT)


def render_manifest(manifest: SnapshotManifest) -> str:
    """Deterministic YAML: the same snapshot always gives the same text."""
    body = yaml.safe_dump(
        manifest.model_dump(mode="json"), sort_keys=False, default_flow_style=None, width=100
    )
    return MANIFEST_HEADER + body
