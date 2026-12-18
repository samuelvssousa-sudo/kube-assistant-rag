"""The site data shortcodes read: parameters, i18n strings, includes, glossary, gates, API pages.

Built from the snapshot files (``data/snapshot/files``), or from a small directory in tests. The
paths are the same ones the snapshot discovery uses (``ingestion/snapshot.py``), so whatever the
parser asks for was fetched. A missing file is a ParseError, never an empty string.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from kube_assistant.ingestion.front_matter import split_front_matter
from kube_assistant.ingestion.shortcodes import ParseError
from kube_assistant.ingestion.snapshot import (
    API_REFERENCE_DIR,
    EXAMPLES_DIR,
    FEATURE_GATES_DIR,
    GLOSSARY_DIR,
    I18N_PATH,
    INCLUDES_DIR,
    SITE_CONFIG_PATH,
)


@dataclass(frozen=True)
class GlossaryTerm:
    title: str      # the visible word of a tooltip without `text=`
    body: str       # the definition, Markdown, front matter removed


class SiteData:
    """Read-only access to the site files, by their path in kubernetes/website."""

    def __init__(self, files: Mapping[str, str]) -> None:
        self._files = dict(files)

    @classmethod
    def from_directory(cls, root: Path) -> SiteData:
        """Every file under ``root``, keyed by its path relative to ``root`` (``/`` separators)."""
        return cls({
            path.relative_to(root).as_posix(): path.read_text(encoding="utf-8")
            for path in root.rglob("*")
            if path.is_file()
        })

    def text(self, path: str) -> str:
        try:
            return self._files[path]
        except KeyError:
            raise ParseError(f"{path} is not in the snapshot: fetch again") from None

    # --- hugo.toml and i18n ----------------------------------------------------------------------

    @cached_property
    def params(self) -> dict:
        return tomllib.loads(self.text(SITE_CONFIG_PATH)).get("params", {})

    @cached_property
    def _i18n(self) -> dict:
        return tomllib.loads(self.text(I18N_PATH))

    def translate(self, key: str) -> str:
        """An English i18n string (`whatsnext_heading` → "What's next")."""
        try:
            return self._i18n[key]["other"]
        except KeyError:
            raise ParseError(f"no i18n string {key!r} in {I18N_PATH}") from None

    # --- referenced files ------------------------------------------------------------------------

    def example(self, path: str) -> str:
        """An example file (`pods/probe/exec-liveness.yaml`), as written: it holds no shortcodes."""
        return self.text(f"{EXAMPLES_DIR}/{path}")

    def include(self, name: str) -> str:
        _, body = split_front_matter(self.text(f"{INCLUDES_DIR}/{name}"))
        return body

    def glossary_term(self, term_id: str) -> GlossaryTerm:
        # Hugo matches glossary files ignoring case; every file name is lowercase (as in snapshot.py).
        path = f"{GLOSSARY_DIR}/{term_id.lower()}.md"
        front_matter, body = split_front_matter(self.text(path), as_text=True)
        return GlossaryTerm(title=front_matter.get("title", term_id), body=body)

    def glossary_path(self, term_id: str) -> str:
        return f"{GLOSSARY_DIR}/{term_id.lower()}.md"

    def include_path(self, name: str) -> str:
        return f"{INCLUDES_DIR}/{name}"

    def feature_gate(self, gate: str) -> dict:
        """The gate file's front matter, every scalar as text (`1.30` stays "1.30")."""
        front_matter, _ = split_front_matter(self.text(f"{FEATURE_GATES_DIR}/{gate}.md"), as_text=True)
        return front_matter

    def api_kind(self, page: str) -> str:
        """`apps/deployment-v1` → "Deployment": the link text of `api-reference` without `text=`."""
        front_matter, _ = split_front_matter(self.text(f"{API_REFERENCE_DIR}/{page}.md"), as_text=True)
        try:
            return front_matter["api_metadata"]["kind"]
        except (KeyError, TypeError):
            raise ParseError(f"{API_REFERENCE_DIR}/{page}.md has no api_metadata.kind") from None
