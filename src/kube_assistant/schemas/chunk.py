"""Types of the knowledge base chunks (docs/02-architecture.md §2).

``FeatureState`` is the version metadata of a `feature-state` shortcode (decision D7); ``Chunk``
is one retrievable passage, as written to data/chunks.jsonl by the chunker (step 4.3).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# A Kubernetes minor version as the source writes it, without the `v`: "1.34".
VERSION_PATTERN = r"^\d+\.\d+$"

StageName = Literal["alpha", "beta", "stable", "deprecated"]


class FeatureStage(BaseModel):
    """One stage of a feature: from which minor, until which minor (inclusive), on by default?"""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: StageName
    from_version: str = Field(pattern=VERSION_PATTERN)
    to_version: str | None = Field(default=None, pattern=VERSION_PATTERN)   # None: still current
    default_enabled: bool | None = None                                     # None: unknown (inline)


class FeatureState(BaseModel):
    """What a `feature-state` shortcode says, as written in the source (D7).

    ``gate``: the gate's full history, from its metadata file. ``inline``: one stage and a "since",
    no history. The phase valid at a user's version is computed later (step 5), never stored.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: Literal["gate", "inline"]
    gate: str | None = None
    stages: tuple[FeatureStage, ...] = Field(min_length=1)
    removed: bool = False

    @model_validator(mode="after")
    def _matches_its_form(self) -> FeatureState:
        if self.source == "gate" and not self.gate:
            raise ValueError("a gate feature state needs the gate name")
        if self.source == "inline":
            only = self.stages[0]
            if self.gate is not None or self.removed or len(self.stages) != 1:
                raise ValueError("an inline feature state has one stage, no gate and no removal")
            if only.to_version is not None or only.default_enabled is not None:
                raise ValueError("an inline feature state has only a 'since': no end, no default")
        return self


# --- chunk -------------------------------------------------------------------------------------

OVERVIEW_ANCHOR = "_overview"           # the text before a page's first heading (architecture §2)
SITE_DOCS_URL = "https://kubernetes.io/docs/"


class Chunk(BaseModel):
    """One retrievable passage of a page: one section, part of one, or adjacent small sections.

    ``section_anchors`` lists every section the chunk covers, so `page#section` labels stay valid
    whatever the chunking. The ID and the URL both come from the first of them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str = Field(pattern=r"^[a-z0-9-]+:[^:#\s]+:\d+$")     # <page-slug>:<anchor>:<n>
    page_slug: str = Field(pattern=r"^[a-z0-9-]+$")
    url: str
    section_anchors: list[str] = Field(min_length=1)
    # Legacy `<a id>` anchors of those sections: old URLs (service#proxy-mode-iptables) that still
    # lead to them. Never used for the chunk's ID or URL.
    alternative_anchors: list[str] = Field(default_factory=list)
    feature_states: list[FeatureState] = Field(default_factory=list)  # applicable states (D8)
    min_version: str | None = Field(default=None, pattern=VERSION_PATTERN)
    text: str = Field(min_length=1)                                   # context header + Markdown

    @property
    def title(self) -> str:
        """The context header: the path of titles, `Debug Pods › Events`."""
        return self.text.split("\n", 1)[0]

    @model_validator(mode="after")
    def _id_and_url_follow_the_first_section(self) -> Chunk:
        first = self.section_anchors[0]
        if not self.chunk_id.startswith(f"{self.page_slug}:{first}:"):
            raise ValueError(f"chunk_id {self.chunk_id!r} is not <{self.page_slug}>:<{first}>:<n>")
        if not self.url.startswith(SITE_DOCS_URL):
            raise ValueError(f"url {self.url!r} is not a kubernetes.io docs URL")
        page_url, _, fragment = self.url.partition("#")
        expected = "" if first == OVERVIEW_ANCHOR else first
        if fragment != expected or not page_url.endswith("/"):
            raise ValueError(f"url {self.url!r} doesn't point to the first section {first!r}")
        return self
