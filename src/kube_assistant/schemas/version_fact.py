"""What the code knows about a feature at the user's cluster version (R2, architecture step 5).

Computed by ``rules/version_facts.py``. The LLM never computes a phase: it gets these facts, and
may only repeat them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.schemas.chunk import VERSION_PATTERN, FeatureStage
from kube_assistant.strict_model import StrictModel

# The stage valid at the cluster version, or why there isn't one:
#   absent   the cluster is before the first stage
#   removed  the cluster is after the last stage of a removed gate (D23)
#   unknown  no cluster version, an inline state that starts later (without a history, an earlier
#            stage can't be ruled out), or a version between two stages of the history
Phase = FeatureStage | Literal["absent", "removed", "unknown"]

# The cluster against the history: before it (or below the page's minimum), inside it, after its end
# or after the documented release (D22, D23), or not comparable.
Relation = Literal["older", "ok", "newer", "unknown"]


class VersionFact(StrictModel):
    """One feature state of a retrieved chunk, or its page's minimum version, at the cluster version."""

    chunk_id: str
    gate: str | None                        # None: an inline state, with no history, or no state
    stages: tuple[FeatureStage, ...]        # what supports a claim such as "alpha in v1.32"
    removed: bool                           # the gate was removed after its last stage
    min_version: str | None = Field(pattern=VERSION_PATTERN)
    cluster: str | None = Field(pattern=VERSION_PATTERN)        # the minor: 1.31.4 is 1.31 (D24)
    docs_version: str = Field(pattern=VERSION_PATTERN)          # the release the documentation describes
    phase_at_cluster: Phase | None          # None: a page minimum with no feature state
    relation: Relation

    @property
    def documented(self) -> FeatureStage | None:
        """The stage the site shows: the last one."""
        return self.stages[-1] if self.stages else None

    @model_validator(mode="after")
    def _is_consistent(self) -> VersionFact:
        if not self.stages and self.min_version is None:
            raise ValueError("a version fact needs a feature state or a minimum version")
        if (self.phase_at_cluster is None) != (not self.stages):
            raise ValueError("a fact has a phase exactly when it has a feature state")
        if self.cluster is None and (self.relation, self.phase_at_cluster) not in {("unknown", "unknown"), ("unknown", None)}:
            raise ValueError("without a cluster version, the phase and the relation are unknown")
        if isinstance(self.phase_at_cluster, FeatureStage) and self.phase_at_cluster not in self.stages:
            raise ValueError("the phase at the cluster version must be one of the stages")
        if self.phase_at_cluster == "removed" and not self.removed:
            raise ValueError("only a removed gate has the phase `removed`")
        return self
