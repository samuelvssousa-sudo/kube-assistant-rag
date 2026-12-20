"""What the code knows about a feature at the user's cluster version (R2, architecture step 5)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from kube_assistant.schemas.chunk import VERSION_PATTERN, FeatureStage
from kube_assistant.strict_model import StrictModel

# The stage valid at the cluster version, or why there isn't one. `unknown`: no cluster version, or
# an inline state that starts later (without a history, an earlier stage can't be ruled out).
Phase = FeatureStage | Literal["absent", "removed", "unknown"]


class VersionFact(StrictModel):
    """One feature state of a retrieved chunk, compared with the user's cluster version."""

    chunk_id: str
    gate: str | None                        # None: an inline state, with no history
    stages: tuple[FeatureStage, ...]        # what supports a claim such as "alpha in v1.32"
    min_version: str | None = Field(pattern=VERSION_PATTERN)
    cluster: str | None = Field(pattern=VERSION_PATTERN)
    phase_at_cluster: Phase
    relation: Literal["older", "ok", "unknown"]

    @property
    def documented(self) -> FeatureStage | None:
        """The stage the site shows: the last one."""
        return self.stages[-1] if self.stages else None

    @model_validator(mode="after")
    def _is_consistent(self) -> VersionFact:
        if not self.stages and self.min_version is None:
            raise ValueError("a version fact needs a feature state or a minimum version")
        if (self.cluster is None) != (self.relation == "unknown"):
            raise ValueError("the relation is unknown exactly when the cluster version is")
        if isinstance(self.phase_at_cluster, FeatureStage) and self.phase_at_cluster not in self.stages:
            raise ValueError("the phase at the cluster version must be one of the stages")
        return self
