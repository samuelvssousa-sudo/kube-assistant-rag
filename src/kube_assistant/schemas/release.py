"""The one Kubernetes release the project documents (``config/kubernetes-release.yaml``).

Single source of the version: the R1 target catalog is generated at ``tag``, the documentation
snapshot must document ``minor``, and the docs point to the file instead of repeating the number.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class KubernetesRelease(BaseModel):
    """A minor version (what the docs describe) and the exact release tag of that minor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1]                                         # format of the file itself
    minor: str = Field(pattern=r"^1\.\d+$")                     # "1.38": no `v`, no patch
    tag: str = Field(pattern=r"^v1\.\d+\.\d+$")                 # "v1.38.0": a final release only

    @model_validator(mode="after")
    def _tag_is_of_this_minor(self) -> KubernetesRelease:
        if not self.tag.startswith(f"v{self.minor}."):
            raise ValueError(f"tag {self.tag} is not a release of {self.minor}")
        return self

    @property
    def minor_tuple(self) -> tuple[int, int]:
        """For comparisons: "1.10" > "1.9" as numbers, not as strings."""
        major, minor = self.minor.split(".")
        return int(major), int(minor)

    @property
    def label(self) -> str:
        """How the version is written for people: "Kubernetes v1.38"."""
        return f"Kubernetes v{self.minor}"


def load_kubernetes_release(path: Path) -> KubernetesRelease:
    """Load and validate the release file."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return KubernetesRelease.model_validate(raw)
