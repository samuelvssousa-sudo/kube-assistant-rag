"""What the secret redaction of step 1b returns (rules/secrets.py; docs/04-rules-spec.md).

A finding says which kind of secret was where, and nothing about its value: no part of it, no
length, no hash (D27). The text that may leave step 1 replaces each finding by a fixed mark.
"""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import Field, model_validator

from kube_assistant.strict_model import StrictModel

# The closed list of what is detected. The order is also the precedence when two detectors find
# overlapping spans: the joined span is named by the first kind of this list.
SecretKind = Literal[
    "private_key", "secret_manifest", "kubeconfig", "docker_auth", "cloud_key", "bearer_token",
    "connection_string", "password_assignment",
]
SECRET_KINDS: tuple[SecretKind, ...] = get_args(SecretKind)


def redaction_mark(kind: SecretKind) -> str:
    """The fixed mark of a redacted span: the same whatever the value was."""
    return f"[REDACTED:{kind}]"


class SecretFinding(StrictModel):
    kind: SecretKind
    start: int = Field(ge=0)                # in the ORIGINAL text
    end: int

    @model_validator(mode="after")
    def _not_empty(self) -> SecretFinding:
        if self.end <= self.start:
            raise ValueError(f"a finding spans at least one character, not {self.start}..{self.end}")
        return self


class Redaction(StrictModel):
    text: str                               # the text that may leave step 1
    findings: tuple[SecretFinding, ...]     # ordered by start, without overlap

    @model_validator(mode="after")
    def _ordered_without_overlap(self) -> Redaction:
        for before, after in zip(self.findings, self.findings[1:], strict=False):
            if after.start < before.end:
                raise ValueError("findings must be ordered by start and must not overlap")
        return self

    @property
    def counts(self) -> dict[str, int]:
        """For the trace (``preprocess.secrets_redacted``): findings by kind, in the order of the list."""
        found = [finding.kind for finding in self.findings]
        return {kind: found.count(kind) for kind in SECRET_KINDS if kind in found}
