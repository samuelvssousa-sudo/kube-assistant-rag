"""R2 inside the output guard: the version claims of an answer, and the version notices (D17 e, D30).

A claim is a version with version context, in prose (code holds image tags and API versions):
`v1.31` and `Kubernetes 1.31` always; `version 1.31` only in a sentence that also says Kubernetes,
k8s, cluster, server, API, kubelet or control plane. A bare `1.5` is a quantity.

A sentence with claims stays when each claim is supported (D30):

* the profile's version supports a sentence about the cluster ("your cluster runs v1.31.4"), and
  nothing else: never a history;
* one stage and one other version: the facts must have them together, as a history ("beta since
  v1.34") or as the stage at the cluster (``history_claim_supported``, ``cluster_claim_supported``);
* several stages or versions: each version must be in a fact (``version_documented``), version by
  version (D17 limit);
* no stage: each version must be in a fact or in the text of a retrieved chunk, which then says it in
  plain words (R2 rule 2).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from kube_assistant.rules.answer_text import AnswerText, Sentence
from kube_assistant.rules.version_facts import (
    cluster_claim_supported,
    describe,
    history_claim_supported,
    is_cluster_version,
    minor_version,
    version_documented,
)
from kube_assistant.schemas.chunk import FeatureStage, StageName
from kube_assistant.schemas.guard import Notice, NoticeKind
from kube_assistant.schemas.version_fact import VersionFact

_NUMBER = re.compile(r"(?<![\w.])(v?)(1\.\d{1,3}(?:\.\d{1,3})?)(?!\w|\.\d)", re.IGNORECASE)
_AFTER_KUBERNETES = re.compile(r"\bkubernetes\s+$", re.IGNORECASE)
_AFTER_VERSION = re.compile(r"\bversion\s+$", re.IGNORECASE)
_ABOUT_KUBERNETES = re.compile(r"\b(?:kubernetes|k8s|cluster|server|api|kubelet|control plane)\b", re.IGNORECASE)
_ABOUT_CLUSTER = re.compile(r"\bcluster\b", re.IGNORECASE)
_STAGE = re.compile(r"\b(alpha|beta|stable|deprecated|ga|generally available)\b", re.IGNORECASE)
_STAGE_NAMES: dict[str, StageName] = {
    "alpha": "alpha", "beta": "beta", "stable": "stable", "deprecated": "deprecated",
    "ga": "stable", "generally available": "stable",
}
_ANY_VERSION = re.compile(r"(?<![\w.])v?(\d{1,3}\.\d{1,3})(?:\.\d{1,3})?(?!\w|\.\d)", re.IGNORECASE)
_LOOK_BACK = 16                                         # enough for "Kubernetes " and "version "


def versions_in(texts: Iterable[str]) -> frozenset[str]:
    """The minor versions written in the retrieved chunks: what they say "in plain words"."""
    return frozenset(minor_version(match[1]) for text in texts for match in _ANY_VERSION.finditer(text))


def unsupported_sentences(
    answer: AnswerText, facts: Sequence[VersionFact], cluster_version: str | None, in_chunks: frozenset[str]
) -> list[Sentence]:
    return [
        sentence for sentence in answer.sentences
        if (claims := _claims(answer.prose[sentence.start:sentence.end]))
        and not _supported(answer.prose[sentence.start:sentence.end], claims, facts, cluster_version, in_chunks)
    ]


def _claims(prose: str) -> list[str]:
    claims = []
    about_kubernetes: bool | None = None
    for match in _NUMBER.finditer(prose):
        before = prose[max(0, match.start() - _LOOK_BACK):match.start()]
        if not match[1] and not _AFTER_KUBERNETES.search(before):
            if not _AFTER_VERSION.search(before):
                continue
            if about_kubernetes is None:
                about_kubernetes = _ABOUT_KUBERNETES.search(prose) is not None
            if not about_kubernetes:
                continue                                # the version of an application
        claims.append(match[2])
    return claims


def _supported(
    prose: str, claims: list[str], facts: Sequence[VersionFact], cluster_version: str | None, in_chunks: frozenset[str]
) -> bool:
    about_cluster = _ABOUT_CLUSTER.search(prose) is not None
    others = [claim for claim in claims if not (about_cluster and is_cluster_version(claim, cluster_version))]
    if not others:
        return True
    stages = {_STAGE_NAMES[word.lower()] for word in _STAGE.findall(prose)}
    if len(stages) == 1 and len(others) == 1:
        (stage,), (version,) = stages, others
        return history_claim_supported(stage, version, facts) or cluster_claim_supported(stage, version, facts)
    if stages:
        return all(version_documented(version, facts) for version in others)
    return all(version_documented(version, facts) or minor_version(version) in in_chunks for version in others)


# --- notices -----------------------------------------------------------------------------------

def version_notices(cited: Iterable[str], facts: Sequence[VersionFact]) -> list[Notice]:
    """One notice per gate of a cited chunk that is older, newer or at another stage than documented.
    Its text is ``describe(fact)``, the same sentence the prompt gave the LLM."""
    cited = set(cited)
    seen: set[str] = set()
    notices = []
    for fact in facts:
        kind = _kind(fact)
        key = fact.gate or fact.chunk_id
        if fact.chunk_id in cited and kind is not None and key not in seen:
            seen.add(key)
            notices.append(Notice(kind=kind, text=describe(fact)))
    return notices


def _kind(fact: VersionFact) -> NoticeKind | None:
    if fact.relation == "older":
        return NoticeKind.VERSION_OLDER
    if fact.relation == "newer":
        return NoticeKind.VERSION_NEWER
    phase, documented = fact.phase_at_cluster, fact.documented
    if isinstance(phase, FeatureStage) and documented is not None and phase.stage != documented.stage:
        return NoticeKind.VERSION_PHASE
    return None
