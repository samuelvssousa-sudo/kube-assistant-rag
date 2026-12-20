"""R2 version facts: which stage a documented feature has at the user's cluster version.

Human-readable source: docs/04-rules-spec.md (R2) and decisions D7, D22-D24. Pure functions, no I/O:
the chunks come from the retrieval, the cluster version from the profile (possibly None), and the
documented release from config/kubernetes-release.yaml, all passed in by the caller.

The LLM never computes a phase. It gets these facts, written by ``describe``, and may only repeat
them; the guard checks its version claims with ``history_claim_supported`` and the other predicates, and
writes its version notices with ``describe`` too, so the prompt and the notices can't disagree.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from kube_assistant.schemas.chunk import Chunk, FeatureStage, FeatureState, StageName
from kube_assistant.schemas.version_fact import Phase, Relation, VersionFact

__all__ = [
    "cluster_claim_supported", "describe", "history_claim_supported", "is_cluster_version", "minor_version",
    "version_documented", "version_facts",
]

# `v1.31.4`, `1.31.4`, `v1.31`, `1.31`. The phase of a feature changes by minor version (D24).
_VERSION = re.compile(r"v?(\d+)\.(\d+)(?:\.\d+)?", re.IGNORECASE)

Minor = tuple[int, int]


# --- 6.1.1 versions ----------------------------------------------------------------------------

def minor_version(text: str) -> str:
    """The minor version a text names: "v1.31.4" → "1.31". Anything else is a caller's bug."""
    match = _VERSION.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"{text!r} is not a Kubernetes version (expected the form 1.31, v1.31 or v1.31.4)")
    return f"{int(match[1])}.{int(match[2])}"


def _key(version: str) -> Minor:
    """For comparisons: as numbers, so 1.9 < 1.31 (as text, "1.9" > "1.31")."""
    major, minor = minor_version(version).split(".")
    return int(major), int(minor)


# --- 6.1.2 facts -------------------------------------------------------------------------------

def version_facts(chunks: Iterable[Chunk], cluster_version: str | None, docs_version: str) -> tuple[VersionFact, ...]:
    """One fact per feature state of each chunk, in the order of the chunks and of their states,
    plus one for a chunk that has only its page's minimum version."""
    cluster = None if cluster_version is None else minor_version(cluster_version)
    docs = minor_version(docs_version)
    facts: list[VersionFact] = []
    for chunk in chunks:
        states: Sequence[FeatureState | None] = chunk.feature_states or ([None] if chunk.min_version else [])
        facts.extend(_fact(chunk, state, cluster, docs) for state in states)
    return tuple(facts)


def _fact(chunk: Chunk, state: FeatureState | None, cluster: str | None, docs: str) -> VersionFact:
    stages = state.stages if state else ()
    removed = bool(state and state.removed)
    phase: Phase | None = None if state is None else "unknown" if cluster is None else _phase(state, cluster)
    return VersionFact(
        chunk_id=chunk.chunk_id,
        gate=state.gate if state else None,
        stages=stages,
        removed=removed,
        min_version=chunk.min_version,
        cluster=cluster,
        docs_version=docs,
        phase_at_cluster=phase,
        relation=_relation(state, phase, chunk.min_version, cluster, docs),
    )


def _phase(state: FeatureState, cluster: str) -> Phase:
    at = _key(cluster)
    first, last = state.stages[0], state.stages[-1]
    if state.source == "inline":
        # One stage and a "since": nothing is known before it (D7).
        return first if at >= _key(first.from_version) else "unknown"
    if at < _key(first.from_version):
        return "absent"
    for stage in state.stages:
        if _key(stage.from_version) <= at and (stage.to_version is None or at <= _key(stage.to_version)):
            return stage
    if state.removed and last.to_version is not None and at > _key(last.to_version):
        return "removed"
    return "unknown"                                    # between two stages: the source says nothing


def _relation(
    state: FeatureState | None, phase: Phase | None, min_version: str | None, cluster: str | None, docs: str
) -> Relation:
    if cluster is None:
        return "unknown"
    at = _key(cluster)
    if phase == "absent" or (min_version and at < _key(min_version)):
        return "older"
    if state and state.source == "inline" and phase == "unknown":
        return "older"                                  # the inline stage starts after the cluster
    if phase == "unknown":
        return "unknown"                                # a gap in the history
    if phase == "removed" or at > _key(docs):
        return "newer"                                  # D23, D22
    return "ok"


# --- 6.1.3 claims ------------------------------------------------------------------------------
# Two kinds of claim, as the text has two forms (``describe``): when a stage began ("beta since
# v1.34"), and the stage at the user's cluster ("in your cluster, v1.35, it is beta").

def history_claim_supported(stage: StageName, version: str, facts: Iterable[VersionFact]) -> bool:
    """ "<stage> since <version>": a fact has that stage starting at that version. "Beta since v1.33"
    fails when beta started in 1.34, and so does "beta since v1.35", inside beta. The profile never
    supports a history (D17)."""
    claimed = minor_version(version)
    return any(known.stage == stage and known.from_version == claimed for fact in facts for known in fact.stages)


def cluster_claim_supported(stage: StageName, version: str, facts: Iterable[VersionFact]) -> bool:
    """ "In v1.35 it is beta": the fact's own phase at the cluster version (R2 rule 1). Never past the
    documented release (D22), where the documentation can't say what the cluster has."""
    claimed = minor_version(version)
    return any(
        isinstance(fact.phase_at_cluster, FeatureStage) and fact.phase_at_cluster.stage == stage
        and fact.cluster == claimed and not _past_docs(fact)
        for fact in facts
    )


def version_documented(version: str, facts: Iterable[VersionFact]) -> bool:
    """Is the version part of a fact's history or minimum? For a sentence that names several
    stages, which the guard checks version by version (D17). The cluster version is not history."""
    claimed = minor_version(version)
    return any(
        claimed in {fact.min_version, *(edge for stage in fact.stages for edge in (stage.from_version, stage.to_version))}
        for fact in facts
    )


def is_cluster_version(version: str, cluster_version: str | None) -> bool:
    """ "Your cluster runs v1.31.4": supported by the profile, and only as that, never as history."""
    return cluster_version is not None and minor_version(version) == minor_version(cluster_version)


# --- 6.1.4 text --------------------------------------------------------------------------------
# One form per meaning, so the LLM can't read a history as the cluster's state or the reverse:
#   "In your cluster (v1.35): beta"       the stage at the cluster's version
#   "In the documented release (v1.38):"  the stage at the documented release (D22)
#   "History: alpha since v1.32, ..."     when each stage began
#   "Documented: stable since v1.27"      an inline state: one stage, no history

def describe(fact: VersionFact) -> str:
    """The fact as one fixed English text: the only wording of it, for the prompt and the notices.

    It names only versions that are in the fact, the minor and not the patch (D24), and it says in
    words what the relation means: an older cluster reads "not available" or "can't be used".
    """
    parts = _feature_sentences(fact) if fact.stages else []
    if fact.min_version:
        parts.append(_minimum_sentence(fact))
    if fact.cluster is None:
        parts.append("Cluster version unknown: ask the user before assuming it is available.")
    elif _past_docs(fact):
        parts.append(
            f"Your cluster (v{fact.cluster}) is newer than the documentation (v{fact.docs_version}), "
            "which can't say what changed after it."
        )
    return " ".join(parts)


def _past_docs(fact: VersionFact) -> bool:
    """D22: the cluster is newer than the release the documentation describes."""
    return fact.cluster is not None and _key(fact.cluster) > _key(fact.docs_version)


def _feature_sentences(fact: VersionFact) -> list[str]:
    name = fact.gate or f"The feature in {fact.chunk_id}"
    if fact.gate is None:                               # inline: one stage, no history
        (only,) = fact.stages
        documented = f"Documented: {only.stage} since v{only.from_version}, with no earlier history."
        state = _inline_state(fact, only)
        return [f"{name}.", *([state] if state else []), documented]
    history = f"History: {_history(fact)}."
    if fact.phase_at_cluster == "removed":
        # No version of the cluster: past the documented release it would say what the docs can't (D22).
        last = fact.stages[-1]
        outcome = "Always on" if last.stage == "stable" else "Not available"
        history = f"History: {_history(fact, removal=False)}."
        return [f"{name}.", history, f"{outcome} since its gate was removed after v{last.to_version}."]
    state = _gate_state(fact)
    return [f"{name}.", *([state] if state else []), history]


def _at(fact: VersionFact) -> str:
    if _past_docs(fact):
        return f"In the documented release (v{fact.docs_version}):"
    return f"In your cluster (v{fact.cluster}):"


def _gate_state(fact: VersionFact) -> str | None:
    phase = fact.phase_at_cluster
    if fact.cluster is None:
        return None
    if phase == "absent":
        return f"{_at(fact)} not available."
    if not isinstance(phase, FeatureStage):
        return f"{_at(fact)} no stage in the documentation."
    text = f"{_at(fact)} {phase.stage}{_default(phase)}."
    documented = fact.documented
    if documented is not None and documented.stage != phase.stage:
        text += f" The documentation describes the {documented.stage} stage."
    return text


def _inline_state(fact: VersionFact, only: FeatureStage) -> str | None:
    if fact.cluster is None:
        return None
    if isinstance(fact.phase_at_cluster, FeatureStage):
        return f"{_at(fact)} {only.stage}."
    return f"{_at(fact)} can't be used as documented."


def _history(fact: VersionFact, *, removal: bool = True) -> str:
    """ "alpha since v1.32, beta since v1.34, stable since v1.38", and the removal when there was one."""
    text = ", ".join(f"{stage.stage} since v{stage.from_version}" for stage in fact.stages)
    last = fact.stages[-1]
    if removal and fact.removed and last.to_version:
        text += f", gate removed after v{last.to_version}"
    return text


def _default(stage: FeatureStage) -> str:
    if stage.default_enabled is None:
        return ""
    return ", enabled by default" if stage.default_enabled else ", disabled by default; it needs the feature gate"


def _minimum_sentence(fact: VersionFact) -> str:
    """Said in words whenever there is a cluster version: the LLM never compares the two itself."""
    needs = f"This task needs v{fact.min_version} or later"
    if fact.cluster is None or fact.min_version is None:
        return f"{needs}."
    if _key(fact.cluster) < _key(fact.min_version):
        return f"{needs}, and your cluster (v{fact.cluster}) is older: this task can't be used there."
    return f"{needs}; your cluster (v{fact.cluster}) meets it."
