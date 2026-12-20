"""R2 version facts (rules/version_facts.py): the phase of a feature at the user's cluster version.

Written before the code. The answer key is the `version_facts` of evals/datasets/guard.yaml, which
were written by hand from the spec; the synthetic histories cover each row of the phase table and
its edges.
"""

import re
from pathlib import Path

import pytest

from kube_assistant.evals.guard_cases import load_guard_dataset
from kube_assistant.rules.version_facts import (
    cluster_claim_supported,
    describe,
    history_claim_supported,
    is_cluster_version,
    minor_version,
    version_documented,
    version_facts,
)
from kube_assistant.schemas.chunk import Chunk, FeatureStage, FeatureState
from kube_assistant.schemas.release import load_kubernetes_release
from kube_assistant.schemas.version_fact import VersionFact

ROOT = Path(__file__).resolve().parents[1]
DOCS = load_kubernetes_release(ROOT / "config" / "kubernetes-release.yaml").minor
ANSWER_KEY = load_guard_dataset(ROOT / "evals" / "datasets" / "guard.yaml").version_facts


def _stage(stage: str, start: str, end: str | None = None, enabled: bool | None = False) -> FeatureStage:
    return FeatureStage(stage=stage, from_version=start, to_version=end, default_enabled=enabled)


GATE = FeatureState(source="gate", gate="Example", stages=(
    _stage("alpha", "1.20", "1.22"), _stage("beta", "1.23", "1.25", True), _stage("stable", "1.26", None, True),
))
REMOVED_AFTER_STABLE = FeatureState(source="gate", gate="Graduated", removed=True, stages=(
    _stage("alpha", "1.10", "1.11"), _stage("beta", "1.12", "1.14", True), _stage("stable", "1.15", "1.17", True),
))
REMOVED_AFTER_ALPHA = FeatureState(source="gate", gate="Dropped", removed=True, stages=(_stage("alpha", "1.20", "1.21"),))
WITH_GAP = FeatureState(source="gate", gate="Gap", stages=(
    _stage("alpha", "1.20", "1.21"), _stage("beta", "1.23", None, True),
))
ALPHA_ONLY = FeatureState(source="gate", gate="Young", stages=(_stage("alpha", "1.33"),))
INLINE = FeatureState(source="inline", stages=(FeatureStage(stage="stable", from_version="1.27"),))


def _chunk(*states: FeatureState, min_version: str | None = None, name: str = "a") -> Chunk:
    return Chunk(
        chunk_id=f"page:{name}:0", page_slug="page", url=f"https://kubernetes.io/docs/page/#{name}",
        section_anchors=[name], feature_states=list(states), min_version=min_version, text="x",
    )


def _fact(state: FeatureState | None, cluster: str | None, min_version: str | None = None) -> VersionFact:
    states = () if state is None else (state,)
    (fact,) = version_facts([_chunk(*states, min_version=min_version)], cluster, DOCS)
    return fact


def _phase(fact: VersionFact) -> str | None:
    phase = fact.phase_at_cluster
    return phase.stage if isinstance(phase, FeatureStage) else phase


# --- 6.1.0 (1): the answer key -----------------------------------------------------------------

@pytest.fixture(scope="module")
def chunks() -> dict[str, Chunk]:
    lines = (ROOT / "data" / "chunks.jsonl").read_text(encoding="utf-8").splitlines()
    return {chunk.chunk_id: chunk for chunk in map(Chunk.model_validate_json, lines)}


@pytest.mark.parametrize("name", ANSWER_KEY)
def test_real_chunks_give_exactly_the_facts_of_the_answer_key(name: str, chunks: dict[str, Chunk]) -> None:
    expected = ANSWER_KEY[name]
    assert version_facts([chunks[expected.chunk_id]], expected.cluster, DOCS) == (expected,)


def test_the_answer_key_covers_each_relation() -> None:
    assert {fact.relation for fact in ANSWER_KEY.values()} == {"older", "ok", "newer", "unknown"}


# --- 6.1.1 versions ----------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["v1.31.4", "1.31.4", "v1.31", "1.31", " V1.31 "])
def test_a_version_is_read_as_its_minor(text: str) -> None:
    assert minor_version(text) == "1.31"


@pytest.mark.parametrize("text", ["", "1", "v", "latest", "1.x", "1.31.4.5", "1.31-rc", "one.31"])
def test_an_invalid_version_is_an_explicit_error(text: str) -> None:
    with pytest.raises(ValueError, match="not a Kubernetes version"):
        minor_version(text)


def test_versions_compare_as_numbers() -> None:
    # As text, "1.9" > "1.31": the classic bug of this function.
    assert _phase(_fact(GATE, "1.9")) == "absent"
    assert _phase(_fact(GATE, "1.31")) == "stable"


@pytest.mark.parametrize("cluster", ["v1.31.4", "1.31.4", "v1.31", "1.31"])
def test_every_spelling_of_a_version_gives_the_same_fact(cluster: str) -> None:
    assert _fact(GATE, cluster) == _fact(GATE, "1.31")
    assert _fact(GATE, cluster).cluster == "1.31"         # D24: the fact keeps the minor


def test_an_invalid_cluster_version_is_refused() -> None:
    with pytest.raises(ValueError):
        version_facts([_chunk(GATE)], "latest", DOCS)


# --- 6.1.2 facts: each row of the table, and its edges -----------------------------------------

@pytest.mark.parametrize("state, cluster, phase, relation", [
    (GATE, None, "unknown", "unknown"),
    (GATE, "1.19", "absent", "older"),                 # before the first stage
    (GATE, "1.20", "alpha", "ok"),                     # exactly at from_version
    (GATE, "1.22", "alpha", "ok"),                     # exactly at to_version
    (GATE, "1.23", "beta", "ok"),
    (GATE, "1.26", "stable", "ok"),
    (GATE, "1.38", "stable", "ok"),                    # the documented release itself
    (GATE, "1.40", "stable", "newer"),                 # D22: newer than the documentation
    (REMOVED_AFTER_STABLE, "1.17", "stable", "ok"),
    (REMOVED_AFTER_STABLE, "1.18", "removed", "newer"),  # D23: after the end of the last stage
    (REMOVED_AFTER_ALPHA, "1.30", "removed", "newer"),
    (WITH_GAP, "1.22", "unknown", "unknown"),          # between two stages: the source says nothing
    (INLINE, "1.27", "stable", "ok"),
    (INLINE, "1.31", "stable", "ok"),
    (INLINE, "1.26", "unknown", "older"),              # an earlier stage can't be ruled out
    (INLINE, None, "unknown", "unknown"),
    (INLINE, "1.40", "stable", "newer"),
], ids=lambda value: getattr(value, "gate", None) or str(value))
def test_the_phase_and_relation_at_the_cluster(state, cluster, phase, relation) -> None:
    fact = _fact(state, cluster)
    assert (_phase(fact), fact.relation) == (phase, relation)


def test_the_default_of_each_stage_comes_with_the_fact() -> None:
    fact = _fact(ALPHA_ONLY, "1.33")
    assert fact.phase_at_cluster == ALPHA_ONLY.stages[0] and fact.phase_at_cluster.default_enabled is False


@pytest.mark.parametrize("cluster, relation", [("1.30", "older"), ("1.34", "ok"), (None, "unknown")])
def test_a_page_minimum_makes_an_older_cluster_older_whatever_the_phase(cluster, relation) -> None:
    fact = _fact(GATE, cluster, min_version="1.34")
    assert fact.relation == relation
    assert _phase(fact) == ("stable" if cluster else "unknown")


@pytest.mark.parametrize("cluster, relation", [("1.33", "older"), ("1.34", "ok"), ("1.40", "newer"), (None, "unknown")])
def test_a_chunk_with_only_a_minimum_has_no_phase(cluster, relation) -> None:
    fact = _fact(None, cluster, min_version="1.34")
    assert (fact.phase_at_cluster, fact.relation, fact.stages, fact.gate) == (None, relation, (), None)


def test_one_fact_per_state_per_chunk_in_order() -> None:
    first, second, plain = _chunk(GATE, INLINE, name="a"), _chunk(ALPHA_ONLY, name="b"), _chunk(name="c")
    facts = version_facts([second, plain, first], "1.31", DOCS)
    assert [(fact.chunk_id, fact.gate) for fact in facts] == [
        ("page:b:0", "Young"), ("page:a:0", "Example"), ("page:a:0", None),
    ]


def test_the_same_input_gives_the_same_output() -> None:
    chunks = [_chunk(GATE, INLINE, name="a"), _chunk(REMOVED_AFTER_STABLE, min_version="1.12", name="b")]
    assert version_facts(chunks, "1.16", DOCS) == version_facts(list(chunks), "v1.16.2", DOCS)


def test_without_a_cluster_version_no_fact_claims_availability() -> None:
    states = [GATE, INLINE, REMOVED_AFTER_STABLE, WITH_GAP, ALPHA_ONLY]
    for fact in version_facts([_chunk(state, name=str(n)) for n, state in enumerate(states)], None, DOCS):
        assert (fact.phase_at_cluster, fact.relation) == ("unknown", "unknown")
        assert "ask the user" in describe(fact) and " available in" not in describe(fact)


def test_an_inline_state_never_gets_a_history() -> None:
    for cluster in ("1.20", "1.26", "1.27", "1.31", "1.40", None):
        fact = _fact(INLINE, cluster)
        assert fact.stages == INLINE.stages
        text = describe(fact)
        assert not {"alpha", "beta", "deprecated"} & set(re.findall(r"[a-z]+", text))
        assert set(re.findall(r"\d+\.\d+", text)) <= {"1.27", fact.cluster, fact.docs_version}


# --- 6.1.3 claims: two forms, two meanings ---------------------------------------------------

@pytest.mark.parametrize("stage, version, supported", [
    ("alpha", "v1.32", True),
    ("beta", "1.34", True),
    ("stable", "v1.38", True),
    ("beta", "v1.33", False),                          # the stage exists, the version too, not together
    ("beta", "1.35", False),                           # inside beta, but beta didn't start there
    ("stable", "1.34", False),
    ("deprecated", "1.34", False),
])
def test_a_history_claim_needs_the_stage_starting_at_that_version(stage, version, supported) -> None:
    # "beta since v1.34": when a stage began.
    assert history_claim_supported(stage, version, [ANSWER_KEY["pod-level-at-1.38"]]) is supported


def test_a_cluster_claim_is_the_phase_at_the_cluster_version() -> None:
    # "In your cluster (v1.35): beta": R2 rule 1. Not a history: beta didn't start in 1.35.
    fact = ANSWER_KEY["pod-level-at-1.35"]
    assert cluster_claim_supported("beta", "v1.35", [fact])
    assert not cluster_claim_supported("stable", "v1.35", [fact])
    assert not cluster_claim_supported("beta", "1.34", [fact])          # not the cluster's version
    assert not history_claim_supported("beta", "1.35", [fact])          # the ambiguity the two forms remove


def test_a_cluster_newer_than_the_documentation_supports_no_phase_claim() -> None:
    # D22: the documentation can't say what v1.40 has.
    fact = ANSWER_KEY["pod-level-at-1.40"]
    assert not cluster_claim_supported("stable", "1.40", [fact])
    assert "v1.40):" not in describe(fact)


def test_the_profile_never_supports_a_history() -> None:
    # The cluster runs 1.31 and the feature is absent there: "introduced as alpha in v1.31" is made up.
    fact = ANSWER_KEY["pod-level-at-1.31"]
    assert not history_claim_supported("alpha", "1.31", [fact])
    assert not cluster_claim_supported("alpha", "1.31", [fact])
    assert not history_claim_supported("alpha", "1.31", [])
    assert is_cluster_version("v1.31.4", "1.31") and not is_cluster_version("1.32", "1.31")
    assert not is_cluster_version("1.31", None)


def test_an_inline_state_supports_only_its_own_stage_and_start() -> None:
    fact = _fact(INLINE, "1.31")
    assert history_claim_supported("stable", "1.27", [fact]) and cluster_claim_supported("stable", "1.31", [fact])
    assert not history_claim_supported("alpha", "1.23", [fact]) and not history_claim_supported("beta", "1.26", [fact])


def test_a_version_alone_is_documented_when_a_fact_has_it() -> None:
    facts = [ANSWER_KEY["pod-level-at-1.31"]]
    assert all(version_documented(version, facts) for version in ("1.32", "1.33", "v1.34", "1.37", "1.38"))
    assert not version_documented("1.31", facts)        # the cluster's, not the history's
    assert not version_documented("1.36", facts)


# --- 6.1.4 text --------------------------------------------------------------------------------

def test_the_uc5_fact_reads_as_the_spec_says() -> None:
    assert describe(ANSWER_KEY["pod-level-at-1.31"]) == (
        "PodLevelResources. In your cluster (v1.31): not available. "
        "History: alpha since v1.32, beta since v1.34, stable since v1.38. "
        "This task needs v1.34 or later, and your cluster (v1.31) is older: this task can't be used there."
    )


@pytest.mark.parametrize("fact, words", [
    (lambda: _fact(ALPHA_ONLY, "1.33"), ["Young. In your cluster (v1.33): alpha, disabled by default; it needs the feature gate."]),
    (lambda: ANSWER_KEY["pod-level-at-1.35"], ["In your cluster (v1.35): beta, enabled by default", "describes the stable stage"]),
    (lambda: ANSWER_KEY["pod-level-at-1.38"], ["In your cluster (v1.38): stable, enabled by default"]),
    (lambda: ANSWER_KEY["pod-level-no-cluster"], ["Cluster version unknown: ask the user before assuming it is available."]),
    (lambda: ANSWER_KEY["pod-level-at-1.40"], ["In the documented release (v1.38): stable", "newer than the documentation (v1.38)"]),
    (lambda: ANSWER_KEY["grpc-probe-at-1.25"], ["Documented: stable since v1.27", "In your cluster (v1.25): can't be used as documented"]),
    (lambda: ANSWER_KEY["grpc-probe-at-1.31"], ["In your cluster (v1.31): stable.", "Documented: stable since v1.27"]),
    (lambda: _fact(REMOVED_AFTER_STABLE, "1.20"), ["removed after v1.17", "Always on since its gate was removed after v1.17."]),
    (lambda: _fact(REMOVED_AFTER_ALPHA, "1.30"), ["Not available since its gate was removed after v1.21."]),
    (lambda: _fact(WITH_GAP, "1.22"), ["In your cluster (v1.22): no stage in the documentation."]),
    (lambda: _fact(None, "1.33", min_version="1.34"), ["needs v1.34 or later, and your cluster (v1.33) is older"]),
], ids=["alpha-disabled", "other-phase", "documented", "unknown", "newer", "inline-older", "inline-ok",
        "removed-stable", "removed-alpha", "gap", "minimum-only"])
def test_each_kind_of_fact_has_its_sentence(fact, words: list[str]) -> None:
    text = describe(fact())
    for part in words:
        assert part in text


def test_the_reported_case_says_the_minimum_fails() -> None:
    # A stage that exists at the cluster, on a page whose minimum the cluster misses.
    state = FeatureState(source="gate", gate="H", stages=(_stage("alpha", "1.20", "1.23"), _stage("beta", "1.24", None, True)))
    assert describe(_fact(state, "1.30", min_version="1.34")).endswith(
        "This task needs v1.34 or later, and your cluster (v1.30) is older: this task can't be used there."
    )


def test_a_removed_gate_past_the_documentation_says_nothing_at_the_cluster_version() -> None:
    # D22 also for a removed gate: the removal is stated, not the cluster's version.
    text = describe(_fact(REMOVED_AFTER_STABLE, "1.40"))
    assert "Always on since its gate was removed after v1.17." in text and "v1.40):" not in text
    assert "newer than the documentation (v1.38)" in text


def _every_fact() -> list[VersionFact]:
    states = [GATE, REMOVED_AFTER_STABLE, REMOVED_AFTER_ALPHA, WITH_GAP, ALPHA_ONLY, INLINE, None]
    clusters = [None, *(f"1.{minor}" for minor in range(8, 42))]
    facts = [
        _fact(state, cluster, minimum)
        for state in states for cluster in clusters for minimum in (None, "1.24")
        if state is not None or minimum is not None
    ]
    return facts + list(ANSWER_KEY.values())


def test_the_text_and_the_relation_agree() -> None:
    # The LLM never does the arithmetic: an older cluster is said to be older, in words.
    for fact in _every_fact():
        text = describe(fact).lower()
        negative = "not available" in text or "can't be used" in text
        assert negative == (fact.relation == "older" or fact.phase_at_cluster == "removed" and "always on" not in text), text


def test_every_sentence_has_only_the_versions_of_its_own_fact() -> None:
    # R2 applied to the code: the text can't state a version the fact doesn't have.
    for fact in _every_fact():
        own = {fact.cluster, fact.min_version, fact.docs_version}
        own |= {version for stage in fact.stages for version in (stage.from_version, stage.to_version)}
        found = set(re.findall(r"\d+\.\d+", describe(fact)))
        assert found <= own, (fact, describe(fact))


def test_each_form_of_the_text_has_one_meaning() -> None:
    # "since vN": a stage began in N. "(vN):" after "In your cluster": the cluster's version.
    # "In the documented release (vN):": the docs' release. Nothing else names a version.
    for fact in _every_fact():
        text = describe(fact)
        starts = {(stage.stage, stage.from_version) for stage in fact.stages}
        for stage, version in re.findall(r"(alpha|beta|stable|deprecated) since v(\d+\.\d+)", text):
            assert (stage, version) in starts, text
        for version in re.findall(r"In your cluster \(v(\d+\.\d+)\)", text):
            assert version == fact.cluster and _minor(version) <= _minor(fact.docs_version), text   # D22
        assert not re.search(r"(alpha|beta|stable|deprecated) in v\d", text), text


def _minor(version: str) -> tuple[int, int]:
    major, minor = version.split(".")
    return int(major), int(minor)
