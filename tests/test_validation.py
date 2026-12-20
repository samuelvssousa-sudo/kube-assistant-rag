"""Build checks (step 4.4): what must hold before the knowledge base is written.

Each test breaks one thing in an otherwise valid build and expects exactly that problem.
"""

from pathlib import Path

import pytest

from kube_assistant.ingestion.chunker import ChunkingSettings, chunk_pages
from kube_assistant.ingestion.parser import ParsedPage, parse_page
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import PageSource
from kube_assistant.ingestion.validation import (
    BUILD_CHECKS,
    FeatureStateCheck,
    IngestionChecks,
    MinVersionCheck,
    find_labels,
    load_ingestion_checks,
    validate,
)
from kube_assistant.schemas.chunk import Chunk

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "ingestion"
SITE = SiteData.from_directory(FIXTURES / "site")
SETTINGS = ChunkingSettings(max_chars=400, min_chars=60, overlap_chars=100)
TEXT = "A paragraph long enough to stand on its own as a chunk of the knowledge base."

TASK = (
    "---\ntitle: Task\nmin-kubernetes-server-version: 1.34\n---\n\n"
    '{{< feature-state feature_gate_name="PodLevelResources" >}}\n\n'
    f"{TEXT}\n\n## Steps\n\n{TEXT}\n"
)
CONCEPT = f"---\ntitle: Concept\n---\n\n{TEXT}\n\n## Restarts {{#restart-policy}}\n\n{TEXT}\n"
DOCUMENT = "Label `concept#restart-policy`, overview `task#_overview`, chunk `concept:restart-policy:0`.\n"


def _pages(task: str = TASK) -> list[ParsedPage]:
    return [
        parse_page(PageSource(path="content/en/docs/tasks/demo/task.md"), task, SITE),
        parse_page(PageSource(path="content/en/docs/concepts/demo/concept.md"), CONCEPT, SITE),
    ]


CHECKS = IngestionChecks(
    label_documents=["docs/*.md"],
    feature_states=[FeatureStateCheck(page="task", gate="PodLevelResources")],
    min_versions=[MinVersionCheck(page="task", version="1.34")],
)


def _problems(
    pages: list[ParsedPage] | None = None,
    chunks: list[Chunk] | None = None,
    documents: dict[str, str] | None = None,
    checks: IngestionChecks = CHECKS,
) -> list[str]:
    pages = _pages() if pages is None else pages
    chunks = chunk_pages(pages, SETTINGS) if chunks is None else chunks
    documents = {"docs/plan.md": DOCUMENT} if documents is None else documents
    return validate(pages, chunks, SETTINGS, checks, documents)


def test_a_valid_build_has_no_problems() -> None:
    assert _problems() == []


def test_every_page_must_have_chunks() -> None:
    chunks = [c for c in chunk_pages(_pages(), SETTINGS) if c.page_slug != "concept"]
    assert any("concept: no chunks" in p for p in _problems(chunks=chunks))


def test_chunk_ids_must_be_unique() -> None:
    chunks = chunk_pages(_pages(), SETTINGS)
    assert any("duplicate chunk_id task:_overview:0" in p for p in _problems(chunks=[*chunks, chunks[0]]))


def test_a_chunk_must_have_text_after_its_header() -> None:
    chunks = chunk_pages(_pages(), SETTINGS)
    empty = chunks[0].model_copy(update={"text": "Task\n\n  "})
    assert any("task:_overview:0: no text after the context header" in p for p in _problems(chunks=[empty, *chunks[1:]]))


def test_a_chunk_over_the_maximum_fails_unless_one_code_block_is() -> None:
    chunks = chunk_pages(_pages(), SETTINGS)
    prose = chunks[0].model_copy(update={"text": "Task\n\n" + "word " * 100})
    assert any("task:_overview:0: 506 characters" in p for p in _problems(chunks=[prose, *chunks[1:]]))
    code = "```none\n" + "\n".join(f"line {n} of a long command output" for n in range(20)) + "\n```"
    allowed = chunks[0].model_copy(update={"text": f"Task\n\n{code}"})
    assert _problems(chunks=[allowed, *chunks[1:]]) == []         # D12 (b): kept whole, reported


def test_an_introduction_glued_to_code_blocks_is_one_unit_kept_whole() -> None:
    # Real case (debug-service, iptables mode): an intro, a command block and its output block
    # with no blank line between them. No block alone is over the limit; the unit is.
    command = "```shell\niptables-save | grep hostnames\n```"
    output = "```none\n" + "\n".join(f"-A KUBE-SEP-{n:02d} -j MARK --set-xmark 0x4000" for n in range(7)) + "\n```"
    text = f"Task\n\nIn iptables mode, you should see something like this:\n\n{command}\n{output}"
    chunks = chunk_pages(_pages(), SETTINGS)
    glued = chunks[0].model_copy(update={"text": text})
    assert len(text) > SETTINGS.max_chars and len(output) < SETTINGS.max_chars
    assert _problems(chunks=[glued, *chunks[1:]]) == []


def test_every_section_with_text_is_in_exactly_one_chunk() -> None:
    chunks = chunk_pages(_pages(), SETTINGS)
    missing = [c for c in chunks if c.section_anchors != ["restart-policy"]]
    assert any("concept#restart-policy: in no chunk" in p for p in _problems(chunks=missing))


def test_the_feature_state_check_fails_when_the_gate_is_missing() -> None:
    task = TASK.replace('{{< feature-state feature_gate_name="PodLevelResources" >}}\n\n', "")
    problems = _problems(pages=_pages(task))
    assert any("task:_overview:0: no feature state for gate PodLevelResources" in p for p in problems)


def test_the_feature_state_check_can_target_one_section() -> None:
    checks = CHECKS.model_copy(update={"feature_states": [
        FeatureStateCheck(page="concept", section="restart-policy", gate="PodLevelResources")
    ]})
    assert any("concept:restart-policy:0: no feature state" in p for p in _problems(checks=checks))


def test_a_check_on_a_section_that_does_not_exist_fails() -> None:
    checks = CHECKS.model_copy(update={"feature_states": [
        FeatureStateCheck(page="concept", section="nope", gate="PodLevelResources")
    ]})
    assert any("concept#nope: no chunk to check" in p for p in _problems(checks=checks))


def test_the_min_version_check() -> None:
    task = TASK.replace("min-kubernetes-server-version: 1.34\n", "")
    assert any("task: min_version is None, expected 1.34" in p for p in _problems(pages=_pages(task)))


# --- labels in the documents (evaluation §3) --------------------------------------------------

def test_labels_and_chunk_ids_in_documents_must_exist() -> None:
    documents = {"docs/plan.md": DOCUMENT + "\nA typo: `concept#container-restart-policy` and `task:nope:0`.\n"}
    problems = _problems(documents=documents)
    assert any("docs/plan.md:3: concept#container-restart-policy: no such section" in p for p in problems)
    assert any("docs/plan.md:3: task:nope:0: no such chunk" in p for p in problems)


def test_a_chunk_id_must_exist_as_a_chunk_id_not_only_as_an_anchor() -> None:
    # `restart-policy` exists, but it has one chunk: part 7 doesn't.
    documents = {"docs/plan.md": DOCUMENT + "`concept:restart-policy:7`\n"}
    assert any("docs/plan.md:2: concept:restart-policy:7: no such chunk" in p for p in _problems(documents=documents))


def test_a_chunk_id_of_a_merged_section_starts_with_the_first_anchor() -> None:
    # A small leaf merged backward: its chunk is `concept:restarts:0`, never `concept:tail:0`.
    concept = CONCEPT + "\n## Tail\n\nShort.\n"
    pages = [_pages()[0], parse_page(PageSource(path="content/en/docs/concepts/demo/concept.md"), concept, SITE)]
    chunks = chunk_pages(pages, SETTINGS)
    assert ["restart-policy", "tail"] in [c.section_anchors for c in chunks]
    documents = {"docs/plan.md": DOCUMENT + "`concept#tail` is a valid label, `concept:tail:0` is no chunk\n"}
    problems = _problems(pages=pages, documents=documents)
    assert [p for p in problems if "concept" in p] == ["docs/plan.md:2: concept:tail:0: no such chunk"]


def test_a_label_item_of_a_golden_set_must_name_a_known_page() -> None:
    items = "relevant:\n  - concept#restart-policy\n  - concpet#restart-policy\n"
    documents = {"docs/plan.md": DOCUMENT, "evals/datasets/golden.yaml": items}
    assert _problems(documents=documents) == ["evals/datasets/golden.yaml:3: concpet#restart-policy: no such page"]
    # In prose, `other#x` may be anything.
    assert _problems(documents={"docs/plan.md": DOCUMENT + items}) == []


def test_a_legacy_anchor_is_not_a_label() -> None:
    task = TASK.replace("## Steps\n", '<a id="old-steps" />\n\n## Steps\n')
    documents = {"docs/plan.md": DOCUMENT + "`task#old-steps`\n"}
    assert any("task#old-steps: no such section" in p for p in _problems(pages=_pages(task), documents=documents))


def test_documents_without_labels_fail_instead_of_checking_nothing() -> None:
    assert any("no page#section label" in p for p in _problems(documents={"docs/plan.md": "Nothing here.\n"}))


def test_find_labels_ignores_urls_and_other_words() -> None:
    text = (
        "`concept#restart-policy` and concept:restart-policy:0, "
        "https://kubernetes.io/docs/concepts/demo/concept/#restart-policy, other-concept#x, concept#\n"
    )
    assert [(label.page, label.anchor) for label in find_labels("doc.md", text, {"concept", "task"})] == [
        ("concept", "restart-policy"), ("concept", "restart-policy")
    ]


def test_all_problems_are_reported_together() -> None:
    task = TASK.replace("min-kubernetes-server-version: 1.34\n", "")
    task = task.replace('{{< feature-state feature_gate_name="PodLevelResources" >}}\n\n', "")
    assert len(_problems(pages=_pages(task))) >= 3


def test_the_committed_checks_load_and_target_uc5() -> None:
    checks = load_ingestion_checks(REPO_ROOT / "config" / "ingestion-checks.yaml")
    assert ("assign-pod-level-resources", "PodLevelResources") in {(c.page, c.gate) for c in checks.feature_states}
    assert [(c.page, c.version) for c in checks.min_versions] == [("assign-pod-level-resources", "1.34")]


def test_every_build_check_has_a_unique_name_and_a_description() -> None:
    names = [check.name for check in BUILD_CHECKS]
    assert len(names) == len(set(names)) >= 8
    assert all(check.description.endswith(".") for check in BUILD_CHECKS)


def test_validate_runs_exactly_the_listed_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    # One source: a check that isn't in BUILD_CHECKS doesn't run, so the report can't miss one.
    from kube_assistant.ingestion import validation

    only = validation.Check("always-fails", "Fails for the test.", lambda build: ["it failed"])
    monkeypatch.setattr(validation, "BUILD_CHECKS", (only,))
    assert _problems() == ["it failed"]


def test_unknown_check_fields_are_refused() -> None:
    with pytest.raises(ValueError):
        IngestionChecks(label_documents=["docs/*.md"], typo=[])
