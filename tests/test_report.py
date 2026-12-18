"""Ingestion report (step 4.4): what to read when Recall@5 is bad and the cause may be chunking."""

from pathlib import Path

from kube_assistant.ingestion.chunker import ChunkingSettings, chunk_pages
from kube_assistant.ingestion.parser import parse_page
from kube_assistant.ingestion.report import ReportSource, render_report
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import PageSource
from kube_assistant.ingestion.validation import BUILD_CHECKS, FeatureStateCheck, IngestionChecks, MinVersionCheck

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
CHECKS = IngestionChecks(
    label_documents=["docs/*.md"],
    feature_states=[FeatureStateCheck(page="task", gate="PodLevelResources")],
    min_versions=[MinVersionCheck(page="task", version="1.34")],
)


def _report() -> str:
    sources = {
        "task": (PageSource(path="content/en/docs/tasks/demo/task.md"), TASK),
        "concept": (PageSource(path="content/en/docs/concepts/demo/concept.md"), CONCEPT),
    }
    pages = [parse_page(source, text, SITE) for source, text in sources.values()]
    code = "```none\n" + "\n".join(f"line {n} of a long command output" for n in range(20)) + "\n```"
    chunks = chunk_pages(pages, SETTINGS)
    chunks.append(chunks[-1].model_copy(update={"chunk_id": "concept:restart-policy:1", "text": f"Concept › Restarts\n\n{code}"}))
    source = ReportSource(repository="kubernetes/website", commit="674d4748c5431a8aceea30e883d35d1c4b1dba48",
                          documents_minor="1.38", page_texts={slug: text for slug, (_, text) in sources.items()})
    return render_report(pages, chunks, SETTINGS, CHECKS, source, labels_checked=3)


def test_report_has_chunks_per_page_and_sizes() -> None:
    report = _report()
    assert "kubernetes/website@674d4748c543" in report and "v1.38" in report
    assert "| task | 2 | 2 |" in report             # sections, chunks
    assert "| concept | 2 | 3 |" in report
    assert "Characters per chunk (header included): min " in report


def test_report_counts_feature_states_and_shortcodes() -> None:
    report = _report()
    assert "2 of 5 chunks have feature states" in report
    assert "| PodLevelResources | 2 |" in report
    assert "| feature-state | 1 |" in report


def test_report_lists_chunks_over_the_embedder_limit() -> None:
    report = _report()
    assert "1 chunks over max_chars (400)" in report
    assert "`concept:restart-policy:1`" in report


def test_report_lists_the_validations_and_is_deterministic() -> None:
    report = _report()
    assert "3 labels checked in docs/*.md" in report
    assert report == _report()
    assert report.endswith("\n") and "\r" not in report


def test_report_counts_small_chunks_like_the_chunker() -> None:
    from kube_assistant.ingestion.chunker import undersize_chunks

    pages = [parse_page(PageSource(path="content/en/docs/tasks/demo/task.md"), TASK, SITE)]
    chunks = chunk_pages(pages, SETTINGS)
    tiny = chunks[-1].model_copy(update={"chunk_id": "task:steps:1", "text": "Task › A context header long enough to pass min_chars\n\nTiny."})
    assert len(tiny.text) >= SETTINGS.min_chars                  # only the body is small
    chunks.append(tiny)
    source = ReportSource("kubernetes/website", "674d4748c5431a8aceea30e883d35d1c4b1dba48", "1.38", {"task": TASK})
    report = render_report(pages, chunks, SETTINGS, CHECKS, source, labels_checked=1)
    assert undersize_chunks(chunks, SETTINGS) == ["task:steps:1"]
    assert "Under min_chars (60, body without the context header): 1." in report


def test_report_lists_every_build_check_from_the_same_list() -> None:
    report = _report()
    for check in BUILD_CHECKS:
        assert f"- **{check.name}**: {check.description}" in report
