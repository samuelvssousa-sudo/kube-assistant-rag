"""Two-phase snapshot fetch: the 13 pages, then every file their shortcodes reference.

The dependencies are discovered from the pages, never listed by hand, and a reference to a file
that doesn't exist fails the whole fetch. A fake repository in memory stands in for GitHub.
"""

import hashlib
from pathlib import Path

import pytest
import yaml

from kube_assistant.ingestion.snapshot import (
    API_REFERENCE_DIR,
    EXAMPLES_DIR,
    FEATURE_GATES_DIR,
    GLOSSARY_DIR,
    I18N_PATH,
    INCLUDES_DIR,
    SITE_CONFIG_PATH,
    FeatureGateMismatch,
    KnowledgeBaseSource,
    MissingFiles,
    PageSource,
    UnknownShortcode,
    VersionMismatch,
    build_snapshot,
    load_knowledge_base_source,
    load_manifest,
    render_manifest,
)
from kube_assistant.schemas.release import KubernetesRelease, load_kubernetes_release

REPO_ROOT = Path(__file__).resolve().parents[1]
RELEASE = KubernetesRelease(version=1, minor="1.38", tag="v1.38.0")
COMMIT = "674d4748c5431a8aceea30e883d35d1c4b1dba48"
COMMIT_DATE = "2026-12-17T14:19:59Z"
PAGE = "content/en/docs/concepts/demo/demo-page.md"
OTHER_PAGE = "content/en/docs/tasks/demo/other-page.md"


def _source(*paths: str) -> KnowledgeBaseSource:
    return KnowledgeBaseSource(
        version=1,
        repository="kubernetes/website",
        commit=COMMIT,
        pages=[PageSource(path=path) for path in paths],
    )


def _repo(**files: str) -> dict[str, str]:
    """A minimal site: the config that documents 1.38, plus the given files."""
    base = {SITE_CONFIG_PATH: '[params]\nlatest = "v1.38"\nversion = "v1.38"\n'}
    base.update({path.replace("__", "/"): text for path, text in files.items()})
    return base


def _fetcher(repo: dict[str, str]):
    calls: list[str] = []

    def fetch(path: str) -> bytes | None:
        calls.append(path)
        text = repo.get(path)
        return None if text is None else text.encode("utf-8")

    fetch.calls = calls  # type: ignore[attr-defined]
    return fetch


def _build(repo: dict[str, str], *pages: str):
    return build_snapshot(_source(*(pages or (PAGE,))), RELEASE, _fetcher(repo), COMMIT_DATE)


def _entry(snapshot, path: str):
    return next(entry for entry in snapshot.manifest.files if entry.path == path)


# --- phase 1 and 2 -----------------------------------------------------------------------------

def test_a_page_without_shortcodes_needs_only_the_site_config() -> None:
    snapshot = _build({**_repo(), PAGE: "# Title\n\nPlain text.\n"})
    assert sorted(snapshot.files) == sorted([PAGE, SITE_CONFIG_PATH])
    assert _entry(snapshot, PAGE).role == "page"
    assert _entry(snapshot, SITE_CONFIG_PATH).role == "site"


def test_code_sample_pulls_the_example_file() -> None:
    example = f"{EXAMPLES_DIR}/pods/probe/exec-liveness.yaml"
    repo = {**_repo(), PAGE: '{{% code_sample file="pods/probe/exec-liveness.yaml" %}}', example: "kind: Pod\n"}
    snapshot = _build(repo)
    entry = _entry(snapshot, example)
    assert entry.role == "dependency"
    assert entry.referenced_by == (PAGE,)
    assert entry.shortcodes == ("code_sample",)
    assert snapshot.files[example] == b"kind: Pod\n"


def test_every_dependency_kind_is_resolved() -> None:
    page = "\n".join([
        '{{< include "task-tutorial-prereqs.md" >}} {{< version-check >}}',
        '{{< glossary_tooltip term_id="node" >}}',
        '{{< glossary_definition term_id="service" length="short" >}}',
        '{{< feature-state feature_gate_name="PodLevelResources" >}}',
        '## {{% heading "whatsnext" %}}',
        "In Kubernetes {{< skew currentVersion >}}.",
    ])
    repo = {
        **_repo(),
        PAGE: page,
        f"{INCLUDES_DIR}/task-tutorial-prereqs.md": "You need a cluster.\n",
        f"{GLOSSARY_DIR}/node.md": "---\ntitle: Node\n---\nA machine.\n",
        f"{GLOSSARY_DIR}/service.md": "---\ntitle: Service\n---\nA method.\n",
        f"{FEATURE_GATES_DIR}/PodLevelResources.md": "---\ntitle: PodLevelResources\nstages: []\n---\n",
        I18N_PATH: '[whatsnext_heading]\nother = "What\'s next"\n',
    }
    snapshot = _build(repo)
    assert set(snapshot.files) == set(repo)
    assert _entry(snapshot, I18N_PATH).shortcodes == ("heading", "version-check")


def test_glossary_terms_match_case_insensitively() -> None:
    # Found by the first real fetch: Hugo's `GetMatch` ignores case, and the source writes
    # `term_id="StatefulSet"` for the file `statefulset.md` (every glossary file is lowercase).
    repo = {
        **_repo(),
        PAGE: '{{< glossary_tooltip text="StatefulSets" term_id="StatefulSet" >}}',
        f"{GLOSSARY_DIR}/statefulset.md": "---\ntitle: StatefulSet\n---\nManages stateful apps.\n",
    }
    assert f"{GLOSSARY_DIR}/statefulset.md" in _build(repo).files


def test_dependencies_of_dependencies_are_followed() -> None:
    # A glossary definition is rendered with its own tooltips: their terms are needed too.
    repo = {
        **_repo(),
        PAGE: '{{< glossary_definition term_id="service" length="short" >}}',
        f"{GLOSSARY_DIR}/service.md": '---\ntitle: Service\n---\nRuns as {{< glossary_tooltip text="Pods" term_id="pod" >}}.\n',
        f"{GLOSSARY_DIR}/pod.md": "---\ntitle: Pod\n---\nThe smallest unit.\n",
    }
    snapshot = _build(repo)
    assert _entry(snapshot, f"{GLOSSARY_DIR}/pod.md").referenced_by == (f"{GLOSSARY_DIR}/service.md",)


def test_api_reference_pulls_the_reference_page() -> None:
    # Its link text without `text=` is the page's `api_metadata.kind` (found while writing the parser).
    reference = f"{API_REFERENCE_DIR}/apps/deployment-v1.md"
    repo = {**_repo(), PAGE: '{{< api-reference page="apps/deployment-v1" >}}', reference: "---\ntitle: D\n---\n"}
    assert _entry(_build(repo), reference).shortcodes == ("api-reference",)


def test_files_read_only_for_their_front_matter_are_not_scanned() -> None:
    # A gate's description and a generated API page are never rendered: their shortcodes don't matter.
    gate = f"{FEATURE_GATES_DIR}/PodLevelResources.md"
    reference = f"{API_REFERENCE_DIR}/apps/deployment-v1.md"
    repo = {
        **_repo(),
        PAGE: '{{< feature-state feature_gate_name="PodLevelResources" >}} {{< api-reference page="apps/deployment-v1" >}}',
        gate: '---\ntitle: PodLevelResources\n---\n{{< glossary_tooltip term_id="not-fetched" >}} {{< anything >}}',
        reference: "---\ntitle: D\n---\n{{< whatever >}}",
    }
    assert set(_build(repo).files) == {SITE_CONFIG_PATH, PAGE, gate, reference}


def test_a_file_shared_by_two_pages_is_fetched_once() -> None:
    example = f"{EXAMPLES_DIR}/configmap/configmaps.yaml"
    sample = '{{% code_sample file="configmap/configmaps.yaml" %}}'
    repo = {**_repo(), PAGE: sample, OTHER_PAGE: sample, example: "kind: ConfigMap\n"}
    fetch = _fetcher(repo)
    snapshot = build_snapshot(_source(PAGE, OTHER_PAGE), RELEASE, fetch, COMMIT_DATE)
    assert fetch.calls.count(example) == 1
    assert _entry(snapshot, example).referenced_by == (PAGE, OTHER_PAGE)


def test_example_files_are_not_scanned_for_shortcodes() -> None:
    # Examples are data (YAML may hold Go templates); only Markdown is rendered by Hugo.
    example = f"{EXAMPLES_DIR}/x.yaml"
    repo = {**_repo(), PAGE: '{{% code_sample file="x.yaml" %}}', example: "v: {{< whatever >}}\n"}
    assert example in _build(repo).files


def test_shortcodes_without_files_add_nothing() -> None:
    page = '{{< note >}}x{{< /note >}} {{< caution >}}y{{< /caution >}} {{< tabs name="t" >}}{{% tab name="AWS" %}}z{{% /tab %}}{{< /tabs >}}'
    page += ' {{< alert color="info" title="Note" >}}w{{< /alert >}} {{< warning >}}v{{< /warning >}}'
    page += ' {{< figure src="/images/docs/pod.svg" caption="c" >}} {{< feature-state for_k8s_version="v1.29" state="beta" >}}'
    assert sorted(_build({**_repo(), PAGE: page}).files) == sorted([PAGE, SITE_CONFIG_PATH])


# --- failures ----------------------------------------------------------------------------------

def test_a_missing_page_fails() -> None:
    with pytest.raises(MissingFiles) as error:
        _build(_repo())
    assert error.value.missing == {PAGE: ("(knowledge base source)",)}


def test_every_missing_reference_is_reported_at_once() -> None:
    page = '{{% code_sample file="a.yaml" %}}\n{{< glossary_tooltip term_id="nope" >}}'
    with pytest.raises(MissingFiles) as error:
        _build({**_repo(), PAGE: page})
    assert error.value.missing == {
        f"{EXAMPLES_DIR}/a.yaml": (PAGE,),
        f"{GLOSSARY_DIR}/nope.md": (PAGE,),
    }
    assert "a.yaml" in str(error.value) and PAGE in str(error.value)


def test_an_unknown_shortcode_fails() -> None:
    # It may carry content (like glossary_definition does): never skip it silently.
    with pytest.raises(UnknownShortcode, match=r"demo-page\.md:3: unknown shortcode .mermaid."):
        _build({**_repo(), PAGE: "a\nb\n{{< mermaid >}}graph{{< /mermaid >}}"})


def test_a_feature_gate_file_must_declare_that_gate() -> None:
    # Hugo matches the gate by the file's `title`, not by its name.
    repo = {
        **_repo(),
        PAGE: '{{< feature-state feature_gate_name="PodLevelResources" >}}',
        f"{FEATURE_GATES_DIR}/PodLevelResources.md": "---\ntitle: SomethingElse\n---\n",
    }
    with pytest.raises(FeatureGateMismatch):
        _build(repo)


def test_the_site_must_document_the_project_release() -> None:
    repo = {**_repo(), SITE_CONFIG_PATH: '[params]\nlatest = "v1.39"\n', PAGE: "text"}
    with pytest.raises(VersionMismatch, match=r"v1\.39.*1\.38"):
        _build(repo)


@pytest.mark.parametrize(
    "reference",
    [
        '{{% code_sample file="../../../secrets.yaml" %}}',
        '{{% code_sample file="/etc/passwd" %}}',
        '{{< include "../docs/other.md" >}}',
        '{{< glossary_tooltip term_id="a/b" >}}',
    ],
)
def test_references_cannot_leave_their_directory(reference: str) -> None:
    with pytest.raises(ValueError, match="outside"):
        _build({**_repo(), PAGE: reference})


@pytest.mark.parametrize("missing_argument", ["{{% code_sample %}}", "{{< include >}}", "{{< glossary_tooltip >}}"])
def test_a_reference_without_its_argument_fails(missing_argument: str) -> None:
    with pytest.raises(ValueError, match="missing"):
        _build({**_repo(), PAGE: missing_argument})


# --- manifest ----------------------------------------------------------------------------------

def test_manifest_records_source_hashes_and_release() -> None:
    repo = {**_repo(), PAGE: "text\n"}
    snapshot = _build(repo)
    manifest = snapshot.manifest
    assert (manifest.repository, manifest.commit, manifest.documents_minor) == ("kubernetes/website", COMMIT, "1.38")
    assert manifest.commit_date == COMMIT_DATE
    assert manifest.raw_url == f"https://raw.githubusercontent.com/kubernetes/website/{COMMIT}/{{path}}"
    assert _entry(snapshot, PAGE).sha256 == hashlib.sha256(b"text\n").hexdigest()


def test_manifest_rendering_is_deterministic_and_round_trips() -> None:
    repo = {**_repo(), PAGE: '{{% code_sample file="b.yaml" %}}{{% code_sample file="a.yaml" %}}',
            f"{EXAMPLES_DIR}/a.yaml": "a", f"{EXAMPLES_DIR}/b.yaml": "b"}
    text = render_manifest(_build(repo).manifest)
    assert text == render_manifest(_build(repo).manifest)
    paths = [entry["path"] for entry in yaml.safe_load(text)["files"]]
    assert paths == sorted(paths)


# --- the real source list ----------------------------------------------------------------------

def test_the_knowledge_base_source_has_the_13_scope_pages() -> None:
    source = load_knowledge_base_source(REPO_ROOT / "config" / "knowledge-base.yaml")
    assert len(source.pages) == 13
    by_slug = {page.slug: page for page in source.pages}
    assert by_slug["pod-lifecycle"].url == "https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/"
    assert by_slug["debug-running-pod"].url == (
        "https://kubernetes.io/docs/tasks/debug/debug-application/debug-running-pod/"
    )


@pytest.mark.parametrize(
    ("description", "change"),
    [
        ("short commit", {"commit": "674d474"}),
        ("branch instead of commit", {"commit": "main"}),
        ("duplicate page", {"pages": [{"path": PAGE}, {"path": PAGE}]}),
        ("page outside the docs", {"pages": [{"path": "content/en/blog/post.md"}]}),
        ("not a Markdown page", {"pages": [{"path": "content/en/docs/a/b.html"}]}),
        ("unknown key", {"branch": "main"}),
    ],
)
def test_invalid_source_lists_are_rejected(description: str, change: dict) -> None:
    raw = {"version": 1, "repository": "kubernetes/website", "commit": COMMIT, "pages": [{"path": PAGE}]}
    raw.update(change)
    with pytest.raises(ValueError):
        KnowledgeBaseSource.model_validate(raw)


def test_the_committed_manifest_documents_the_project_release() -> None:
    manifest_path = REPO_ROOT / "data" / "snapshot" / "manifest.yaml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    release = load_kubernetes_release(REPO_ROOT / "config" / "kubernetes-release.yaml")
    source = load_knowledge_base_source(REPO_ROOT / "config" / "knowledge-base.yaml")
    assert manifest["documents_minor"] == release.minor
    assert manifest["commit"] == source.commit
    pages = {entry["path"] for entry in manifest["files"] if entry["role"] == "page"}
    assert pages == {page.path for page in source.pages}


@pytest.mark.parametrize("bad_date", ["2026-12-17", "yesterday", "2026-12-17 14:19:59"])
def test_the_commit_date_must_be_an_iso_utc_timestamp(bad_date: str) -> None:
    with pytest.raises(ValueError):
        build_snapshot(_source(PAGE), RELEASE, _fetcher({**_repo(), PAGE: "x"}), bad_date)


def test_a_rendered_manifest_loads_back_unchanged(tmp_path) -> None:
    manifest = _build({**_repo(), PAGE: "# Title\n\nPlain text.\n"}).manifest
    path = tmp_path / "manifest.yaml"
    path.write_text(render_manifest(manifest), encoding="utf-8")
    assert load_manifest(path) == manifest
