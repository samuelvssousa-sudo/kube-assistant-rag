"""`python -m kube_assistant.ingestion fetch [--check]`, end to end, without the network.

Done criterion of step 4.1: fetching twice gives the same manifest, and `--check` passes. Also:
a network failure never leaves a partial snapshot, and data/SOURCE.md carries the exact
attribution of the compliance requirements (docs/03-evaluation.md §5).
"""

import os
from pathlib import Path

import pytest

from kube_assistant.ingestion.attribution import ATTRIBUTION, LICENSE_URL
from kube_assistant.ingestion.cli import main
from kube_assistant.ingestion.snapshot import EXAMPLES_DIR, SITE_CONFIG_PATH

COMMIT = "674d4748c5431a8aceea30e883d35d1c4b1dba48"
COMMIT_DATE = "2026-12-17T14:19:59Z"
PAGE = "content/en/docs/concepts/demo/demo-page.md"
EXAMPLE = f"{EXAMPLES_DIR}/pods/demo.yaml"
REPO = {
    SITE_CONFIG_PATH: '[params]\nlatest = "v1.38"\n',
    PAGE: '---\ntitle: Demo\n---\nIntro.\n\n## Part\n\n{{% code_sample file="pods/demo.yaml" %}}\n',
    EXAMPLE: "apiVersion: v1\nkind: Pod\n",
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A project checkout with its two config files."""
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "kubernetes-release.yaml").write_text(
        'version: 1\nminor: "1.38"\ntag: v1.38.0\n', encoding="utf-8"
    )
    (tmp_path / "config" / "knowledge-base.yaml").write_text(
        f"version: 1\nrepository: kubernetes/website\ncommit: {COMMIT}\npages:\n  - path: {PAGE}\n",
        encoding="utf-8",
    )
    return tmp_path


def _run(root: Path, *argv: str, repo: dict[str, str] | None = None, fail_on: str | None = None) -> int:
    """Run the command with a fake GitHub. ``fail_on``: a path whose download raises a network error."""
    files = REPO if repo is None else repo

    def fetcher(repository: str, commit: str):
        assert (repository, commit) == ("kubernetes/website", COMMIT)

        def fetch(path: str) -> bytes | None:
            if path == fail_on:
                raise ConnectionError("network down")
            return files[path].encode("utf-8") if path in files else None

        return fetch

    return main(list(argv), root=root, fetcher=fetcher, commit_date=lambda repository, commit: COMMIT_DATE)


def _manifest(root: Path) -> bytes:
    return (root / "data" / "snapshot" / "manifest.yaml").read_bytes()


# --- the done criterion ------------------------------------------------------------------------

def test_fetching_twice_gives_the_same_manifest(root: Path) -> None:
    assert _run(root, "fetch") == 0
    first = _manifest(root)
    assert _run(root, "fetch") == 0
    assert _manifest(root) == first


def test_check_passes_after_a_fetch(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "fetch") == 0
    assert _run(root, "fetch", "--check") == 0
    assert "ok" in capsys.readouterr().out


def test_check_writes_nothing(root: Path) -> None:
    assert _run(root, "fetch", "--check") == 1      # nothing fetched yet: check fails...
    assert not (root / "data").exists()              # ...and creates nothing


# --- what the snapshot records -----------------------------------------------------------------

def test_files_and_manifest_are_written(root: Path) -> None:
    assert _run(root, "fetch") == 0
    snapshot = root / "data" / "snapshot"
    assert (snapshot / "files" / EXAMPLE).read_text(encoding="utf-8") == REPO[EXAMPLE]
    manifest = _manifest(root).decode("utf-8")
    for expected in (COMMIT, COMMIT_DATE, "documents_minor: '1.38'", PAGE, EXAMPLE):
        assert expected in manifest


def test_source_md_has_the_exact_attribution_and_the_origin(root: Path) -> None:
    assert _run(root, "fetch") == 0
    source = (root / "data" / "SOURCE.md").read_text(encoding="utf-8")
    assert ATTRIBUTION == "© 2026 The Kubernetes Authors | Documentation Distributed under CC BY 4.0"
    assert ATTRIBUTION in source and LICENSE_URL in source
    for expected in (COMMIT, COMMIT_DATE, "v1.38", "https://kubernetes.io/docs/concepts/demo/demo-page/"):
        assert expected in source
    # The changes made to the content (CC BY 4.0 asks to indicate them).
    for change in ("Conversion", "Chunking", "Cleanup"):
        assert change in source
    assert "registered trademark of The Linux Foundation" in source


# --- failures leave the previous snapshot untouched ---------------------------------------------

def test_a_network_failure_writes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "fetch", fail_on=EXAMPLE) == 1
    assert "network down" in capsys.readouterr().err
    assert not (root / "data").exists()


def test_a_failed_refetch_keeps_the_previous_snapshot(root: Path) -> None:
    assert _run(root, "fetch") == 0
    before = {path: path.read_bytes() for path in (root / "data").rglob("*") if path.is_file()}
    changed = {**REPO, PAGE: REPO[PAGE] + "\nNew text.\n"}
    assert _run(root, "fetch", repo=changed, fail_on=EXAMPLE) == 1
    after = {path: path.read_bytes() for path in (root / "data").rglob("*") if path.is_file()}
    assert after == before


def test_an_invalid_snapshot_writes_nothing(root: Path) -> None:
    broken = {**REPO, PAGE: '{{% code_sample file="pods/missing.yaml" %}}'}
    assert _run(root, "fetch", repo=broken) == 1
    assert not (root / "data").exists()


def test_no_staging_leftovers(root: Path) -> None:
    assert _run(root, "fetch") == 0
    assert _run(root, "fetch") == 0
    assert sorted(p.name for p in (root / "data").iterdir()) == ["SOURCE.md", "snapshot"]
    assert sorted(p.name for p in (root / "data" / "snapshot").iterdir()) == ["files", "manifest.yaml"]


# --- --check catches every kind of drift -------------------------------------------------------

def test_check_fails_when_a_local_file_was_edited(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "fetch") == 0
    (root / "data" / "snapshot" / "files" / EXAMPLE).write_text("tampered\n", encoding="utf-8")
    assert _run(root, "fetch", "--check") == 1
    assert EXAMPLE in capsys.readouterr().err


def test_check_fails_when_the_manifest_was_edited(root: Path) -> None:
    assert _run(root, "fetch") == 0
    path = root / "data" / "snapshot" / "manifest.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace(COMMIT_DATE, "2026-01-01T00:00:00Z"), encoding="utf-8")
    assert _run(root, "fetch", "--check") == 1


def test_check_fails_when_the_source_moved(root: Path) -> None:
    # Same commit, different bytes: impossible on GitHub, so it must be loud.
    assert _run(root, "fetch") == 0
    assert _run(root, "fetch", "--check", repo={**REPO, EXAMPLE: "kind: Changed\n"}) == 1


def test_check_without_local_files_compares_the_committed_texts(root: Path) -> None:
    # In CI the raw files are absent (not committed): manifest and SOURCE.md are still checked.
    assert _run(root, "fetch") == 0
    import shutil

    shutil.rmtree(root / "data" / "snapshot" / "files")
    assert _run(root, "fetch", "--check") == 0


# --- parse -------------------------------------------------------------------------------------

def test_parse_reports_every_page(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "fetch") == 0
    capsys.readouterr()
    assert _run(root, "parse") == 0
    out = capsys.readouterr().out
    assert "demo-page" in out and "2 sections" in out and "1 example" in out
    assert "ok: 1 pages parsed, no unknown shortcode" in out


def test_parse_without_a_snapshot_fails(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _run(root, "parse") == 1
    assert "fetch" in capsys.readouterr().err


def test_parse_stops_on_a_page_it_cannot_read(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # The fetch only checks shortcode names; pairing is the parser's job.
    repo = {**REPO, PAGE: REPO[PAGE] + "\n{{< note >}}\nNever closed.\n"}
    assert _run(root, "fetch", repo=repo) == 0
    assert _run(root, "parse") == 1
    assert "'note' is never closed" in capsys.readouterr().err


# --- the snapshot on disk must be the one the manifest describes ------------------------------

def _tamper(root: Path, path: str = PAGE) -> None:
    """What an editor saving a file by accident does: the bytes change, the manifest doesn't."""
    page = root / "data" / "snapshot" / "files" / path
    page.write_text(page.read_text(encoding="utf-8") + "\nAn extra line.\n", encoding="utf-8")


@pytest.mark.parametrize(
    "command", [["parse"], ["chunk", "--output", "data/experiments/chunks.jsonl"], ["build"]], ids=["parse", "chunk", "build"]
)
def test_every_command_that_reads_the_snapshot_refuses_a_changed_file(
    root: Path, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    _tamper(root)
    capsys.readouterr()
    assert _run(root, *command) == 1
    err = capsys.readouterr().err
    assert f"hash differs: {PAGE}" in err
    assert "python -m kube_assistant.ingestion fetch" in err
    assert not _chunks_file(root).exists() and not (root / "data" / "ingestion_report.md").exists()
    assert not (root / "data" / "experiments").exists()


def test_a_tampered_snapshot_keeps_the_previous_build(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    assert _run(root, "build") == 0
    before = (_chunks_file(root).read_bytes(), (root / "data" / "ingestion_report.md").read_bytes())
    _tamper(root)
    assert _run(root, "build") == 1
    assert (_chunks_file(root).read_bytes(), (root / "data" / "ingestion_report.md").read_bytes()) == before


def test_missing_and_extra_files_are_listed_together(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    files = root / "data" / "snapshot" / "files"
    (files / EXAMPLE).unlink()
    (files / "content" / "en" / "stray.md").write_text("x", encoding="utf-8")
    capsys.readouterr()
    assert _run(root, "build") == 1
    err = capsys.readouterr().err
    assert f"missing file: {EXAMPLE}" in err and "file not in the snapshot: content/en/stray.md" in err


def test_a_missing_manifest_is_refused(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    (root / "data" / "snapshot" / "manifest.yaml").unlink()
    capsys.readouterr()
    assert _run(root, "build") == 1
    assert "manifest" in capsys.readouterr().err


# --- chunk (step 4.3) --------------------------------------------------------------------------

CHUNKING = "version: 1\nmax_chars: 1500\nmin_chars: 200\noverlap_chars: 200\n"


def _chunks_file(root: Path) -> Path:
    return root / "data" / "chunks.jsonl"


EXPERIMENT_OUTPUT = Path("data") / "experiments" / "chunks.jsonl"


def _experiment(root: Path) -> Path:
    return root / EXPERIMENT_OUTPUT


def test_chunk_writes_the_same_experiment_file_twice(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    assert _run(root, "fetch") == 0
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 0
    first = _experiment(root).read_bytes()
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 0
    assert _experiment(root).read_bytes() == first
    out = capsys.readouterr().out
    assert "wrote 1 chunks from 1 pages to data/experiments/chunks.jsonl (sha256 " in out
    assert b'"chunk_id":"demo-page:_overview:0"' in first
    assert b"Example file: `pods/demo.yaml`" in first


def test_chunk_requires_an_output(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Only `build` writes the official artifacts, after its checks: `chunk` is for experiments.
    with pytest.raises(SystemExit) as error:
        _run(root, "chunk")
    assert error.value.code == 2
    assert "--output" in capsys.readouterr().err


def test_chunk_writes_under_data_experiments_and_creates_the_folder(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    assert _run(root, "fetch") == 0
    assert not (root / "data" / "experiments").exists()
    assert _run(root, "chunk", "--output", "data/experiments/x.jsonl") == 0
    assert (root / "data" / "experiments" / "x.jsonl").read_text(encoding="utf-8").startswith('{"chunk_id":')


# An allowlist, not a denylist: a typo in --output must never overwrite a file of the project.
@pytest.mark.parametrize(
    "output",
    [
        "data/snapshot/manifest.yaml",          # the proof of origin of the knowledge base
        "config/rules.yaml",                    # the R1 safety configuration
        "data/experiments/../chunks.jsonl",     # escapes the folder
        "data/chunks.jsonl",                    # the official artifacts: only `build` writes them
        "data/ingestion_report.md",
        "data/experiments",                     # the folder itself is not a file in it
    ],
)
def test_chunk_refuses_any_output_outside_data_experiments(
    root: Path, capsys: pytest.CaptureFixture[str], output: str
) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    (root / "config" / "rules.yaml").write_text("version: 1\n", encoding="utf-8")
    assert _run(root, "fetch") == 0
    protected = [root / "data" / "snapshot" / "manifest.yaml", root / "config" / "rules.yaml"]
    before = {path: path.read_bytes() for path in protected}
    capsys.readouterr()

    assert _run(root, "chunk", "--output", output) == 1
    assert f"error: --output must be under data/experiments/ (got {output})" in capsys.readouterr().err
    assert {path: path.read_bytes() for path in protected} == before          # byte for byte
    assert not _chunks_file(root).exists() and not (root / "data" / "ingestion_report.md").exists()


def _link_directory(link: Path, target: Path) -> None:
    """A symbolic link; on Windows without that privilege, a junction (which resolve() follows too)."""
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            raise
        import _winapi

        _winapi.CreateJunction(str(target), str(link))


def test_chunk_refuses_a_link_out_of_data_experiments(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # resolve() follows the link: data/experiments/config points to config/, so the file is there.
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    (root / "config" / "rules.yaml").write_text("version: 1\n", encoding="utf-8")
    assert _run(root, "fetch") == 0
    (root / "data" / "experiments").mkdir()
    _link_directory(root / "data" / "experiments" / "config", root / "config")
    assert _run(root, "chunk", "--output", "data/experiments/config/rules.yaml") == 1
    assert "must be under data/experiments/" in capsys.readouterr().err
    assert (root / "config" / "rules.yaml").read_text(encoding="utf-8") == "version: 1\n"


def test_chunk_without_a_snapshot_writes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 1
    assert "fetch" in capsys.readouterr().err
    assert not _experiment(root).exists()


def test_chunk_stops_on_a_page_it_cannot_read_and_keeps_the_old_file(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    assert _run(root, "fetch") == 0
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 0
    before = _experiment(root).read_bytes()
    assert _run(root, "fetch", repo={**REPO, PAGE: REPO[PAGE] + "\n{{< note >}}\nNever closed.\n"}) == 0
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 1
    assert "'note' is never closed" in capsys.readouterr().err
    assert _experiment(root).read_bytes() == before


def test_chunk_reports_chunks_over_the_limit_and_accepts_experiment_settings(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    experiment = root / "config" / "experiment.yaml"
    experiment.write_text(CHUNKING + "split_long_code_blocks: true\n", encoding="utf-8")
    assert _run(root, "fetch") == 0
    assert _run(root, "chunk", "--output", str(EXPERIMENT_OUTPUT)) == 0
    assert "0 chunks over max_chars (1500)" in capsys.readouterr().out
    output = root / "data" / "experiments" / "chunks-split.jsonl"
    assert _run(root, "chunk", "--settings", str(experiment), "--output", str(output)) == 0
    assert output.exists() and "chunks-split.jsonl" in capsys.readouterr().out


# --- build (step 4.4) --------------------------------------------------------------------------

CHECKS = "version: 1\nlabel_documents:\n  - docs/*.md\n"


def _project(root: Path, document: str = "The example section is `demo-page#part`.\n") -> None:
    """The configuration and documents a build reads, besides the snapshot."""
    (root / "config" / "chunking.yaml").write_text(CHUNKING, encoding="utf-8")
    (root / "config" / "ingestion-checks.yaml").write_text(CHECKS, encoding="utf-8")
    (root / "docs").mkdir(exist_ok=True)
    (root / "docs" / "plan.md").write_text(document, encoding="utf-8")


def test_build_from_zero_takes_two_commands(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    assert _run(root, "build") == 0
    out = capsys.readouterr().out
    assert "ok: all checks passed" in out
    assert "wrote data/chunks.jsonl" in out and "wrote data/ingestion_report.md" in out
    report = (root / "data" / "ingestion_report.md").read_text(encoding="utf-8")
    assert "| demo-page |" in report and "| code_sample | 1 |" in report
    first = (_chunks_file(root).read_bytes(), report)
    assert _run(root, "build") == 0
    assert (_chunks_file(root).read_bytes(), (root / "data" / "ingestion_report.md").read_text(encoding="utf-8")) == first


def test_a_failed_check_stops_the_build_and_writes_nothing(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    assert _run(root, "build") == 0
    before = _chunks_file(root).read_bytes()
    (root / "docs" / "plan.md").write_text("A broken label: `demo-page#nope`.\n", encoding="utf-8")
    capsys.readouterr()
    assert _run(root, "build") == 1
    err = capsys.readouterr().err
    assert "docs/plan.md:1: demo-page#nope: no such section" in err
    assert "nothing was written" in err
    assert _chunks_file(root).read_bytes() == before


def test_build_without_a_snapshot_fails(root: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _project(root)
    assert _run(root, "build") == 1
    assert "fetch" in capsys.readouterr().err
    assert not (root / "data" / "ingestion_report.md").exists()


# --- a corrupted file is an error message, never a traceback -----------------------------------

@pytest.mark.parametrize("command", [["parse"], ["build"]], ids=["parse", "build"])
def test_a_corrupted_manifest_is_a_clean_error(root: Path, capsys: pytest.CaptureFixture[str], command: list[str]) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    (root / "data" / "snapshot" / "manifest.yaml").write_text("files: [unclosed\n", encoding="utf-8")
    capsys.readouterr()
    assert _run(root, *command) == 1                       # returned: no exception left main
    err = capsys.readouterr().err
    assert err.startswith("error: invalid file: data/snapshot/manifest.yaml: not valid YAML")
    assert "run `python -m kube_assistant.ingestion fetch` to restore it" in err
    assert "Traceback" not in err
    assert not _chunks_file(root).exists()


@pytest.mark.parametrize(
    "text, reason",
    [("max_chars: [\n", "not valid YAML"), (CHUNKING.replace("1500", "lots"), "max_chars: Input should be a valid integer")],
    ids=["yaml", "schema"],
)
def test_a_corrupted_chunking_file_is_a_clean_error(
    root: Path, capsys: pytest.CaptureFixture[str], text: str, reason: str
) -> None:
    _project(root)
    assert _run(root, "fetch") == 0
    (root / "config" / "chunking.yaml").write_text(text, encoding="utf-8")
    capsys.readouterr()
    assert _run(root, "build") == 1
    err = capsys.readouterr().err
    assert err.startswith("error: invalid file: config/chunking.yaml: ") and reason in err
    assert "Traceback" not in err
    assert not _chunks_file(root).exists()
