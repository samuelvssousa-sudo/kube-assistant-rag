"""Command line of the ingestion: `python -m kube_assistant.ingestion <command>`.

fetch            download the snapshot at the pinned commit and write it (all or nothing):
                 data/snapshot/files/, data/snapshot/manifest.yaml, data/SOURCE.md
fetch --check    download again and compare with what is on disk; writes nothing.
parse            parse every page of the snapshot on disk and report its sections; writes nothing.
                 Fails on the first page that can't be parsed (an unknown shortcode included).
chunk --output FILE [--settings FILE]
                 for experiments only: chunk the snapshot on disk with config/chunking.yaml (or
                 other settings, config/experiments/) into FILE, without the build checks. The
                 same snapshot and settings always give the same bytes. FILE must be under
                 data/experiments/ (created if missing); any other path is refused, so a typo
                 can't overwrite a project file, and only `build` writes the official artifacts.
build            parse, chunk and check the snapshot on disk (config/ingestion-checks.yaml), then
                 write data/chunks.jsonl and data/ingestion_report.md together (both new, or
                 both as before). Any failed check stops it and nothing is written. From zero:
                 `fetch`, then `build`.

parse, chunk and build first check every snapshot file against the SHA-256 in the manifest
(offline): a missing, extra or changed file stops them, and `fetch` restores the snapshot.

Exit codes: 0 ok, 1 snapshot invalid, network error, check failed, or a file that can't be
read: a missing or broken YAML file (config/*.yaml, the manifest) is an error message naming the
file, never a traceback.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from kube_assistant.ingestion.attribution import render_source_md
from kube_assistant.ingestion.chunker import chunk_pages, load_chunking_settings, oversize_chunks, render_chunks
from kube_assistant.ingestion.github import github_commit_date, github_fetcher
from kube_assistant.ingestion.parser import ParsedPage, ParseError, feature_states_for, parse_page
from kube_assistant.ingestion.report import ReportSource, render_report
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import (
    RESTORE_HINT,
    Fetch,
    SnapshotError,
    build_snapshot,
    load_knowledge_base_source,
    load_manifest,
    render_manifest,
)
from kube_assistant.ingestion.store import (
    FILES_DIRNAME,
    MANIFEST_FILENAME,
    SNAPSHOT_DIRNAME,
    snapshot_differences,
    verify_snapshot,
    write_files_together,
    write_snapshot,
)
from kube_assistant.ingestion.validation import document_labels, load_ingestion_checks, read_label_documents, validate
from kube_assistant.schemas.release import load_kubernetes_release
from kube_assistant.yaml_files import InvalidFileError

REPO_ROOT = Path(__file__).resolve().parents[3]
# Paths relative to the project root (``main(root=...)``), in one place.
CONFIG_DIR = Path("config")
KNOWLEDGE_BASE_PATH = CONFIG_DIR / "knowledge-base.yaml"
RELEASE_PATH = CONFIG_DIR / "kubernetes-release.yaml"
CHUNKING_PATH = CONFIG_DIR / "chunking.yaml"
CHECKS_PATH = CONFIG_DIR / "ingestion-checks.yaml"
DATA_DIR = Path("data")
SNAPSHOT_FILES_DIR = DATA_DIR / SNAPSHOT_DIRNAME / FILES_DIRNAME
MANIFEST_PATH = DATA_DIR / SNAPSHOT_DIRNAME / MANIFEST_FILENAME
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
EXPERIMENTS_DIR = DATA_DIR / "experiments"           # the only place `chunk --output` may write
REPORT_PATH = DATA_DIR / "ingestion_report.md"


def main(
    argv: list[str] | None = None,
    *,
    root: Path = REPO_ROOT,
    fetcher: Callable[[str, str], Fetch] = github_fetcher,
    commit_date: Callable[[str, str], str] = github_commit_date,
) -> int:
    """Run the command. ``fetcher`` and ``commit_date`` are the network, replaced in tests."""
    parser = argparse.ArgumentParser(prog="python -m kube_assistant.ingestion")
    commands = parser.add_subparsers(dest="command", required=True)
    fetch_parser = commands.add_parser("fetch", help="download the documentation snapshot")
    fetch_parser.add_argument("--check", action="store_true", help="compare a fresh download with disk; write nothing")
    commands.add_parser("parse", help="parse the snapshot on disk and report its sections")
    chunk_parser = commands.add_parser("chunk", help="experiments: chunk the snapshot into another file, unchecked")
    chunk_parser.add_argument("--settings", type=Path, help=f"chunking settings (default: {CHUNKING_PATH.as_posix()})")
    chunk_parser.add_argument(
        "--output", type=Path, required=True,
        help=f"chunks file of the experiment, under {EXPERIMENTS_DIR.as_posix()}/ (e.g. "
        f"{EXPERIMENTS_DIR.as_posix()}/chunks.jsonl); any other path is refused",
    )
    commands.add_parser("build", help="parse, chunk and check the snapshot; write chunks and report")
    args = parser.parse_args(argv)

    # The one place where a broken file becomes a message: every loader raises InvalidFileError,
    # naming the file. Not ValidationError or YAMLError themselves: raised outside a loader, they
    # are bugs in the code, and their traceback is what is needed to fix them.
    try:
        if args.command == "fetch":
            return _fetch_command(root, check=args.check, fetcher=fetcher, commit_date=commit_date)
        if args.command == "parse":
            return _parse_command(root)
        if args.command == "chunk":
            return _chunk_command(root, args.settings, args.output)
        if args.command == "build":
            return _build_command(root)
    except InvalidFileError as error:
        print(f"error: invalid file: {error.message(relative_to=root)}", file=sys.stderr)
        print("nothing was written", file=sys.stderr)
        return 1
    parser.error(f"no handler for command {args.command!r}")   # a new subcommand must get one


def _fetch_command(
    root: Path,
    *,
    check: bool,
    fetcher: Callable[[str, str], Fetch],
    commit_date: Callable[[str, str], str],
) -> int:
    """Download the snapshot at the pinned commit and write it, or (``check``) compare it with disk."""
    source = load_knowledge_base_source(root / KNOWLEDGE_BASE_PATH)
    release = load_kubernetes_release(root / RELEASE_PATH)
    data_dir = root / DATA_DIR
    try:
        date = commit_date(source.repository, source.commit)
        snapshot = build_snapshot(source, release, fetcher(source.repository, source.commit), date)
    except (SnapshotError, OSError) as error:   # OSError: every network error (URLError, timeouts)
        print(f"error: {error}", file=sys.stderr)
        print("nothing was written", file=sys.stderr)
        return 1

    manifest_text = render_manifest(snapshot.manifest)
    source_text = render_source_md(snapshot.manifest, source, release)
    label = f"{source.repository}@{source.commit[:12]}"

    if check:
        problems = snapshot_differences(data_dir, snapshot.files, manifest_text, source_text)
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if problems:
            return 1
        print(f"ok: {DATA_DIR.as_posix()}/ matches a fresh fetch of {label} ({len(snapshot.files)} files)")
        return 0

    write_snapshot(data_dir, snapshot.files, manifest_text, source_text)
    roles = [entry.role for entry in snapshot.manifest.files]
    print(
        f"wrote {len(roles)} files from {label}: {roles.count('page')} pages, "
        f"{roles.count('dependency')} dependencies, {roles.count('site')} site files"
    )
    return 0


@dataclass(frozen=True)
class _ParsedSnapshot:
    pages: list[ParsedPage]
    texts: dict[str, str]           # Markdown source of each page, by slug


def _parsed_snapshot(root: Path) -> _ParsedSnapshot | None:
    """Every page of the snapshot on disk, parsed; None (after printing why) if any can't be.

    The files are first checked against the manifest's SHA-256 (offline, milliseconds): a build
    must never attribute to the pinned commit bytes that didn't come from it.
    """
    files_dir = root / SNAPSHOT_FILES_DIR
    if not files_dir.exists():
        print("error: no snapshot on disk; run `python -m kube_assistant.ingestion fetch` first", file=sys.stderr)
        return None
    problems = verify_snapshot(root / DATA_DIR)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        print(
            f"error: the snapshot on disk is not the one {MANIFEST_PATH.as_posix()} describes; {RESTORE_HINT}",
            file=sys.stderr,
        )
        return None
    source = load_knowledge_base_source(root / KNOWLEDGE_BASE_PATH)
    site = SiteData.from_directory(files_dir)
    pages, texts = [], {}
    for page_source in source.pages:
        try:
            text = (files_dir / page_source.path).read_text(encoding="utf-8")
            pages.append(parse_page(page_source, text, site))
        except (ParseError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return None
        texts[page_source.slug] = text
    return _ParsedSnapshot(pages, texts)


def _parse_command(root: Path) -> int:
    """Parse the pages of the snapshot on disk: the done criterion of step 4.2."""
    snapshot = _parsed_snapshot(root)
    if snapshot is None:
        return 1
    pages = snapshot.pages
    for page in pages:
        examples = sum(len(section.examples) for section in page.sections)
        gates = sorted({
            state.gate or f"inline {state.stages[0].stage}"
            for section in page.sections
            for state in feature_states_for(page, section)
        })
        print(
            f"{page.slug}: {len(page.sections)} sections, {examples} example{'s' if examples != 1 else ''}, "
            f"min version {page.min_version or '-'}, feature states: {', '.join(gates) or '-'}"
        )
    print(f"ok: {len(pages)} pages parsed, no unknown shortcode")
    return 0


def _chunk_command(root: Path, settings_path: Path | None, output: Path) -> int:
    """Chunk the snapshot on disk into ``output``, for experiments: no checks, no report.

    ``output`` must be a file under data/experiments/. An allowlist, not a denylist: a typo must
    never overwrite a file of the project (the manifest, config/rules.yaml...), and the official
    artifacts are written only by `build`, after its checks.
    """
    experiments_dir = (root / EXPERIMENTS_DIR).resolve()
    # resolve() first: it removes `..` and follows symbolic links, so neither can lead out.
    output_path = (root / output).resolve()
    if not output_path.parent.is_relative_to(experiments_dir):      # the folder itself is refused too
        print(f"error: --output must be under {EXPERIMENTS_DIR.as_posix()}/ (got {output.as_posix()})", file=sys.stderr)
        return 1
    settings = load_chunking_settings(root / (settings_path or CHUNKING_PATH))
    snapshot = _parsed_snapshot(root)
    if snapshot is None:
        return 1
    pages = snapshot.pages
    chunks = chunk_pages(pages, settings)
    text = render_chunks(chunks)
    experiments_dir.mkdir(parents=True, exist_ok=True)               # only once there is something to write
    write_files_together({output_path: text})
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    shown = (EXPERIMENTS_DIR / output_path.relative_to(experiments_dir)).as_posix()
    print(f"wrote {len(chunks)} chunks from {len(pages)} pages to {shown} (sha256 {digest})")
    oversize = oversize_chunks(chunks, settings)
    print(f"{len(oversize)} chunks over max_chars ({settings.max_chars}): a code block kept whole (D12)")
    for chunk_id in oversize:
        print(f"  {chunk_id}")
    return 0


def _build_command(root: Path) -> int:
    """Step 4.4: parse, chunk, check; write the chunks and the report only if every check passes."""
    settings = load_chunking_settings(root / CHUNKING_PATH)
    checks = load_ingestion_checks(root / CHECKS_PATH)
    snapshot = _parsed_snapshot(root)
    if snapshot is None:
        return 1
    chunks = chunk_pages(snapshot.pages, settings)
    documents = read_label_documents(root, checks)
    problems = validate(snapshot.pages, chunks, settings, checks, documents)
    if problems:
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        print(f"{len(problems)} checks failed; nothing was written", file=sys.stderr)
        return 1

    manifest_path = root / MANIFEST_PATH
    manifest = load_manifest(manifest_path)
    labels = document_labels(documents, {page.slug for page in snapshot.pages})
    report = render_report(
        snapshot.pages,
        chunks,
        settings,
        checks,
        ReportSource(manifest.repository, manifest.commit, manifest.documents_minor, snapshot.texts),
        labels_checked=len(labels),
    )
    chunks_text = render_chunks(chunks)
    # The report describes these chunks: the two files are replaced together, or not at all.
    write_files_together({root / CHUNKS_PATH: chunks_text, root / REPORT_PATH: report})
    digest = hashlib.sha256(chunks_text.encode("utf-8")).hexdigest()
    oversize = oversize_chunks(chunks, settings)
    print(f"ok: all checks passed ({len(snapshot.pages)} pages, {len(chunks)} chunks, {len(labels)} labels)")
    print(f"wrote {CHUNKS_PATH.as_posix()} (sha256 {digest})")
    print(f"wrote {REPORT_PATH.as_posix()} ({len(oversize)} chunks over the embedder limit, D12)")
    return 0
