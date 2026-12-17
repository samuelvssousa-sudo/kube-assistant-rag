"""Command line of the ingestion: `python -m kube_assistant.ingestion <command>`.

fetch            download the snapshot at the pinned commit and write it (all or nothing):
                 data/snapshot/files/, data/snapshot/manifest.yaml, data/SOURCE.md
fetch --check    download again and compare with what is on disk; writes nothing.
parse            parse every page of the snapshot on disk and report its sections; writes nothing.
                 Fails on the first page that can't be parsed (an unknown shortcode included).
chunk            parse the snapshot on disk and write data/chunks.jsonl (config/chunking.yaml);
                 the same snapshot and settings always give the same bytes. A failure keeps the
                 previous file. Reports the chunks over max_chars (D12).
chunk --settings FILE --output FILE
                 the same with other settings, for experiments (config/experiments/).

Exit codes: 0 ok, 1 snapshot invalid, network error, or check failed.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable
from pathlib import Path

from kube_assistant.ingestion.attribution import render_source_md
from kube_assistant.ingestion.chunker import chunk_pages, load_chunking_settings, oversize_chunks, render_chunks
from kube_assistant.ingestion.github import github_commit_date, github_fetcher
from kube_assistant.ingestion.parser import ParsedPage, ParseError, feature_states_for, parse_page
from kube_assistant.ingestion.site import SiteData
from kube_assistant.ingestion.snapshot import (
    Fetch,
    SnapshotError,
    build_snapshot,
    load_knowledge_base_source,
    render_manifest,
)
from kube_assistant.ingestion.store import (
    FILES_DIRNAME,
    SNAPSHOT_DIRNAME,
    snapshot_differences,
    write_file_atomically,
    write_snapshot,
)
from kube_assistant.schemas.release import load_kubernetes_release

REPO_ROOT = Path(__file__).resolve().parents[3]
CHUNKS_PATH = Path("data") / "chunks.jsonl"     # relative to the project root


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
    chunk_parser = commands.add_parser("chunk", help="parse the snapshot on disk and write data/chunks.jsonl")
    chunk_parser.add_argument("--settings", type=Path, help="chunking settings (default: config/chunking.yaml)")
    chunk_parser.add_argument("--output", type=Path, help=f"chunks file (default: {CHUNKS_PATH.as_posix()})")
    args = parser.parse_args(argv)

    if args.command == "parse":
        return _parse_command(root)
    if args.command == "chunk":
        return _chunk_command(root, args.settings, args.output)

    source = load_knowledge_base_source(root / "config" / "knowledge-base.yaml")
    release = load_kubernetes_release(root / "config" / "kubernetes-release.yaml")
    data_dir = root / "data"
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

    if args.check:
        problems = snapshot_differences(data_dir, snapshot.files, manifest_text, source_text)
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if problems:
            return 1
        print(f"ok: data/ matches a fresh fetch of {label} ({len(snapshot.files)} files)")
        return 0

    write_snapshot(data_dir, snapshot.files, manifest_text, source_text)
    roles = [entry.role for entry in snapshot.manifest.files]
    print(
        f"wrote {len(roles)} files from {label}: {roles.count('page')} pages, "
        f"{roles.count('dependency')} dependencies, {roles.count('site')} site files"
    )
    return 0


def _parsed_snapshot(root: Path) -> list[ParsedPage] | None:
    """Every page of the snapshot on disk, parsed; None (after printing why) if any can't be."""
    files_dir = root / "data" / SNAPSHOT_DIRNAME / FILES_DIRNAME
    if not files_dir.exists():
        print("error: no snapshot on disk; run `python -m kube_assistant.ingestion fetch` first", file=sys.stderr)
        return None
    source = load_knowledge_base_source(root / "config" / "knowledge-base.yaml")
    site = SiteData.from_directory(files_dir)
    pages = []
    for page_source in source.pages:
        try:
            pages.append(parse_page(page_source, (files_dir / page_source.path).read_text(encoding="utf-8"), site))
        except (ParseError, OSError) as error:
            print(f"error: {error}", file=sys.stderr)
            return None
    return pages


def _parse_command(root: Path) -> int:
    """Parse the pages of the snapshot on disk: the done criterion of step 4.2."""
    pages = _parsed_snapshot(root)
    if pages is None:
        return 1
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


def _chunk_command(root: Path, settings_path: Path | None, output: Path | None) -> int:
    """Write data/chunks.jsonl (or ``output``) from the snapshot on disk: the output of step 4.3."""
    settings = load_chunking_settings(root / (settings_path or Path("config") / "chunking.yaml"))
    output_path = root / (output or CHUNKS_PATH)
    pages = _parsed_snapshot(root)
    if pages is None:
        return 1
    chunks = chunk_pages(pages, settings)
    text = render_chunks(chunks)
    write_file_atomically(output_path, text)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    shown = output_path.relative_to(root).as_posix() if output_path.is_relative_to(root) else output_path
    print(f"wrote {len(chunks)} chunks from {len(pages)} pages to {shown} (sha256 {digest})")
    oversize = oversize_chunks(chunks, settings)
    print(f"{len(oversize)} chunks over max_chars ({settings.max_chars}): a code block kept whole (D12)")
    for chunk_id in oversize:
        print(f"  {chunk_id}")
    return 0
