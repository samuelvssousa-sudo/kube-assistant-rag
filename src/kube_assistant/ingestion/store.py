"""Write the snapshot to disk all at once, and compare a fresh snapshot with the one on disk.

Layout under ``data/``:

    snapshot/files/<path>      the fetched bytes (not committed: reproducible from the manifest)
    snapshot/manifest.yaml     what was fetched, with hashes (committed)
    SOURCE.md                  attribution, origin, changes (committed)

All or nothing: everything is first written to a staging directory next to the target, then
swapped in with renames. The previous snapshot waits in a backup directory beside it (never inside
the staging directory, which is always deleted) until the swap has fully succeeded; if any step
fails, it is put back.
"""

from __future__ import annotations

import hashlib
import os
import shutil
import tempfile
import uuid
from collections.abc import Mapping
from pathlib import Path

from kube_assistant.ingestion.snapshot import load_manifest

SNAPSHOT_DIRNAME = "snapshot"
FILES_DIRNAME = "files"
MANIFEST_FILENAME = "manifest.yaml"
SOURCE_FILENAME = "SOURCE.md"
STAGING_PREFIX = ".staging-"             # the new snapshot while it is being written
BACKUP_PREFIX = ".previous-snapshot-"    # the old snapshot during the swap; kept if it can't go back
FILE_BACKUP_PREFIX = ".previous-"         # an old file while files are written together


def write_snapshot(data_dir: Path, files: dict[str, bytes], manifest_text: str, source_text: str) -> None:
    """Replace ``data_dir/snapshot`` and ``data_dir/SOURCE.md`` together, or change nothing."""
    data_dir.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=STAGING_PREFIX, dir=data_dir))
    try:
        staged_snapshot = staging / SNAPSHOT_DIRNAME
        for path, data in files.items():
            target = staged_snapshot / FILES_DIRNAME / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
        _write_text(staged_snapshot / MANIFEST_FILENAME, manifest_text)
        _write_text(staging / SOURCE_FILENAME, source_text)
        _swap_in(data_dir, staging)
    finally:
        # The staging directory only ever holds the *new* snapshot: deleting it can't lose the old one.
        shutil.rmtree(staging, ignore_errors=True)


def _swap_in(data_dir: Path, staging: Path) -> None:
    """Move the staged snapshot and SOURCE.md into place; on failure, put the previous ones back.

    The previous snapshot is moved to a backup **next to** it, outside the staging directory, and
    is deleted only once the whole swap has succeeded. If even the restore fails, the backup is
    left on disk and the error names it.
    """
    snapshot_dir = data_dir / SNAPSHOT_DIRNAME
    backup: Path | None = None
    if snapshot_dir.exists():
        backup = data_dir / f"{BACKUP_PREFIX}{uuid.uuid4().hex}"
        snapshot_dir.rename(backup)          # if this fails, nothing has changed yet
    try:
        (staging / SNAPSHOT_DIRNAME).rename(snapshot_dir)
        os.replace(staging / SOURCE_FILENAME, data_dir / SOURCE_FILENAME)   # atomic; last step
    except BaseException as error:
        _restore(snapshot_dir, backup, error)
        raise
    if backup is not None:
        shutil.rmtree(backup, ignore_errors=True)


def _restore(snapshot_dir: Path, backup: Path | None, error: BaseException) -> None:
    """Undo a half-done swap. SOURCE.md needs nothing: replacing it is the last, atomic step."""
    if snapshot_dir.exists():
        shutil.rmtree(snapshot_dir, ignore_errors=True)      # the new snapshot, if it got in
    if backup is None:
        return
    try:
        backup.rename(snapshot_dir)
    except OSError:
        error.add_note(
            f"the previous snapshot could not be put back and is kept in {backup}; "
            f"rename it to {snapshot_dir.name} or fetch again"
        )


def snapshot_differences(
    data_dir: Path, fresh_files: dict[str, bytes], manifest_text: str, source_text: str
) -> list[str]:
    """Everything on disk that differs from a fresh snapshot. Empty: the check passes.

    The committed texts (manifest, SOURCE.md) must match exactly. The raw files are compared only
    if they are on disk: in CI they aren't (not committed), and the manifest hashes cover them.
    """
    snapshot_dir = data_dir / SNAPSHOT_DIRNAME
    problems = []
    for path, expected in ((snapshot_dir / MANIFEST_FILENAME, manifest_text), (data_dir / SOURCE_FILENAME, source_text)):
        if not path.exists():
            problems.append(f"missing: {path}")
        elif path.read_text(encoding="utf-8") != expected:
            problems.append(f"differs from a fresh fetch: {path}")

    files_dir = snapshot_dir / FILES_DIRNAME
    if files_dir.exists():
        fresh_hashes = {path: hashlib.sha256(data).hexdigest() for path, data in fresh_files.items()}
        problems += file_differences(files_dir, fresh_hashes)
    return problems


def verify_snapshot(data_dir: Path) -> list[str]:
    """Do the files on disk have exactly the hashes of the manifest? Empty: they do. Offline.

    Every command that reads the snapshot calls this first: a file saved by accident in an editor,
    an interrupted older fetch or anything else that changed the bytes would otherwise produce a
    knowledge base that the manifest and the report attribute to the pinned commit.
    """
    manifest_path = data_dir / SNAPSHOT_DIRNAME / MANIFEST_FILENAME
    if not manifest_path.exists():
        return [f"missing: {manifest_path.relative_to(data_dir.parent).as_posix()}"]
    manifest = load_manifest(manifest_path)
    return file_differences(data_dir / SNAPSHOT_DIRNAME / FILES_DIRNAME, {f.path: f.sha256 for f in manifest.files})


def file_differences(files_dir: Path, expected: Mapping[str, str]) -> list[str]:
    """Files under ``files_dir`` against ``expected`` (path → SHA-256 hex): missing, extra, changed."""
    on_disk = {
        path.relative_to(files_dir).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files_dir.rglob("*")
        if path.is_file()
    } if files_dir.exists() else {}
    return [
        *(f"missing file: {p}" for p in sorted(expected.keys() - on_disk.keys())),
        *(f"file not in the snapshot: {p}" for p in sorted(on_disk.keys() - expected.keys())),
        *(f"hash differs: {p}" for p in sorted(expected.keys() & on_disk.keys()) if expected[p] != on_disk[p]),
    ]


def write_files_together(files: Mapping[Path, str]) -> None:
    """Write several files so that they are all new, or all as they were: never a mix.

    The build writes chunks.jsonl and ingestion_report.md, and the report describes those chunks:
    new chunks with an old report would be a pair that lies. Same pattern as the snapshot swap:

    1. **Stage:** every text goes to a temporary file next to its target. A failure here changes
       nothing.
    2. **Swap:** each existing target is moved to a backup, then its staged file takes its place.
       A failure here restores every target already swapped from its backup.
    3. **Clean up:** the backups are deleted only once every target is in place.

    A restore that fails keeps its backup and names it in a note on the error.
    """
    batch = uuid.uuid4().hex
    staged: dict[Path, Path] = {}
    try:
        for target, text in files.items():
            target.parent.mkdir(parents=True, exist_ok=True)
            staged[target] = target.with_name(f"{STAGING_PREFIX}{batch}-{target.name}")
            staged[target].write_text(text, encoding="utf-8", newline="\n")
        backups = _swap_files(staged, batch)
        for backup in backups:
            if backup is not None:
                backup.unlink(missing_ok=True)
    finally:
        for temporary in staged.values():
            temporary.unlink(missing_ok=True)


def _swap_files(staged: Mapping[Path, Path], batch: str) -> list[Path | None]:
    """Put each staged file in place; on failure, undo the ones already done. Returns the backups."""
    swapped: list[tuple[Path, Path | None]] = []        # (target, its backup or None if it was new)
    try:
        for target, temporary in staged.items():
            backup = None
            if target.exists():
                backup = target.with_name(f"{FILE_BACKUP_PREFIX}{batch}-{target.name}")
                os.replace(target, backup)
            swapped.append((target, backup))
            os.replace(temporary, target)
    except BaseException as error:
        for target, backup in reversed(swapped):
            _restore_file(target, backup, error)
        raise
    return [backup for _, backup in swapped]


def _restore_file(target: Path, backup: Path | None, error: BaseException) -> None:
    try:
        if backup is None:
            target.unlink(missing_ok=True)          # it didn't exist before: remove the new one
        else:
            os.replace(backup, target)
    except OSError as restore_error:
        error.add_note(f"could not restore {target} ({restore_error}); the previous version is kept at {backup}")


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
