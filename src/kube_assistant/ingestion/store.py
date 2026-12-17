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
from pathlib import Path

SNAPSHOT_DIRNAME = "snapshot"
FILES_DIRNAME = "files"
MANIFEST_FILENAME = "manifest.yaml"
SOURCE_FILENAME = "SOURCE.md"
STAGING_PREFIX = ".staging-"             # the new snapshot while it is being written
BACKUP_PREFIX = ".previous-snapshot-"    # the old snapshot during the swap; kept if it can't go back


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
        on_disk = {
            path.relative_to(files_dir).as_posix(): path.read_bytes()
            for path in files_dir.rglob("*")
            if path.is_file()
        }
        problems += [f"missing file: {p}" for p in sorted(fresh_files.keys() - on_disk.keys())]
        problems += [f"file not in the snapshot: {p}" for p in sorted(on_disk.keys() - fresh_files.keys())]
        problems += [
            f"hash differs: {p}"
            for p in sorted(fresh_files.keys() & on_disk.keys())
            if hashlib.sha256(fresh_files[p]).digest() != hashlib.sha256(on_disk[p]).digest()
        ]
    return problems


def write_file_atomically(path: Path, text: str) -> None:
    """Write ``text`` next to ``path``, then rename it over ``path``: readers see old or new, never half."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{STAGING_PREFIX}{uuid.uuid4().hex}-{path.name}")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
