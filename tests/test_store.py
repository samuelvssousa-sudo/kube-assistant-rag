"""All-or-nothing write of the snapshot: a failure while swapping keeps the previous snapshot.

The swap is a sequence of renames. Each test makes one step fail (as Windows does when a file is
open in an editor or scanned by an antivirus) and checks what is left on disk.
"""

import os
from pathlib import Path

import pytest

from kube_assistant.ingestion import store
from kube_assistant.ingestion.store import write_snapshot

OLD = {"content/en/docs/page.md": b"old page\n"}
NEW = {"content/en/docs/page.md": b"new page\n", "content/en/examples/pod.yaml": b"kind: Pod\n"}


def _write(data_dir: Path, files: dict[str, bytes], label: str) -> None:
    write_snapshot(data_dir, files, f"manifest {label}\n", f"source {label}\n")


def _tree(data_dir: Path) -> dict[str, bytes]:
    """Every file under data/, by relative path: the whole visible state."""
    return {
        path.relative_to(data_dir).as_posix(): path.read_bytes()
        for path in sorted(data_dir.rglob("*"))
        if path.is_file()
    }


@pytest.fixture
def data_dir(tmp_path: Path) -> Path:
    """data/ holding a complete old snapshot."""
    directory = tmp_path / "data"
    _write(directory, OLD, "old")
    return directory


def _fail_rename_on(monkeypatch: pytest.MonkeyPatch, *failing_calls: int) -> list[tuple[Path, Path]]:
    """Make Path.rename raise PermissionError on the given calls (1-based); the others run."""
    real_rename = Path.rename
    calls: list[tuple[Path, Path]] = []

    def rename(self: Path, target: Path) -> Path:
        calls.append((self, Path(target)))
        if len(calls) in failing_calls:
            raise PermissionError(13, "file in use (simulated)", str(self))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename)
    return calls


def test_a_successful_write_replaces_everything_and_leaves_nothing_behind(data_dir: Path) -> None:
    _write(data_dir, NEW, "new")
    assert _tree(data_dir) == {
        "SOURCE.md": b"source new\n",
        "snapshot/files/content/en/docs/page.md": b"new page\n",
        "snapshot/files/content/en/examples/pod.yaml": b"kind: Pod\n",
        "snapshot/manifest.yaml": b"manifest new\n",
    }
    assert sorted(p.name for p in data_dir.iterdir()) == ["SOURCE.md", "snapshot"]


def test_moving_the_new_snapshot_in_fails(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Call 1 moves the old snapshot to the backup, call 2 moves the new one in: that one fails.
    before = _tree(data_dir)
    calls = _fail_rename_on(monkeypatch, 2)
    with pytest.raises(PermissionError):
        _write(data_dir, NEW, "new")
    assert len(calls) == 3                                # the third call is the restore
    assert _tree(data_dir) == before
    assert sorted(p.name for p in data_dir.iterdir()) == ["SOURCE.md", "snapshot"]


def test_moving_the_old_snapshot_aside_fails(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _tree(data_dir)
    _fail_rename_on(monkeypatch, 1)
    with pytest.raises(PermissionError):
        _write(data_dir, NEW, "new")
    assert _tree(data_dir) == before
    assert sorted(p.name for p in data_dir.iterdir()) == ["SOURCE.md", "snapshot"]


def test_replacing_source_md_fails(data_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    before = _tree(data_dir)

    def replace(source, target):
        raise PermissionError(13, "file in use (simulated)", str(target))

    monkeypatch.setattr(store.os, "replace", replace)
    with pytest.raises(PermissionError):
        _write(data_dir, NEW, "new")
    assert _tree(data_dir) == before
    assert sorted(p.name for p in data_dir.iterdir()) == ["SOURCE.md", "snapshot"]


def test_if_even_the_restore_fails_the_backup_is_kept_and_named(
    data_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Worst case: the swap fails and so does putting the old snapshot back. The old snapshot
    # must survive on disk (never deleted), and the error says where it is.
    _fail_rename_on(monkeypatch, 2, 3)
    with pytest.raises(PermissionError) as error:
        _write(data_dir, NEW, "new")
    backups = [p for p in data_dir.iterdir() if p.name.startswith(store.BACKUP_PREFIX)]
    assert len(backups) == 1
    assert (backups[0] / "manifest.yaml").read_bytes() == b"manifest old\n"
    assert str(backups[0]) in "\n".join(error.value.__notes__)


def test_first_write_failure_leaves_no_snapshot_and_no_leftovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data_dir = tmp_path / "data"
    _fail_rename_on(monkeypatch, 1)       # no old snapshot: call 1 is the move in
    with pytest.raises(PermissionError):
        _write(data_dir, NEW, "new")
    assert list(data_dir.iterdir()) == []


def test_an_atomic_write_that_fails_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    target = tmp_path / "data" / "chunks.jsonl"
    store.write_file_atomically(target, "old\n")

    def failing_replace(source, destination) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(store.os, "replace", failing_replace)
    with pytest.raises(OSError, match="disk full"):
        store.write_file_atomically(target, "new\n")
    assert target.read_text(encoding="utf-8") == "old\n"
    assert [p.name for p in target.parent.iterdir()] == ["chunks.jsonl"]   # no temporary file left
