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


# --- several files written together: all new, or all as before --------------------------------

def _pair(tmp_path: Path) -> dict[Path, str]:
    return {tmp_path / "data" / "chunks.jsonl": "chunks\n", tmp_path / "data" / "ingestion_report.md": "report\n"}


def _contents(directory: Path) -> dict[str, str]:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(directory.iterdir())}


def test_files_written_together(tmp_path: Path) -> None:
    store.write_files_together(_pair(tmp_path))
    assert _contents(tmp_path / "data") == {"chunks.jsonl": "chunks\n", "ingestion_report.md": "report\n"}
    store.write_files_together({path: f"new {text}" for path, text in _pair(tmp_path).items()})
    assert _contents(tmp_path / "data") == {"chunks.jsonl": "new chunks\n", "ingestion_report.md": "new report\n"}


def test_a_failure_while_staging_changes_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store.write_files_together(_pair(tmp_path))
    original_write = Path.write_text
    calls = {"count": 0}

    def write_text(self: Path, *args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:                      # the second staged file
            raise OSError("disk full")
        return original_write(self, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", write_text)
    with pytest.raises(OSError, match="disk full"):
        store.write_files_together({path: "new\n" for path in _pair(tmp_path)})
    assert _contents(tmp_path / "data") == {"chunks.jsonl": "chunks\n", "ingestion_report.md": "report\n"}


@pytest.mark.parametrize("failing_call", [1, 2, 3, 4])
def test_a_failure_while_swapping_restores_every_old_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing_call: int
) -> None:
    # Swap calls, in order: chunks → backup, staged chunks → chunks, report → backup, staged report → report.
    # Failing the 4th is the case of the bug: new chunks already in place, the report not.
    store.write_files_together(_pair(tmp_path))
    original_replace = os.replace
    calls = {"count": 0}

    def replace(source, destination) -> None:
        calls["count"] += 1
        if calls["count"] == failing_call:
            raise OSError("rename failed")
        original_replace(source, destination)

    monkeypatch.setattr(store.os, "replace", replace)
    with pytest.raises(OSError, match="rename failed"):
        store.write_files_together({path: "new\n" for path in _pair(tmp_path)})
    assert _contents(tmp_path / "data") == {"chunks.jsonl": "chunks\n", "ingestion_report.md": "report\n"}


def test_a_failed_restore_keeps_the_backup_and_says_where(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store.write_files_together(_pair(tmp_path))
    original_replace = os.replace
    calls = {"count": 0}

    def replace(source, destination) -> None:
        calls["count"] += 1
        if calls["count"] >= 4:                      # the last swap and every restore fail
            raise OSError("rename failed")
        original_replace(source, destination)

    monkeypatch.setattr(store.os, "replace", replace)
    with pytest.raises(OSError) as error:
        store.write_files_together({path: "new\n" for path in _pair(tmp_path)})
    notes = "\n".join(error.value.__notes__)
    assert "could not restore" in notes and ".previous-" in notes
    assert any(p.name.startswith(".previous-") for p in (tmp_path / "data").iterdir())



# --- the files on disk against the hashes of the manifest --------------------------------------

def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def test_file_differences_lists_missing_extra_and_changed_files(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"same")
    (tmp_path / "b.md").write_bytes(b"changed")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "extra.md").write_bytes(b"x")
    expected = {"a.md": _sha(b"same"), "b.md": _sha(b"original"), "gone.md": _sha(b"y")}
    assert store.file_differences(tmp_path, expected) == [
        "missing file: gone.md",
        "file not in the snapshot: sub/extra.md",
        "hash differs: b.md",
    ]
    assert store.file_differences(tmp_path, {"a.md": _sha(b"same"), "b.md": _sha(b"changed"), "sub/extra.md": _sha(b"x")}) == []
