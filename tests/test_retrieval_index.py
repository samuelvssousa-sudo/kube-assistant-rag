"""The index on disk: what was built is what is read, and anything else is refused."""

from pathlib import Path

import numpy as np
import pytest
from retrieval_fakes import CHUNKS, SETTINGS, FakeEmbedder, with_changes

from kube_assistant.retrieval.index import MANIFEST_FILENAME, UnusableIndexError, build_index, open_index
from kube_assistant.yaml_files import InvalidFileError


@pytest.fixture
def paths(tmp_path: Path) -> tuple[Path, Path]:
    """(chunks file, directory of an index built from it)"""
    chunks_path, index_dir = tmp_path / "chunks.jsonl", tmp_path / "index"
    _write_chunks(chunks_path, CHUNKS)
    build_index(chunks_path, index_dir, SETTINGS, FakeEmbedder())
    return chunks_path, index_dir


def _write_chunks(path: Path, chunks) -> None:
    path.write_text("".join(chunk.model_dump_json() + "\n" for chunk in chunks), encoding="utf-8", newline="\n")


def test_the_index_read_is_the_one_built(paths: tuple[Path, Path]) -> None:
    built = build_index(*paths, SETTINGS, FakeEmbedder())
    read = open_index(*paths, SETTINGS)
    assert read.chunks == built.chunks == CHUNKS
    assert np.array_equal(read.embeddings, built.embeddings)
    assert read.tokens == built.tokens


def test_two_builds_give_the_same_files(paths: tuple[Path, Path]) -> None:
    def contents() -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in paths[1].iterdir()}

    first = contents()
    build_index(*paths, SETTINGS, FakeEmbedder())
    assert contents() == first and len(first) == 3


@pytest.mark.parametrize(
    ("settings", "reason"),
    [
        (with_changes("embedding", revision="1" * 40), "model_revision"),
        (with_changes("embedding", repository="other/model"), "model_repository"),
        (with_changes("tokenizer", stopwords=False), "tokenizer"),
    ],
)
def test_other_settings_make_it_stale(paths: tuple[Path, Path], settings, reason: str) -> None:
    with pytest.raises(UnusableIndexError, match=f"stale: {reason} changed.*retrieval index"):
        open_index(*paths, settings)


def test_settings_that_only_affect_the_search_do_not(paths: tuple[Path, Path]) -> None:
    open_index(*paths, with_changes("fusion", method="dense"))
    open_index(*paths, with_changes("embedding", query_instruction=""))


def test_other_chunks_make_it_stale(paths: tuple[Path, Path]) -> None:
    _write_chunks(paths[0], CHUNKS[:-1])
    with pytest.raises(UnusableIndexError, match="stale: chunks_sha256, chunk_count changed"):
        open_index(*paths, SETTINGS)


def test_other_tokenizer_code_makes_it_stale(paths: tuple[Path, Path], monkeypatch, tmp_path: Path) -> None:
    from kube_assistant.retrieval import tokenizer

    changed = tmp_path / "tokenizer.py"
    changed.write_text("# other rules\n", encoding="utf-8")
    monkeypatch.setattr(tokenizer, "__file__", str(changed))
    with pytest.raises(UnusableIndexError, match="tokenizer_code_sha256"):
        open_index(*paths, SETTINGS)


@pytest.mark.parametrize("name", ["embeddings.npy", "tokens.json"])
def test_a_damaged_file_is_refused(paths: tuple[Path, Path], name: str) -> None:
    path = paths[1] / name
    path.write_bytes(path.read_bytes()[:-1] + b"x")
    with pytest.raises(UnusableIndexError, match=f"{name} is not the file"):
        open_index(*paths, SETTINGS)


@pytest.mark.parametrize("name", ["embeddings.npy", "tokens.json", MANIFEST_FILENAME])
def test_a_missing_file_is_refused(paths: tuple[Path, Path], name: str) -> None:
    (paths[1] / name).unlink()
    with pytest.raises(UnusableIndexError, match="run `python -m kube_assistant.retrieval index`"):
        open_index(*paths, SETTINGS)


def test_a_build_that_fails_halfway_leaves_no_index(paths: tuple[Path, Path], monkeypatch) -> None:
    def fail(self: Path, data: bytes) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_bytes", fail)
    with pytest.raises(OSError, match="disk full"):
        build_index(*paths, SETTINGS, FakeEmbedder())
    with pytest.raises(UnusableIndexError, match="no index"):
        open_index(*paths, SETTINGS)


def test_vectors_that_are_not_normalized_are_refused(paths: tuple[Path, Path]) -> None:
    class Unnormalized(FakeEmbedder):
        def embed(self, texts):
            return 2 * super().embed(texts)

    with pytest.raises(ValueError, match="aren't normalized"):
        build_index(*paths, SETTINGS, Unnormalized())


@pytest.mark.parametrize("text", [None, "", "{}\n"], ids=["missing", "empty", "not-chunks"])
def test_a_broken_chunks_file_names_the_file(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "chunks.jsonl"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    with pytest.raises(InvalidFileError) as error:
        build_index(path, tmp_path / "index", SETTINGS, FakeEmbedder())
    assert error.value.path == path
