"""The search index on disk: built from data/chunks.jsonl, and refused when it no longer matches.

    data/index/embeddings.npy   one normalized row per chunk, in the order of the chunks file
    data/index/tokens.json      the BM25 tokens of each chunk
    data/index/manifest.json    what they were built from, and their hashes

Same principle as the snapshot: nothing is served from files that aren't what the manifest says.
An index built from other chunks, another model or another tokenizer is an error, never a quietly
worse search.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import ValidationError

from kube_assistant.retrieval import tokenizer
from kube_assistant.retrieval.embedder import Embedder
from kube_assistant.retrieval.settings import RetrievalSettings, TokenizerSettings
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import InvalidFileError

EMBEDDINGS_FILENAME = "embeddings.npy"
TOKENS_FILENAME = "tokens.json"
MANIFEST_FILENAME = "manifest.json"
REBUILD_HINT = "run `python -m kube_assistant.retrieval index`"


class UnusableIndexError(Exception):
    """The index can't be used: missing, stale or damaged. The message says which, and the fix."""

    def __init__(self, reason: str) -> None:
        super().__init__(f"{reason}; {REBUILD_HINT}")


class IndexManifest(StrictModel):
    version: Literal[1] = 1
    # What the index was built from.
    chunks_sha256: str
    chunk_count: int
    model_repository: str
    model_revision: str
    model_file: str
    tokenizer: TokenizerSettings
    tokenizer_code_sha256: str          # a change in the rules themselves also makes it stale
    # What was written.
    embeddings_sha256: str
    tokens_sha256: str


@dataclass(frozen=True)
class SearchIndex:
    chunks: tuple[Chunk, ...]
    embeddings: np.ndarray
    tokens: list[list[str]]
    chunks_sha256: str

    def retokenized(self, settings: TokenizerSettings) -> SearchIndex:
        """The same index with other BM25 tokens, in memory: for experiments."""
        return replace(self, tokens=_tokens(self.chunks, settings))


def load_chunks(path: Path) -> tuple[tuple[Chunk, ...], str]:
    """The chunks and the SHA-256 of their file."""
    try:
        data = path.read_bytes()
    except OSError as error:
        hint = "run `python -m kube_assistant.ingestion build`"
        raise InvalidFileError(path, f"cannot be read ({error.strerror or error})", hint) from error
    try:
        chunks = tuple(Chunk.model_validate_json(line) for line in data.splitlines())
    except ValidationError as error:
        raise InvalidFileError(path, f"not a chunks file: {error.errors()[0]['msg']}") from error
    if not chunks:
        raise InvalidFileError(path, "has no chunks")
    return chunks, _sha256(data)


def build_index(chunks_path: Path, index_dir: Path, settings: RetrievalSettings, embedder: Embedder) -> SearchIndex:
    """Embed and tokenize every chunk, and write the index."""
    chunks, chunks_sha256 = load_chunks(chunks_path)
    embeddings = embedder.embed([chunk.text for chunk in chunks])
    _check_embeddings(embeddings, len(chunks), settings.embedding.dimensions)
    tokens = _tokens(chunks, settings.tokenizer)

    buffer = io.BytesIO()
    np.save(buffer, embeddings, allow_pickle=False)
    embeddings_data = buffer.getvalue()
    tokens_data = json.dumps(tokens, ensure_ascii=False).encode("utf-8")
    manifest = IndexManifest(
        **_inputs(chunks_sha256, len(chunks), settings),
        embeddings_sha256=_sha256(embeddings_data),
        tokens_sha256=_sha256(tokens_data),
    )

    index_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = index_dir / MANIFEST_FILENAME
    # The manifest goes first and comes back last: an interrupted build leaves "no index", and the
    # hashes would refuse a mix of old and new files anyway.
    manifest_path.unlink(missing_ok=True)
    (index_dir / EMBEDDINGS_FILENAME).write_bytes(embeddings_data)
    (index_dir / TOKENS_FILENAME).write_bytes(tokens_data)
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(temporary, manifest_path)
    return SearchIndex(chunks, embeddings, tokens, chunks_sha256)


def open_index(chunks_path: Path, index_dir: Path, settings: RetrievalSettings) -> SearchIndex:
    """Read the index, or raise UnusableIndexError if it isn't the one for these chunks and settings."""
    chunks, chunks_sha256 = load_chunks(chunks_path)
    manifest = _read_manifest(index_dir / MANIFEST_FILENAME)
    expected = _inputs(chunks_sha256, len(chunks), settings)
    changed = [name for name, value in expected.items() if getattr(manifest, name) != value]
    if changed:
        raise UnusableIndexError(f"the index is stale: {', '.join(changed)} changed since it was built")

    embeddings_data = _read_verified(index_dir / EMBEDDINGS_FILENAME, manifest.embeddings_sha256)
    tokens_data = _read_verified(index_dir / TOKENS_FILENAME, manifest.tokens_sha256)
    embeddings = np.load(io.BytesIO(embeddings_data), allow_pickle=False)
    return SearchIndex(chunks, embeddings, json.loads(tokens_data), chunks_sha256)


def _inputs(chunks_sha256: str, chunk_count: int, settings: RetrievalSettings) -> dict[str, object]:
    """Everything the content of the index depends on: the one list used to write and to check."""
    return {
        "chunks_sha256": chunks_sha256,
        "chunk_count": chunk_count,
        "model_repository": settings.embedding.repository,
        "model_revision": settings.embedding.revision,
        "model_file": settings.embedding.model_file,
        "tokenizer": settings.tokenizer,
        "tokenizer_code_sha256": _sha256(Path(tokenizer.__file__).read_text(encoding="utf-8").encode("utf-8")),
    }


def _tokens(chunks: tuple[Chunk, ...], settings: TokenizerSettings) -> list[list[str]]:
    return [tokenizer.tokenize(chunk.text, settings) for chunk in chunks]


def _check_embeddings(embeddings: np.ndarray, count: int, dimensions: int) -> None:
    if embeddings.shape != (count, dimensions):
        raise ValueError(f"the embedder returned {embeddings.shape}, expected {(count, dimensions)}")
    if not np.allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-3):
        raise ValueError("the embedder returned vectors that aren't normalized: cosine would be wrong")


def _read_manifest(path: Path) -> IndexManifest:
    try:
        return IndexManifest.model_validate_json(path.read_bytes())
    except FileNotFoundError as error:
        raise UnusableIndexError(f"there is no index in {path.parent.as_posix()}") from error
    except (OSError, ValidationError) as error:
        raise UnusableIndexError(f"{path.as_posix()} can't be read") from error


def _read_verified(path: Path, sha256: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise UnusableIndexError(f"{path.as_posix()} can't be read") from error
    if _sha256(data) != sha256:
        raise UnusableIndexError(f"{path.as_posix()} is not the file the index manifest describes")
    return data


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
