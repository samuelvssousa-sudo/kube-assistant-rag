"""Texts → vectors (decision D13): bge-small-en-v1.5 on ONNX Runtime, through fastembed.

The weights are the official ones at a pinned commit, not the conversion fastembed would pick.
Only `index` may download them; a search never touches the network.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Protocol

import numpy as np

from kube_assistant.retrieval.settings import EmbeddingSettings

# What fastembed reads besides the weights.
_TOKENIZER_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
_BATCH_SIZE = 16


class Embedder(Protocol):
    """Anything that gives one L2-normalized row per text. Tests inject a fake one."""

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class ModelUnavailableError(Exception):
    """The embedding model isn't on this machine, or couldn't be downloaded."""


class FastEmbedEmbedder:
    def __init__(self, settings: EmbeddingSettings, *, allow_download: bool) -> None:
        self._model = _load_model(settings, allow_download=allow_download)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        # Texts of similar length share a batch, so little time goes into padding.
        by_length = sorted(range(len(texts)), key=lambda position: len(texts[position]))
        vectors = list(self._model.embed([texts[position] for position in by_length], batch_size=_BATCH_SIZE))
        result = np.empty((len(texts), len(vectors[0]) if vectors else 0), dtype=np.float32)
        result[by_length] = vectors
        return result


def _load_model(settings: EmbeddingSettings, *, allow_download: bool):  # noqa: ANN202 (third-party type)
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")      # harmless on Windows, and noisy
    # Imported here: they take seconds, and only commands that embed need them.
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType
    from huggingface_hub import snapshot_download

    try:
        directory = snapshot_download(
            settings.repository,
            revision=settings.revision,
            allow_patterns=[settings.model_file, *_TOKENIZER_FILES],
            local_files_only=not allow_download,
        )
    except Exception as error:      # the library raises many types: network, HTTP, missing files
        action = "could not be downloaded" if allow_download else "is not on this machine"
        raise ModelUnavailableError(
            f"model {settings.repository}@{settings.revision[:12]} {action} ({type(error).__name__})"
        ) from error

    name = f"{settings.repository}@{settings.revision}"
    if name not in {model["model"] for model in TextEmbedding.list_supported_models()}:
        TextEmbedding.add_custom_model(
            model=name,
            pooling=PoolingType.CLS,            # how bge models are trained to be read
            normalization=True,
            sources=ModelSource(hf=settings.repository),
            dim=settings.dimensions,
            model_file=settings.model_file,
        )
    return TextEmbedding(name, specific_model_path=directory)
