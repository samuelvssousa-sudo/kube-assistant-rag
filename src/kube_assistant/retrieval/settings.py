"""config/retrieval.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field

from kube_assistant.strict_model import StrictModel
from kube_assistant.yaml_files import load_yaml_model


class EmbeddingSettings(StrictModel):
    repository: str
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")      # a commit, never a branch: branches move
    model_file: str
    dimensions: int = Field(gt=0)
    query_instruction: str = ""


class TokenizerSettings(StrictModel):
    compounds: Literal["split", "keep", "both"]
    stopwords: bool                                       # true: English stopwords are dropped


class Bm25Settings(StrictModel):
    k1: float = Field(ge=0)
    b: float = Field(ge=0, le=1)


class FusionSettings(StrictModel):
    method: Literal["rrf", "weighted", "bm25", "dense"]
    rrf_k: int = Field(gt=0)
    candidates: int = Field(gt=0)
    dense_weight: float = Field(ge=0, le=1)


class CoverageSettings(StrictModel):
    tuned_on: Literal["dev"]                              # never the test split (evaluation §2.4)
    min_bm25: float = Field(ge=0)
    min_dense: float = Field(ge=0, le=1)
    min_bm25_share: float = Field(gt=0, le=1)             # for questions too short to reach min_bm25


class RetrievalSettings(StrictModel):
    version: Literal[1]
    top_k: int = Field(gt=0)
    embedding: EmbeddingSettings
    tokenizer: TokenizerSettings
    bm25: Bm25Settings
    fusion: FusionSettings
    coverage: CoverageSettings


def load_retrieval_settings(path: Path) -> RetrievalSettings:
    return load_yaml_model(path, RetrievalSettings)
