"""Hybrid search (BM25 + embeddings), rank fusion and the coverage check.

The orchestrator imports only this package, whose ``__all__`` is the public API: ``open_index`` refuses an index that is
missing, stale or damaged, and ``Retriever.search`` answers a turn. The experiments of evals/ use the modules.
"""

from kube_assistant.retrieval.embedder import FastEmbedEmbedder, ModelUnavailableError
from kube_assistant.retrieval.index import UnusableIndexError, open_index
from kube_assistant.retrieval.search import Retriever
from kube_assistant.retrieval.settings import RetrievalSettings, load_retrieval_settings

__all__ = [
    "FastEmbedEmbedder", "ModelUnavailableError", "RetrievalSettings", "Retriever", "UnusableIndexError",
    "load_retrieval_settings", "open_index",
]
