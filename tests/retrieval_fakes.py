"""A tiny knowledge base and a fake embedding model, so retrieval tests need no download."""

import re
from collections.abc import Sequence

import numpy as np

from kube_assistant.retrieval.settings import RetrievalSettings
from kube_assistant.schemas.chunk import Chunk

# The fake model knows these meanings, and nothing else: one dimension each, plus "other".
MEANINGS = (
    {"crash", "crashes", "crashloopbackoff", "dies", "restart"},
    {"memory", "ram", "oomkilled"},
    {"image", "registry", "download", "imagepullbackoff"},
)


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.texts += texts
        rows = []
        for text in texts:
            words = re.findall(r"[a-z]+", text.lower())
            counts = [sum(word in meaning for word in words) for meaning in MEANINGS]
            rows.append([*counts, 0.0 if any(counts) else 1.0])
        vectors = np.array(rows, dtype=np.float32)
        return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def make_chunk(slug: str, anchor: str, text: str) -> Chunk:
    url = f"https://kubernetes.io/docs/concepts/{slug}/#{anchor}"
    return Chunk(chunk_id=f"{slug}:{anchor}:0", page_slug=slug, url=url, section_anchors=[anchor], text=text)


CHUNKS = (
    make_chunk("pods", "restarts", "Pods › Restarts\n\nCrashLoopBackOff means a container crashes again and again."),
    make_chunk("pods", "oom", "Pods › Memory\n\nOOMKilled: the container used more memory than its limit."),
    make_chunk("images", "pull", "Images › Pull errors\n\nImagePullBackOff: the registry refused the image."),
    make_chunk("services", "ports", "Services › Ports\n\nThe targetPort of a Service is the port of the Pod."),
)

SETTINGS = RetrievalSettings.model_validate({
    "version": 1,
    "top_k": 2,
    "embedding": {
        "repository": "fake/model", "revision": "0" * 40, "model_file": "model.onnx",
        "dimensions": len(MEANINGS) + 1, "query_instruction": "Find: ",
    },
    "tokenizer": {"compounds": "keep", "stopwords": True},
    "bm25": {"k1": 1.5, "b": 0.75},
    "fusion": {"method": "rrf", "rrf_k": 60, "candidates": 20, "dense_weight": 0.5},
    "coverage": {"tuned_on": "dev", "min_bm25": 50, "min_dense": 0.9, "min_bm25_share": 0.5},
})


def with_changes(section: str, **values: object) -> RetrievalSettings:
    return SETTINGS.model_copy(update={section: getattr(SETTINGS, section).model_copy(update=values)})
