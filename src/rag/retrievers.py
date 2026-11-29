"""Sparse, dense and hybrid retrievers over a list of chunk texts.

Every retriever exposes `search(query, k) -> list[(doc_index, score)]`.
"""
from __future__ import annotations

import re
from typing import Protocol

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from rag.embedders import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")
STOP = frozenset(
    "a an the of to in on for and or is are was were be been by with as at from that this it its "
    "what which who whom when where why how did does do".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOP]


class Retriever(Protocol):
    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]: ...


class BM25Retriever:
    name = "bm25"

    def __init__(self, texts: list[str]):
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argpartition(-scores, min(k, len(scores) - 1))[:k]
        top = top[np.argsort(-scores[top])]
        return [(int(i), float(scores[i])) for i in top]


class DenseRetriever:
    """Cosine similarity with a FAISS inner-product index over L2-normalised vectors."""

    def __init__(self, texts: list[str], embedder: Embedder):
        self.embedder = embedder
        self.name = f"dense:{embedder.name}"
        vecs = embedder.embed_documents(texts).astype(np.float32)
        faiss.normalize_L2(vecs)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = self.embedder.embed_query(query).astype(np.float32)[None, :]
        faiss.normalize_L2(q)
        scores, idx = self.index.search(q, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]


class HybridRetriever:
    """Reciprocal Rank Fusion (Cormack et al., 2009) of several retrievers.

    RRF only uses ranks, so BM25 scores and cosine similarities never need to
    be put on the same scale.
    """

    def __init__(self, retrievers: list[Retriever], k_rrf: int = 60, depth: int = 50):
        self.retrievers, self.k_rrf, self.depth = retrievers, k_rrf, depth
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        fused: dict[int, float] = {}
        for r in self.retrievers:
            for rank, (i, _) in enumerate(r.search(query, self.depth)):
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.k_rrf + rank + 1)
        return sorted(fused.items(), key=lambda t: -t[1])[:k]
