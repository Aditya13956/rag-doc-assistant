"""Pluggable text embedders.

* OllamaEmbedder              - local model served by Ollama (e.g. nomic-embed-text)
* SentenceTransformerEmbedder - any Hugging Face sentence-transformers model
* LSAEmbedder                 - TF-IDF + truncated SVD; no download, runs anywhere
                                (used in CI and as a cheap dense baseline)
"""
from __future__ import annotations

import json
import os
import urllib.request
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


class LSAEmbedder:
    def __init__(self, dim: int = 256, seed: int = 0):
        self.dim, self.seed, self.name = dim, seed, f"lsa{dim}"

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.tfidf = TfidfVectorizer(sublinear_tf=True, stop_words="english", min_df=1)
        x = self.tfidf.fit_transform(texts)
        self.svd = TruncatedSVD(n_components=min(self.dim, x.shape[1] - 1), random_state=self.seed)
        return self.svd.fit_transform(x)

    def embed_query(self, text: str) -> np.ndarray:
        return self.svd.transform(self.tfidf.transform([text]))[0]


class SentenceTransformerEmbedder:
    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.model, self.name = SentenceTransformer(model), model.split("/")[-1]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=64, show_progress_bar=False)

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode([text])[0]


class OllamaEmbedder:
    """Calls Ollama's /api/embed endpoint (Ollama >= 0.3)."""

    def __init__(self, model: str = "nomic-embed-text", host: str | None = None, batch: int = 64):
        self.model, self.batch, self.name = model, batch, model
        self.host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")

    def _embed(self, texts: list[str]) -> np.ndarray:
        req = urllib.request.Request(
            f"{self.host}/api/embed",
            data=json.dumps({"model": self.model, "input": texts}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (local service)
            return np.asarray(json.loads(r.read())["embeddings"], dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(texts[i : i + self.batch]) for i in range(0, len(texts), self.batch)])

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text])[0]


def make_embedder(spec: str) -> Embedder:
    """'lsa', 'ollama:nomic-embed-text', 'st:sentence-transformers/all-MiniLM-L6-v2'."""
    kind, _, arg = spec.partition(":")
    if kind == "lsa":
        return LSAEmbedder(int(arg) if arg else 256)
    if kind == "ollama":
        return OllamaEmbedder(arg or "nomic-embed-text")
    if kind == "st":
        return SentenceTransformerEmbedder(arg or "sentence-transformers/all-MiniLM-L6-v2")
    raise ValueError(f"unknown embedder spec {spec!r}")
