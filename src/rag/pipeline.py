"""End-to-end RAG pipeline: ingest -> retrieve -> generate with citations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from rag.chunking import Chunk, chunk_documents
from rag.embedders import make_embedder
from rag.generate import build_prompt, cited, is_refusal, ollama_chat
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever


@dataclass
class Answer:
    question: str
    answer: str
    refused: bool
    sources: list[dict]


class RAGPipeline:
    def __init__(self, embedder: str = "lsa", mode: str = "hybrid", llm: Callable[[str], str] = ollama_chat):
        self.embedder_spec, self.mode, self.llm = embedder, mode, llm
        self.chunks: list[Chunk] = []
        self.retriever = None

    def ingest(self, paths: list[Path], max_words: int = 180, overlap_words: int = 40) -> int:
        self.chunks += chunk_documents(paths, max_words, overlap_words)
        self._build()
        return len(self.chunks)

    def ingest_chunks(self, chunks: list[Chunk]) -> None:
        self.chunks += chunks
        self._build()

    def _build(self) -> None:
        texts = [c.text for c in self.chunks]
        bm25 = BM25Retriever(texts)
        if self.mode == "bm25":
            self.retriever = bm25
            return
        dense = DenseRetriever(texts, make_embedder(self.embedder_spec))
        self.retriever = dense if self.mode == "dense" else HybridRetriever([bm25, dense])

    def retrieve(self, question: str, k: int = 4) -> list[tuple[Chunk, float]]:
        if self.retriever is None:
            raise RuntimeError("ingest documents first")
        return [(self.chunks[i], s) for i, s in self.retriever.search(question, k)]

    def ask(self, question: str, k: int = 4) -> Answer:
        hits = self.retrieve(question, k)
        answer = self.llm(build_prompt(question, [c.text for c, _ in hits]))
        used = set(cited(answer))
        sources = [
            {"n": n, "id": c.id, "source": c.source, "page": c.meta.get("page"), "score": round(s, 4),
             "cited": n in used, "text": c.text[:300]}
            for n, (c, s) in enumerate(hits, start=1)
        ]
        return Answer(question=question, answer=answer, refused=is_refusal(answer), sources=sources)
