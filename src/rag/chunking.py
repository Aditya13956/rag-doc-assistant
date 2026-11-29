"""Load documents and split them into overlapping chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    meta: dict = field(default_factory=dict)


def load_text(path: Path) -> list[tuple[str, dict]]:
    """Return [(text, meta)] for a .pdf / .md / .txt file. PDFs yield one item per page."""
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader

        return [(p.extract_text() or "", {"page": i + 1}) for i, p in enumerate(PdfReader(path).pages)]
    return [(path.read_text(encoding="utf-8", errors="ignore"), {})]


_SENT = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, max_words: int = 180, overlap_words: int = 40) -> list[str]:
    """Greedy sentence packing into ~max_words chunks with word overlap.

    Splitting on sentence boundaries keeps facts intact; the overlap means a
    fact that straddles two chunks is still retrievable from either.
    """
    sents = [s.strip() for s in _SENT.split(re.sub(r"\s+", " ", text)) if s.strip()]
    chunks, cur = [], []
    for s in sents:
        words = s.split()
        if cur and len(cur) + len(words) > max_words:
            chunks.append(" ".join(cur))
            cur = cur[-overlap_words:] if overlap_words else []
        cur.extend(words)
    if cur:
        chunks.append(" ".join(cur))
    return chunks


def chunk_documents(paths: list[Path], max_words: int = 180, overlap_words: int = 40) -> list[Chunk]:
    out: list[Chunk] = []
    for path in paths:
        for text, meta in load_text(path):
            for j, piece in enumerate(split_text(text, max_words, overlap_words)):
                cid = f"{path.name}#{meta.get('page', 0)}-{j}"
                out.append(Chunk(id=cid, text=piece, source=path.name, meta=meta))
    return out
