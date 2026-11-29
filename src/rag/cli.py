"""Command line:  python -m rag.cli docs/ "What does the policy say about refunds?" """
from __future__ import annotations

import argparse
from pathlib import Path

from rag.pipeline import RAGPipeline


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("docs", type=Path, help="file or folder of .pdf/.md/.txt")
    p.add_argument("question")
    p.add_argument("--embedder", default="lsa", help="lsa | ollama:nomic-embed-text | st:<hf model>")
    p.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    p.add_argument("-k", type=int, default=4)
    a = p.parse_args()
    files = [a.docs] if a.docs.is_file() else sorted(
        f for f in a.docs.rglob("*") if f.suffix.lower() in {".pdf", ".md", ".txt"}
    )
    pipe = RAGPipeline(embedder=a.embedder, mode=a.mode)
    print(f"indexed {pipe.ingest(files)} chunks from {len(files)} files")
    ans = pipe.ask(a.question, a.k)
    print("\n" + ans.answer + "\n")
    for s in ans.sources:
        mark = "*" if s["cited"] else " "
        print(f"{mark}[{s['n']}] {s['source']} p{s['page']}  score={s['score']}")


if __name__ == "__main__":
    main()
