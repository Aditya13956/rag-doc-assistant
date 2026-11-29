"""Retrieval benchmark: Recall@k and MRR@10 on SQuAD v2 dev (answerable questions).

    python eval/retrieval_eval.py                                  # bm25, lsa, hybrid
    python eval/retrieval_eval.py --embedders lsa ollama:nomic-embed-text st:sentence-transformers/all-MiniLM-L6-v2
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
from squad import ROOT, load

from rag.embedders import make_embedder
from rag.retrievers import BM25Retriever, DenseRetriever, HybridRetriever


def evaluate(retriever, questions, ks=(1, 3, 5, 10)) -> dict:
    hits = {k: 0 for k in ks}
    rr = 0.0
    t0 = time.perf_counter()
    for q in questions:
        ranked = [i for i, _ in retriever.search(q["q"], max(ks))]
        if q["pid"] in ranked:
            r = ranked.index(q["pid"]) + 1
            rr += 1 / r
            for k in ks:
                hits[k] += r <= k
    n = len(questions)
    return {"retriever": retriever.name, **{f"recall@{k}": hits[k] / n for k in ks},
            "mrr@10": rr / n, "ms_per_query": 1000 * (time.perf_counter() - t0) / n}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--embedders", nargs="*", default=["lsa"])
    p.add_argument("--n", type=int, default=2000, help="questions sampled (seed 0)")
    a = p.parse_args()
    passages, questions = load(a.n, answerable_only=True)
    texts = [f"{p['title'].replace('_', ' ')}. {p['text']}" for p in passages]
    print(f"{len(passages)} passages, {len(questions)} questions")
    bm25 = BM25Retriever(texts)
    rows = [evaluate(bm25, questions)]
    for spec in a.embedders:
        dense = DenseRetriever(texts, make_embedder(spec))
        rows.append(evaluate(dense, questions))
        rows.append(evaluate(HybridRetriever([bm25, dense]), questions))
    df = pd.DataFrame(rows)
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "retrieval.csv", index=False, float_format="%.4f")
    print(df.round(3).to_markdown(index=False))


if __name__ == "__main__":
    main()
