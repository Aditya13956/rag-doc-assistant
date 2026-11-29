"""End-to-end answer quality with a local LLM (needs Ollama running).

    ollama pull llama3.2:3b
    python eval/answer_eval.py --n 200 --llm llama3.2:3b

Reports, on a seeded sample of SQuAD v2 dev questions:
* EM / token-F1 on answerable questions (official SQuAD normalisation)
* abstention rate on unanswerable questions (higher = fewer hallucinations)
* false-refusal rate on answerable questions
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import string

from squad import ROOT, load

from rag.chunking import Chunk
from rag.generate import is_refusal, ollama_chat
from rag.pipeline import RAGPipeline


def _norm(s: str) -> str:
    s = "".join(ch for ch in s.lower() if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred: str, gold: str) -> float:
    p, g = _norm(pred).split(), _norm(gold).split()
    common = sum((collections.Counter(p) & collections.Counter(g)).values())
    if not common:
        return 0.0
    prec, rec = common / len(p), common / len(g)
    return 2 * prec * rec / (prec + rec)


def strip_citations(ans: str) -> str:
    return re.sub(r"\[\d+\]", "", ans).strip()


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--n", type=int, default=200)
    a.add_argument("--llm", default="llama3.2:3b")
    a.add_argument("--embedder", default="lsa")
    a.add_argument("--mode", default="bm25", choices=["bm25", "dense", "hybrid"])
    a.add_argument("-k", type=int, default=4)
    args = a.parse_args()

    passages, questions = load(args.n)
    pipe = RAGPipeline(embedder=args.embedder, mode=args.mode,
                       llm=lambda prompt: ollama_chat(prompt, model=args.llm))
    pipe.ingest_chunks([Chunk(id=str(p["id"]), text=f"{p['title'].replace('_', ' ')}. {p['text']}",
                              source=p["title"]) for p in passages])
    rows = []
    for i, q in enumerate(questions, 1):
        ans = pipe.ask(q["q"], args.k)
        pred = strip_citations(ans.answer)
        rows.append({
            "q": q["q"], "impossible": q["impossible"], "pred": ans.answer, "refused": is_refusal(ans.answer),
            "em": max((float(_norm(pred) == _norm(g)) for g in q["answers"]), default=0.0),
            "f1": max((f1(pred, g) for g in q["answers"]), default=0.0),
            "gold_retrieved": any(s["id"] == str(q["pid"]) for s in ans.sources),
        })
        if i % 25 == 0:
            print(f"{i}/{len(questions)}")
    ans_rows = [r for r in rows if not r["impossible"]]
    imp_rows = [r for r in rows if r["impossible"]]
    summary = {
        "llm": args.llm, "mode": args.mode, "k": args.k, "n": len(rows),
        "answerable": len(ans_rows), "unanswerable": len(imp_rows),
        "exact_match": sum(r["em"] for r in ans_rows) / len(ans_rows),
        "f1": sum(r["f1"] for r in ans_rows) / len(ans_rows),
        "false_refusal_rate": sum(r["refused"] for r in ans_rows) / len(ans_rows),
        "abstain_rate_unanswerable": sum(r["refused"] for r in imp_rows) / max(len(imp_rows), 1),
        "gold_passage_retrieved": sum(r["gold_retrieved"] for r in ans_rows) / len(ans_rows),
    }
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    (out / f"answers_{args.llm.replace(':', '_')}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    (out / f"answer_eval_{args.llm.replace(':', '_')}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
