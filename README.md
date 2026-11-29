# RAG Document Assistant: Hybrid Retrieval, Local LLMs, and Measured Hallucination Control

![tests](https://github.com/Aditya13956/rag-doc-assistant/actions/workflows/ci.yml/badge.svg)

Ask questions about your own PDFs and notes. Answers come from a **local LLM (Ollama)** and **cite the passages they used**. When the documents don't contain the answer, the assistant **says it doesn't know** instead of making one up. The project includes a reproducible **evaluation harness**, so retrieval quality and abstention are measured rather than assumed.

**Stack:** Python · FAISS · BM25 · Ollama (Llama 3.2 / nomic-embed-text) · optional Hugging Face sentence-transformers · FastAPI · Docker Compose · pytest · GitHub Actions

## How it works

```
PDF / MD / TXT ──► sentence-aware chunking (180 words, 40 overlap)
                        │
           ┌────────────┴────────────┐
        BM25 (sparse)         Embeddings ─► FAISS (cosine)
           └──── Reciprocal Rank Fusion ─────┘
                        │ top-k passages, numbered
                        ▼
      Local LLM via Ollama: "answer ONLY from [1]..[k], cite them,
       else reply 'I don't know based on the provided documents.'"
                        │
                        ▼
            answer + cited sources (file, page, score)
```

- **Pluggable embedders:** `ollama:nomic-embed-text`, `st:<any HF sentence-transformers model>`, or `lsa`. LSA is a TF-IDF + SVD model that needs no download and keeps CI fully offline.
- **Three retrieval modes:** `bm25`, `dense`, and `hybrid`. Hybrid uses RRF, which fuses rankings, so BM25 scores and cosine similarities never need rescaling.
- **Fixed refusal string:** because the refusal text never changes, abstention is a measurable metric rather than a vibe.

## Evaluation

The benchmark is the **SQuAD v2.0 dev set** (CC BY-SA 4.0), used as an open-book corpus. All **1,204 paragraphs** are indexed, each question has to retrieve the paragraph it was written on, and the ~50% of questions that are *unanswerable* test whether the model abstains.

### Retrieval (measured, `python eval/retrieval_eval.py`, 2,000 sampled answerable questions, seed 0, CPU)

| Retriever | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 | **0.799** | **0.916** | **0.941** | **0.964** | **0.860** | 1.0 |
| Dense (LSA-256, offline baseline) | 0.651 | 0.828 | 0.881 | 0.932 | 0.748 | 4.8 |
| Hybrid RRF (BM25 + LSA) | 0.749 | 0.880 | 0.924 | 0.962 | 0.823 | 7.8 |

**Takeaway:** fusing BM25 with a *weaker* dense retriever made results **worse** than BM25 alone, because RRF weights both lists equally. Hybrid retrieval only helps when the dense model is competitive. To test that with neural embeddings, run:

```bash
ollama pull nomic-embed-text
python eval/retrieval_eval.py --embedders lsa ollama:nomic-embed-text
# or: pip install sentence-transformers && python eval/retrieval_eval.py --embedders st:sentence-transformers/all-MiniLM-L6-v2
```

### Answer quality and abstention (`eval/answer_eval.py`, needs Ollama)

This reports SQuAD exact match and token F1 on answerable questions, the **abstention rate on unanswerable questions**, and the false-refusal rate on answerable ones:

```bash
ollama pull llama3.2:3b
python eval/answer_eval.py --n 200 --llm llama3.2:3b --mode bm25
```

Results are written to `results/answer_eval_<model>.json`, and every answer is logged to `results/answers_<model>.jsonl` for error analysis.

## Run it

```bash
pip install -r requirements.txt
ollama pull llama3.2:3b && ollama pull nomic-embed-text

# CLI
PYTHONPATH=src python -m rag.cli ./my_docs "What is the refund window?" --embedder ollama:nomic-embed-text

# API
RAG_EMBEDDER=ollama:nomic-embed-text uvicorn rag.api:app --app-dir src --port 8000
curl -F "files=@handbook.pdf" localhost:8000/ingest
curl -H 'content-type: application/json' -d '{"question":"How many leave days?"}' localhost:8000/ask

# everything in Docker (API + Ollama)
docker compose up -d && docker compose exec ollama ollama pull llama3.2:3b && docker compose exec ollama ollama pull nomic-embed-text

pytest -q   # offline tests: chunking, all retrieval modes, citations, API
```

## Layout

```
src/rag/chunking.py    PDF/MD/TXT loading, sentence-aware chunking with overlap
src/rag/embedders.py   Ollama, sentence-transformers, LSA embedders
src/rag/retrievers.py  BM25, FAISS dense, RRF hybrid
src/rag/generate.py    grounded prompt, citations, refusal detection, Ollama client
src/rag/pipeline.py    ingest -> retrieve -> answer
src/rag/api.py         FastAPI /ingest /ask /health
eval/                  SQuAD v2 retrieval + answer/abstention benchmarks
```

## Credits

- SQuAD 2.0 (Rajpurkar, Jia & Liang, 2018), CC BY-SA 4.0. It is downloaded at runtime, not redistributed.
- Reciprocal Rank Fusion (Cormack, Clarke & Büttcher, 2009).
- [rank-bm25](https://github.com/dorianbrown/rank_bm25), [FAISS](https://github.com/facebookresearch/faiss), and [Ollama](https://github.com/ollama/ollama).
