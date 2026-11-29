import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fastapi.testclient import TestClient  # noqa: E402

from rag.chunking import split_text  # noqa: E402
from rag.generate import REFUSAL, build_prompt, cited, is_refusal  # noqa: E402
from rag.pipeline import RAGPipeline  # noqa: E402

DOCS = {
    "turbine.md": "The GT-7 turbine must be inspected every 400 operating hours. "
                  "Blade vibration above 12 mm/s triggers an automatic shutdown.",
    "refunds.md": "Customers can request a refund within 30 days of purchase. "
                  "Refunds are paid to the original payment method within 7 business days.",
    "office.md": "The Bengaluru office is open Monday to Friday from 9 am to 6 pm.",
}


def _write_docs(tmp_path):
    paths = []
    for name, text in DOCS.items():
        p = tmp_path / name
        p.write_text(text)
        paths.append(p)
    return paths


def test_split_text_overlap():
    text = " ".join(f"Sentence number {i} is here." for i in range(100))
    chunks = split_text(text, max_words=50, overlap_words=10)
    assert len(chunks) > 1
    assert all(len(c.split()) <= 60 for c in chunks)
    assert chunks[0].split()[-5:] == chunks[1].split()[5:10]


def test_retrieval_modes_find_right_doc(tmp_path):
    for mode in ("bm25", "dense", "hybrid"):
        pipe = RAGPipeline(embedder="lsa:2", mode=mode, llm=lambda p: "x")
        pipe.ingest(_write_docs(tmp_path))
        top, _ = pipe.retrieve("How often is the turbine inspected?", k=1)[0]
        assert top.source == "turbine.md", mode


def test_ask_returns_citations_and_refusal(tmp_path):
    pipe = RAGPipeline(mode="bm25", llm=lambda p: "Within 30 days [1].")
    pipe.ingest(_write_docs(tmp_path))
    ans = pipe.ask("What is the refund window?", k=2)
    assert not ans.refused and ans.sources[0]["cited"] and ans.sources[0]["source"] == "refunds.md"
    assert is_refusal(REFUSAL) and cited("a [2] b [1][2]") == [1, 2]
    assert "[1] " in build_prompt("q", ["p1", "p2"])


def test_api_ingest_and_ask(tmp_path, monkeypatch):
    from rag import api

    monkeypatch.setattr(api.pipe, "llm", lambda p: "9 am to 6 pm [1].")
    c = TestClient(api.app)
    files = [("files", (n, t.encode(), "text/markdown")) for n, t in DOCS.items()]
    assert c.post("/ingest", files=files).json()["total_chunks"] == 3
    body = c.post("/ask", json={"question": "When is the office open?"}).json()
    assert body["sources"][0]["source"] == "office.md" and "9 am" in body["answer"]
