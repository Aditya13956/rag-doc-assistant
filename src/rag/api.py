"""FastAPI service.

    uvicorn rag.api:app --app-dir src --port 8000

POST /ingest  (multipart: one or more .pdf/.md/.txt files)
POST /ask     {"question": "...", "k": 4}
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from rag.pipeline import RAGPipeline

app = FastAPI(title="RAG document assistant", version="0.1.0")
pipe = RAGPipeline(embedder=os.environ.get("RAG_EMBEDDER", "lsa"), mode=os.environ.get("RAG_MODE", "hybrid"))


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    k: int = Field(4, ge=1, le=10)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "chunks": len(pipe.chunks), "mode": pipe.mode, "embedder": pipe.embedder_spec}


@app.post("/ingest")
async def ingest(files: list[UploadFile] = File(...)) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        paths = []
        for f in files:
            name = Path(f.filename or "upload.txt").name
            if Path(name).suffix.lower() not in {".pdf", ".md", ".txt"}:
                raise HTTPException(400, f"unsupported file type: {name}")
            p = Path(tmp) / name
            p.write_bytes(await f.read())
            paths.append(p)
        n = pipe.ingest(paths)
    return {"files": [p.name for p in paths], "total_chunks": n}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    if not pipe.chunks:
        raise HTTPException(409, "ingest documents first")
    return pipe.ask(req.question, req.k).__dict__
