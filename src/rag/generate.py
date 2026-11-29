"""Grounded answer generation with a local LLM via Ollama.

The prompt numbers each retrieved chunk, asks the model to cite chunk numbers,
and to reply with a fixed refusal string when the context does not contain the
answer. The refusal string lets us *measure* abstention instead of guessing at
hallucination rates.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request

REFUSAL = "I don't know based on the provided documents."

SYSTEM = (
    "You answer questions using ONLY the numbered context passages. "
    "Cite the passages you used like [1] or [2][3]. "
    f'If the passages do not contain the answer, reply exactly: "{REFUSAL}" '
    "Keep answers short; for factual questions give just the fact."
)


def build_prompt(question: str, passages: list[str]) -> str:
    ctx = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
    return f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def ollama_chat(prompt: str, model: str | None = None, host: str | None = None, temperature: float = 0.0) -> str:
    host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
    body = {
        "model": model or os.environ.get("RAG_LLM", "llama3.2:3b"),
        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    req = urllib.request.Request(
        f"{host}/api/chat", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=300) as r:  # noqa: S310 (local service)
        return json.loads(r.read())["message"]["content"].strip()


def is_refusal(answer: str) -> bool:
    return "don't know" in answer.lower() or "do not know" in answer.lower()


def cited(answer: str) -> list[int]:
    return sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer)})
