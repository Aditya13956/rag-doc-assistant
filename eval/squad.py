"""SQuAD v2.0 dev set (CC BY-SA 4.0) as a retrieval + QA benchmark.

Corpus  = every paragraph in the dev set (1,204 passages across 35 Wikipedia articles).
Queries = questions; the gold passage is the paragraph the question was written on.
Unanswerable questions (is_impossible) test whether the generator abstains.
"""
from __future__ import annotations

import json
import random
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

URL = "https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v2.0.json"
CACHE = ROOT / "data" / "dev-v2.0.json"


def load(n_questions: int | None = None, seed: int = 0, answerable_only: bool = False):
    if not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(URL, timeout=120) as r:  # noqa: S310 (fixed host)
            CACHE.write_bytes(r.read())
    data = json.loads(CACHE.read_text())["data"]
    passages, questions = [], []
    for art in data:
        for para in art["paragraphs"]:
            pid = len(passages)
            passages.append({"id": pid, "title": art["title"], "text": para["context"]})
            for qa in para["qas"]:
                if answerable_only and qa["is_impossible"]:
                    continue
                questions.append({
                    "q": qa["question"], "pid": pid, "impossible": qa["is_impossible"],
                    "answers": sorted({a["text"] for a in qa["answers"]}),
                })
    if n_questions:
        questions = random.Random(seed).sample(questions, n_questions)
    return passages, questions
