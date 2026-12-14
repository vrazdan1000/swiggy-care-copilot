"""Part D - chunking the policy handbook, embeddings, a plain-file vector store and retrieval.

Run from the repository root:  python -m src.rag
Writes data/processed/policy_store_sections.jsonl and data/processed/policy_store_fixed.jsonl.
The evaluation and report are produced by python -m src.rag_eval.
"""
from __future__ import annotations

import json
import os
import re

import numpy as np

from src.embeddings import EMBED_DIM, embed

POLICIES_PATH = os.path.join("data", "raw", "policies.md")
SECTION_STORE = os.path.join("data", "processed", "policy_store_sections.jsonl")
FIXED_STORE = os.path.join("data", "processed", "policy_store_fixed.jsonl")
FIXED_SIZE = 200
_SECTION_RE = re.compile(r"^## (P\d\d) - ([^\n]+)\n", flags=re.M)


def read_policies(path: str = POLICIES_PATH) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text: str) -> list[dict]:
    """One chunk per policy section, keeping the policy ID. Each chunk: chunk_id (= policy ID), policy_id,
    title, text (heading + body), start/end character offsets in the handbook."""
    heads = list(_SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.start():end].strip()
        chunks.append({"chunk_id": m.group(1), "policy_id": m.group(1), "title": m.group(2).strip(),
                       "text": body, "start": m.start(), "end": m.start() + len(body)})
    return chunks


def fixed_chunks(text: str, size: int = FIXED_SIZE) -> list[dict]:
    """Cut the whole handbook into consecutive chunks of `size` characters (the last one may be shorter)."""
    return [{"chunk_id": f"F{i // size:02d}", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for i in range(0, len(text), size)]


def section_spans(text: str) -> dict:
    return {c["policy_id"]: (c["start"], c["end"]) for c in section_chunks(text)}


def overlapping_policies(chunk: dict, spans: dict) -> list[str]:
    """Policy IDs whose section text overlaps this chunk's character span."""
    return [pid for pid, (s, e) in spans.items() if chunk["start"] < e and s < chunk["end"]]


def cosine_sim(a, b) -> float:
    """Cosine similarity from the dot product and the vector magnitudes."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    na, nb = np.sqrt(np.dot(a, a)), np.sqrt(np.dot(b, b))
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


# ------------------------------------------------------------------ the store
def build_store(chunks: list[dict], path: str) -> None:
    """Embed chunks and write one JSON object per line: chunk_id, text, vector (+ metadata)."""
    vecs = embed([c["text"] for c in chunks])
    assert vecs.shape == (len(chunks), EMBED_DIM), vecs.shape
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({**c, "vector": [float(x) for x in v]}) + "\n")


_STORES: dict = {}


def load_store(path: str = SECTION_STORE) -> list[dict]:
    if path not in _STORES:
        with open(path, encoding="utf-8") as f:
            _STORES[path] = [json.loads(line) for line in f if line.strip()]
    return _STORES[path]


def retrieve(query: str, k: int = 3, store=SECTION_STORE) -> list[dict]:
    """Embed the query with the same model, score every chunk by cosine similarity and return the top k
    as dicts with chunk_id, text and score, in descending score order. `store` is a path or a loaded list."""
    entries = load_store(store) if isinstance(store, str) else store
    q = embed([query])[0]
    scored = [{"chunk_id": e["chunk_id"], "text": e["text"], "score": cosine_sim(q, e["vector"]),
               **({"policy_id": e["policy_id"]} if "policy_id" in e else {})} for e in entries]
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:k]


# --------------------------------------------------------- keyword baseline
def _keyword_tokens(s: str) -> set[str]:
    from src.text import STOP_WORDS
    return {w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP_WORDS}


def keyword_retrieve(query: str, k: int = 3, store=SECTION_STORE) -> list[dict]:
    """Baseline: score = number of distinct query words (lowercased, stop words removed) that appear in the chunk.
    Ties keep handbook order (stable sort)."""
    entries = load_store(store) if isinstance(store, str) else store
    q = _keyword_tokens(query)
    scored = [{"chunk_id": e["chunk_id"], "text": e["text"], "score": float(len(q & _keyword_tokens(e["text"]))),
               **({"policy_id": e["policy_id"]} if "policy_id" in e else {})} for e in entries]
    scored.sort(key=lambda d: d["score"], reverse=True)
    return scored[:k]


def main() -> None:
    text = read_policies()
    sec, fix = section_chunks(text), fixed_chunks(text)
    assert len(sec) == 12 and [c["policy_id"] for c in sec] == [f"P{i:02d}" for i in range(1, 13)]
    build_store(sec, SECTION_STORE)
    build_store(fix, FIXED_STORE)
    print("section chunks", len(sec), "fixed chunks", len(fix))


if __name__ == "__main__":
    main()
