"""Part E - conversation memory: buffer, key facts and vector memory, with a context-window guard."""
from __future__ import annotations

import re

import numpy as np

MAX_CONTEXT_TOKENS = 150            # tokens approximated as whitespace-separated words

_NAME_RE = re.compile(r"\b(?:I am|I'm|My name is|my name is)\s+([A-Z][a-zA-Z]+)")
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][a-zA-Z]+)")
_ORDER_RE = re.compile(r"\bORD\d{6}\b")


def count_tokens(text: str) -> int:
    return len(str(text).split())


class Memory:
    """Three memory parts for one conversation.

    buffer      : list of {"role": "user" | "AI", "text": ...}, every turn kept
    key_facts   : dict with name, city and last_order_id, updated every user turn (read with .get())
    vectors     : list of {"turn", "text", "vector"} for every user turn (all-MiniLM-L6-v2)
    """

    def __init__(self):
        self.buffer: list[dict] = []
        self.key_facts: dict = {}
        self.vectors: list[dict] = []
        self.turn = 0

    # ------------------------------------------------------------- key facts
    def update_key_facts(self, text: str) -> None:
        m = _NAME_RE.search(text)
        if m:
            self.key_facts["name"] = m.group(1)
        m = _CITY_RE.search(text)
        if m:
            self.key_facts["city"] = m.group(1)
        ids = _ORDER_RE.findall(text)
        if ids:
            self.key_facts["last_order_id"] = ids[-1]

    def fact(self, key: str, default=None):
        return self.key_facts.get(key, default)

    def key_facts_text(self) -> str:
        return (f"Key facts: customer name = {self.key_facts.get('name', 'unknown')}; "
                f"city = {self.key_facts.get('city', 'unknown')}; "
                f"last order ID mentioned = {self.key_facts.get('last_order_id', 'none')}.")

    # ---------------------------------------------------------------- buffer
    def add_user_turn(self, text: str) -> int:
        """Store a user turn in the buffer and the vector memory; returns its turn number (1-based)."""
        from src.embeddings import embed
        self.turn += 1
        self.buffer.append({"role": "user", "text": text, "turn": self.turn})
        self.vectors.append({"turn": self.turn, "text": text, "vector": embed([text])[0]})
        return self.turn

    def add_ai_turn(self, text: str) -> None:
        self.buffer.append({"role": "AI", "text": text, "turn": self.turn})

    def history_for_prompt(self, max_tokens: int = MAX_CONTEXT_TOKENS) -> tuple[list[dict], int, bool]:
        """Most recent buffer turns that fit within max_tokens (approximate tokens = words).

        Returns (turns in chronological order, tokens used, whether older turns were dropped).
        Dropped turns stay in self.buffer, the vector memory and the key facts; only this view is trimmed."""
        view, used = [], 0
        for t in reversed(self.buffer):
            n = count_tokens(t["text"])
            if used + n > max_tokens:
                break
            view.append(t)
            used += n
        view.reverse()
        return view, used, len(view) < len(self.buffer)

    # --------------------------------------------------------- vector memory
    def recall(self, query: str, k: int = 2, exclude_turn: int | None = None) -> list[dict]:
        """The k past user turns most similar to the query (cosine similarity), as {turn, text, score}."""
        from src.embeddings import embed
        from src.rag import cosine_sim
        cands = [v for v in self.vectors if v["turn"] != exclude_turn]
        if not cands:
            return []
        q = embed([query])[0]
        scored = [{"turn": v["turn"], "text": v["text"], "score": cosine_sim(q, v["vector"])} for v in cands]
        scored.sort(key=lambda d: d["score"], reverse=True)
        return scored[:k]

    def to_dict(self) -> dict:
        return {"turns": self.turn, "key_facts": dict(self.key_facts), "buffer_turns": len(self.buffer),
                "vector_entries": len(self.vectors), "vector_dims": int(np.asarray(self.vectors[0]["vector"]).shape[0]) if self.vectors else 0}
