"""Part D - prompt builder, deterministic mock LLM and the grounded answer() function.

No LLM API, key or network call is used anywhere: mock_llm is plain Python.
"""
from __future__ import annotations

import os
import re

from src.rag import SECTION_STORE, retrieve

SYSTEM_PROMPT_PATH = os.path.join("prompts", "system_prompt.md")
NO_POLICY = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT"
MAX_WORDS = 79                      # "under 80 words"

# Minimum top-1 cosine score for the retrieved context to count as sufficient.
# Chosen in docs/rag_report.md section 5 on a separate calibration set (not on the 15 evaluation questions).
MIN_SCORE = 0.22

_SECTION = re.compile(r"^## ([A-Za-z][A-Za-z ]*)\n(.*?)(?=^## |\Z)", flags=re.M | re.S)
_CHUNK_LINE = re.compile(r"^- \[([^\]]+)\] (.*)$", flags=re.M)


def load_static_prompt(path: str = SYSTEM_PROMPT_PATH) -> dict:
    """Return the static sections (Goal, Constraint, Format, Example) of prompts/system_prompt.md."""
    with open(path, encoding="utf-8") as f:
        return {m.group(1).strip(): m.group(2).strip() for m in _SECTION.finditer(f.read())}


def _one_line(s: str) -> str:
    s = re.sub(r"^(?:## )?(P\d\d - [^\n]+)\n", r"\1. ", s.strip())     # "## P02 - Refund Timelines\n..." -> "P02 - Refund Timelines. ..."
    return re.sub(r"\s+", " ", s.replace("## ", "")).strip()


def build_prompt(query: str, chunks: list[dict] | None, history: list[dict] | None = None,
                 sufficient: bool = True, extra: list[dict] | None = None) -> str:
    """Build the full prompt string with labelled sections:
    Goal, Context, Conversation history, Question, Constraint, Format, Example.

    chunks: dicts with 'tag' (policy ID such as 'P05', or 'MEMORY') and 'text'; each is written as
    '- [TAG] text'. Pass sufficient=False (or no chunks) to mark the context as INSUFFICIENT.
    history: list of {'role': 'user'|'AI', 'text': ...} turns (the memory buffer view).
    extra: further chunks (e.g. [MEMORY] key facts and recalled turns, Part E) listed after the main chunks;
    they are also listed under an INSUFFICIENT marker, which still makes the mock LLM refuse.
    """
    static = load_static_prompt()
    lines = [f"- [{c['tag']}] {_one_line(c['text'])}" for c in (extra or [])]
    if sufficient and chunks:
        context = "\n".join([f"- [{c['tag']}] {_one_line(c['text'])}" for c in chunks] + lines)
    else:
        context = "\n".join([f"{INSUFFICIENT} (no policy chunk reached the minimum similarity score)"] + lines)
    hist = "\n".join(f"{h['role']}: {_one_line(h['text'])}" for h in (history or [])) or "(none)"
    return "\n\n".join([
        f"## Goal\n{static['Goal']}",
        f"## Context\n{context}",
        f"## Conversation history\n{hist}",
        f"## Question\n{_one_line(query)}",
        f"## Constraint\n{static['Constraint']}",
        f"## Format\n{static['Format']}",
        f"## Example\n{static['Example']}",
    ])


def _content_words(s: str) -> set[str]:
    from src.text import preprocess
    return set(preprocess(s))


def mock_llm(prompt: str) -> str:
    """Deterministic stand-in for an LLM.

    Parses the Context section of the prompt. If it is marked INSUFFICIENT (or empty) it returns exactly
    'No policy found for this question.'. Otherwise it answers only from the FIRST context chunk:
    - a [MEMORY] chunk or a tool-result chunk is short and already phrased as facts, so it is used whole;
    - a policy chunk: the policy heading is dropped and the sentences that share a content word with the
      question are kept (all sentences if none do).
    The answer is cut to under 80 words and ends with the chunk's source tag in square brackets.
    """
    sections = {m.group(1).strip(): m.group(2).strip() for m in _SECTION.finditer(prompt)}
    context = sections.get("Context", "")
    first = _CHUNK_LINE.search(context)
    if context.startswith(INSUFFICIENT) or first is None:
        return NO_POLICY
    tag, text = first.group(1).strip(), first.group(2).strip()
    question = sections.get("Question", "")

    if tag == "MEMORY" or text.startswith("Tool result"):
        body = re.sub(r"^Tool result \([^)]*\):\s*", "", text)
    else:
        body = re.sub(r"^P\d\d - [^.]+\.\s*", "", text).strip()        # drop the "P02 - Refund Timelines." heading
        sentences = re.split(r"(?<=[.!?])\s+", body)
        q = _content_words(question)
        keep = [s for s in sentences if q & _content_words(s)]
        body = " ".join(keep or sentences)
    words = body.split()
    if len(words) > MAX_WORDS - 1:                                       # leave room for the tag
        body = " ".join(words[:MAX_WORDS - 1]).rstrip(",;") + "..."
    return f"{body} [{tag}]"


def answer_details(query: str, k: int = 3, store=SECTION_STORE) -> dict:
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt and call mock_llm; returns everything."""
    hits = retrieve(query, k=k, store=store)
    top = hits[0]["score"] if hits else float("-inf")
    sufficient = top >= MIN_SCORE
    chunks = [{"tag": h.get("policy_id", h["chunk_id"]), "text": h["text"]} for h in hits] if sufficient else []
    prompt = build_prompt(query, chunks, history=[], sufficient=sufficient)
    return {"query": query, "hits": hits, "top_score": top, "sufficient": sufficient, "prompt": prompt,
            "answer": mock_llm(prompt)}


def answer(query: str) -> str:
    """Grounded answer to a policy question (Part D): retrieve top chunks, check MIN_SCORE, prompt, mock LLM."""
    return answer_details(query)["answer"]
