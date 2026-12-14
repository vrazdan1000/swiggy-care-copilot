"""Shared sentence-embedding setup (Parts C, D and E).

Uses the free, keyless all-MiniLM-L6-v2 model. By default it is downloaded once from the public
Hugging Face hub and cached locally. To use a copy already on disk, set the environment variable
SWIGGY_EMBED_MODEL to its folder, e.g.  export SWIGGY_EMBED_MODEL=/path/to/all-MiniLM-L6-v2
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

EMBED_MODEL = os.environ.get("SWIGGY_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_DIM = 384


@lru_cache(maxsize=1)
def get_encoder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL, device="cpu")


def embed(texts) -> np.ndarray:
    """Embed a list of strings; returns a float32 array of shape (n, 384)."""
    if isinstance(texts, str):
        texts = [texts]
    vecs = get_encoder().encode(list(texts), batch_size=64, convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == EMBED_DIM, f"expected {EMBED_DIM} columns, got {vecs.shape[1]}"
    return vecs.astype(np.float32)
