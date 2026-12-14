"""Part C - ticket text cleaning, a manual TF-IDF, the ticket MLP and classify_ticket.

Training and the report live in src/text_train.py (python -m src.text_train).
"""
from __future__ import annotations

import math
import os
import re
from collections import Counter

import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

CATEGORIES = ["late_delivery", "wrong_or_missing_item", "payment_failure", "refund_status", "food_quality",
              "app_or_account"]
TFIDF_MODEL = os.path.join("models", "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join("models", "ticket_mlp_v1.pt")
ROUTING_CLASSIFIER = "mlp"     # chosen in docs/text_report.md section 6 ("tfidf" or "mlp")

_URL = re.compile(r"(https?://\S+|www\.\S+)")
_ORDER_REF = re.compile(r"(order\s*#\s*ord\d+|#?\bord\d+)")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_NON_LETTER = re.compile(r"[^a-z\s]")        # punctuation, digits and underscores
_STEMMER = PorterStemmer()
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS)


def clean_text(s: str) -> list[str]:
    """Lowercase; remove web addresses, order references, mentions and hashtags (regex);
    remove punctuation and digits; split into word tokens."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)      # before hashtags, so "order #ord000123" goes as one unit
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def light_clean(s: str) -> str:
    """clean_text joined back into a string (used for sentence embeddings: no stop-word removal, no stemming)."""
    return " ".join(clean_text(s))


def preprocess(s: str) -> list[str]:
    """clean_text, then drop English stop words (scikit-learn list) and apply Porter stemming."""
    return [_STEMMER.stem(t) for t in clean_text(s) if t not in STOP_WORDS]


def tfidf_manual(corpus, doc_index: int, term: str) -> float:
    """TF-IDF of `term` in document `doc_index`.

    corpus: list of documents, each a list of tokens or a whitespace-separated string.
    tf  = (count of term in the document) / (total terms in the document)
    idf = log(total documents / documents containing the term)      (natural log)
    """
    docs = [d.split() if isinstance(d, str) else list(d) for d in corpus]
    doc = docs[doc_index]
    tf = Counter(doc)[term] / len(doc) if doc else 0.0
    df = sum(1 for d in docs if term in d)
    idf = math.log(len(docs) / df) if df else 0.0
    return tf * idf


# ------------------------------------------------------------------ the MLP
def _torch():
    import torch
    return torch


def make_mlp(in_dim: int = 384, hidden: int = 128, n_classes: int = 6, dropout: float = 0.3):
    """384 -> 128 -> ReLU -> Dropout -> 6 logits."""
    nn = _torch().nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


# ---------------------------------------------------------- classify_ticket
_LOADED: dict = {}


def _tfidf():
    if "tfidf" not in _LOADED:
        import joblib
        _LOADED["tfidf"] = joblib.load(TFIDF_MODEL)
    return _LOADED["tfidf"]


def _mlp():
    if "mlp" not in _LOADED:
        torch = _torch()
        net = make_mlp()
        net.load_state_dict(torch.load(MLP_MODEL, map_location="cpu", weights_only=True))
        net.eval()
        _LOADED["mlp"] = net
    return _LOADED["mlp"]


def classify_ticket(text: str, classifier: str = ROUTING_CLASSIFIER) -> tuple[str, float]:
    """Route a ticket: returns (category, confidence) where confidence is the top class probability."""
    if classifier == "tfidf":
        pipe = _tfidf()
        proba = pipe.predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(pipe.classes_[i]), float(proba[i])
    torch = _torch()
    from src.embeddings import embed
    with torch.no_grad():
        logits = _mlp()(torch.from_numpy(embed([light_clean(text)])))
        proba = torch.softmax(logits, dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return CATEGORIES[i], float(proba[i])
