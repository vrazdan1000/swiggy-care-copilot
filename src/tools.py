"""Part E - the agent's four tools. Each is a plain function that returns a dictionary and never raises
on bad input: malformed or unknown order IDs come back as {"error": ...}."""
from __future__ import annotations

import os
import re

import pandas as pd

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_RE = re.compile(r"^ORD\d{6}$")
P01_TIERS = [(60, 100), (30, 50)]          # (minimum delay in minutes, INR credit), policy P01
_ORDERS: dict = {}


def _orders() -> pd.DataFrame:
    if "df" not in _ORDERS:
        _ORDERS["df"] = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    return _ORDERS["df"]


def _validate(order_id) -> str | None:
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"
    if order_id not in _orders().index:
        return f"order {order_id} not found"
    return None


def get_order_details(order_id: str) -> dict:
    """Look up an order in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min,
    order_value_inr and membership_level; or {"error": ...} if the ID is malformed (must be ORD + six digits)
    or not found.
    """
    err = _validate(order_id)
    if err:
        return {"error": err, "order_id": order_id}
    r = _orders().loc[order_id]
    return {"order_id": order_id, "city": r["city"], "payment_mode": r["payment_mode"],
            "promised_eta_min": int(r["promised_eta_min"]), "actual_delivery_min": int(r["actual_delivery_min"]),
            "delay_min": int(r["actual_delivery_min"] - r["promised_eta_min"]),
            "order_value_inr": int(r["order_value_inr"]), "membership_level": r["membership_level"]}


def check_delay_compensation(order_id: str) -> dict:
    """Apply policy P01 exactly: delay >= 60 minutes -> INR 100; delay >= 30 minutes -> INR 50; otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    amount = next((inr for limit, inr in P01_TIERS if d["delay_min"] >= limit), 0)
    return {"order_id": order_id, "delay_min": d["delay_min"], "promised_eta_min": d["promised_eta_min"],
            "actual_delivery_min": d["actual_delivery_min"], "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id: str) -> dict:
    """Refund-risk probability of an order from models/model_v2.pkl.

    Builds the order's features with the Part A functions (via src.predict.predict_one) and returns
    order_id, risk_probability, is_high_risk (probability >= RISK_THRESHOLD), threshold and model_version;
    or {"error": ...}.
    """
    err = _validate(order_id)
    if err:
        return {"error": err, "order_id": order_id}
    from src.predict import RISK_THRESHOLD, predict_one
    row = _orders().loc[order_id].drop(labels=["refund_requested"]).to_dict()
    p = predict_one(row, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "is_high_risk": bool(p >= RISK_THRESHOLD),
            "threshold": RISK_THRESHOLD, "model_version": "v2"}


def search_policy(query: str) -> dict:
    """Retrieve the top-3 policy sections for a question (Part D retrieval).

    Returns query and results: a list of {policy_id, text, score} in descending score order.
    """
    if not isinstance(query, str) or not query.strip():
        return {"error": "empty query", "query": query}
    from src.rag import retrieve
    hits = retrieve(query, k=3)
    return {"query": query, "results": [{"policy_id": h["policy_id"], "text": h["text"], "score": round(h["score"], 4)}
                                        for h in hits]}
