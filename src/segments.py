"""Part B - customer segments with K-Means.

Run from the repository root:  python -m src.segments
Writes data/processed/customer_segments.csv, data/processed/orders_model.csv,
data/processed/segment_summary.json and models/segmenter.pkl.
"""
from __future__ import annotations

import json
import os

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.features import FEATURES_PATH, read_clean_orders

SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
FINAL_K = 3
SEGMENTER_PATH = os.path.join("models", "segmenter.pkl")
CUSTOMER_SEGMENTS = os.path.join("data", "processed", "customer_segments.csv")
ORDERS_MODEL = os.path.join("data", "processed", "orders_model.csv")
SEGMENT_SUMMARY = os.path.join("data", "processed", "segment_summary.json")


def customer_table(clean: pd.DataFrame) -> pd.DataFrame:
    """One row per customer_id with the three segmentation columns (constant per customer)."""
    cust = clean.groupby("customer_id")[SEG_COLS].first().reset_index()
    assert (clean.groupby("customer_id")[SEG_COLS].nunique() == 1).all().all()
    return cust


def k_search(X, ks=range(2, 7)) -> pd.DataFrame:
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows)


def name_segments(profile: pd.DataFrame) -> dict:
    """Give each segment a business name from its profile (rule-based, so it survives label permutation)."""
    names = {}
    for seg, r in profile.iterrows():
        if r["avg_order_value_inr"] >= 600:
            names[seg] = "Premium occasional diners"
        elif r["orders_last_90d"] >= 9:
            names[seg] = "Loyal frequent regulars"
        else:
            names[seg] = "New low-frequency customers"
    return names


def assign_segment(customer_id: str, order: dict | None = None) -> int:
    """Segment of one customer: looked up in customer_segments.csv; a customer not seen before
    is assigned by the saved scaler + K-Means using the three columns in `order`."""
    seg = _segment_lookup().get(customer_id)
    if seg is not None:
        return int(seg)
    if order is None:
        raise KeyError(f"unknown customer_id {customer_id} and no order attributes to assign a segment")
    bundle = _segmenter()
    x = pd.DataFrame([[order[c] for c in SEG_COLS]], columns=SEG_COLS)
    return int(bundle["kmeans"].predict(bundle["scaler"].transform(x))[0])


_CACHE: dict = {}


def _segment_lookup() -> dict:
    if "lookup" not in _CACHE:
        m = pd.read_csv(CUSTOMER_SEGMENTS)
        _CACHE["lookup"] = dict(zip(m["customer_id"], m["segment"]))
    return _CACHE["lookup"]


def _segmenter() -> dict:
    if "seg" not in _CACHE:
        _CACHE["seg"] = joblib.load(SEGMENTER_PATH)
    return _CACHE["seg"]


def main() -> None:
    clean = read_clean_orders()
    cust = customer_table(clean)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    search = k_search(X)
    print(search.to_string(index=False))

    km = KMeans(n_clusters=FINAL_K, random_state=42, n_init=10).fit(X)
    cust["segment"] = km.labels_
    cust[["customer_id", "segment"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "k": FINAL_K}, SEGMENTER_PATH)

    feats = pd.read_csv(FEATURES_PATH)
    model_df = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left", validate="many_to_one")
    assert model_df["segment"].notna().all() and len(model_df) == len(feats)
    model_df.to_csv(ORDERS_MODEL, index=False)

    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                       mean_orders_last_90d=("orders_last_90d", "mean"),
                                       mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
                                       mean_customer_tenure_days=("customer_tenure_days", "mean"))
    rate = model_df.groupby("segment")["refund_requested"].agg(orders="count", refund_rate="mean")
    prof = prof.join(rate)
    prof["refund_rate_pct"] = prof.pop("refund_rate") * 100
    names = name_segments(prof.rename(columns={"mean_orders_last_90d": "orders_last_90d",
                                               "mean_avg_order_value_inr": "avg_order_value_inr"}))
    prof.insert(0, "name", [names[s] for s in prof.index])
    print(prof.to_string())

    with open(SEGMENT_SUMMARY, "w", encoding="utf-8") as f:
        json.dump({"k_search": search.to_dict(orient="records"), "final_k": FINAL_K,
                   "profile": prof.reset_index().to_dict(orient="records"),
                   "names": {int(k): v for k, v in names.items()}}, f, indent=2)


if __name__ == "__main__":
    main()
