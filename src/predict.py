"""Parts B and F - loading the refund-risk models and scoring orders.

predict_one(order_dict)            -> real-time: one cleaned order in, risk probability out
predict_batch(input_csv, output_csv) -> batch: a CSV of cleaned orders in, probabilities and flags written out
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd

from src.data import clean_single_order, load_cleaning_params
from src.features import build_features, model_matrix
from src.segments import FINAL_K, _segment_lookup, assign_segment

# Cheapest threshold in the Part B cost table (FP = INR 15, FN = INR 120) for the champion model_v2.
RISK_THRESHOLD = 0.2

MODEL_FILES = {"v1": os.path.join("models", "model_v1.pkl"), "v2": os.path.join("models", "model_v2.pkl")}
_MODELS: dict = {}


def load_model(version: str = "v2"):
    """Load models/model_<version>.pkl ("v1" = best untuned baseline, "v2" = champion). Cached after first load."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; expected one of {sorted(MODEL_FILES)}")
    if version not in _MODELS:
        _MODELS[version] = joblib.load(MODEL_FILES[version])
    return _MODELS[version]


def _matrix_for(feats: pd.DataFrame, model) -> pd.DataFrame:
    X = model_matrix(feats, FINAL_K)
    return X[list(model.feature_names_in_)]


def predict_one(order_dict: dict, version: str = "v2") -> float:
    """Risk probability for a single cleaned order.

    order_dict holds the columns of a cleaned order except refund_requested (including customer_id);
    order_date may be 'YYYY-MM-DD' or 'DD-MM-YYYY'. Features are built with the Part A functions and the
    segment is looked up from customer_segments.csv (unknown customers are assigned by the saved segmenter).
    """
    model = load_model(version)
    row = clean_single_order({k: v for k, v in order_dict.items() if k != "refund_requested"},
                             load_cleaning_params())
    feats = build_features(row)
    feats["segment"] = assign_segment(order_dict["customer_id"], order_dict)
    return float(model.predict_proba(_matrix_for(feats, model))[0, 1])


def predict_batch(input_csv: str, output_csv: str, version: str = "v2") -> pd.DataFrame:
    """Score every order in a CSV of cleaned orders (same columns as data/processed/orders_clean.csv).

    Writes order_id, risk_probability and is_risky (probability >= RISK_THRESHOLD) to output_csv and
    returns the same DataFrame (probabilities as float64, before any CSV rounding).
    """
    model = load_model(version)
    clean = pd.read_csv(input_csv)
    params = load_cleaning_params()
    clean["restaurant_rating"] = clean["restaurant_rating"].fillna(params["restaurant_rating_fill"])
    clean["customer_age"] = clean["customer_age"].fillna(params["customer_age_fill"])
    if "is_high_value_order" not in clean:
        v = clean["order_value_inr"]
        clean["is_high_value_order"] = (v < params["order_value_lower_fence"]) | (v > params["order_value_upper_fence"])
    feats = build_features(clean)
    lookup = _segment_lookup()
    seg = clean["customer_id"].map(lookup)
    missing = seg.isna()
    if missing.any():
        seg[missing] = [assign_segment(r["customer_id"], r) for _, r in clean[missing].iterrows()]
    feats["segment"] = seg.astype(int).to_numpy()
    proba = model.predict_proba(_matrix_for(feats, model))[:, 1].astype(np.float64)
    out = pd.DataFrame({"order_id": clean["order_id"], "risk_probability": proba,
                        "is_risky": proba >= RISK_THRESHOLD})
    out.to_csv(output_csv, index=False)
    return out
