"""Part A - feature engineering on the cleaned orders table.

Run from the repository root:
    python -m src.features
Reads data/processed/orders_clean.csv and writes data/processed/orders_features.csv.
"""
from __future__ import annotations

import os

import pandas as pd

CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
FEATURES_PATH = os.path.join("data", "processed", "orders_features.csv")

# Manually chosen distance bins (km). Right-closed, lowest edge included: (0,2], (2,4], (4,6], (6,9], (9,14]
DISTANCE_EDGES = [0, 2, 4, 6, 9, 14]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-9km", "9-14km"]

# Explicit ordinal mapping: Basic < Silver < Gold
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so that one-hot columns are identical for the full table and for a single order
NOMINAL_CATEGORIES = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}

NUMERIC_BASE = ["order_hour", "items_count", "order_value_inr", "delivery_distance_km", "promised_eta_min",
                "actual_delivery_min", "restaurant_rating", "customer_age", "customer_tenure_days",
                "orders_last_90d", "avg_order_value_inr"]


def read_clean_orders(path: str = CLEAN_ORDERS) -> pd.DataFrame:
    """Read orders_clean.csv with order_date parsed back to datetime."""
    df = pd.read_csv(path)
    df["order_date"] = pd.to_datetime(df["order_date"], format="%Y-%m-%d")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build the model feature table from cleaned orders (no scaling here; that happens in Part B).

    Returns a new DataFrame with: order_id, customer_id, the numeric base columns,
    is_high_value_order, order_month, order_dayofweek, is_weekend, delay_min,
    delay_ratio, value_per_item, distance_band, membership_level_code, one-hot
    columns for city_tier, cuisine_category, payment_mode and weather, and
    refund_requested when it is present in the input.
    """
    d = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(d["order_date"]):
        d["order_date"] = pd.to_datetime(d["order_date"], format="%Y-%m-%d")

    out = pd.DataFrame(index=d.index)
    out["order_id"] = d["order_id"]
    out["customer_id"] = d["customer_id"]
    for c in NUMERIC_BASE:
        out[c] = d[c]
    out["is_high_value_order"] = d["is_high_value_order"].astype(bool).astype(int)

    # date-time features
    out["order_month"] = d["order_date"].dt.month
    out["order_dayofweek"] = d["order_date"].dt.dayofweek          # Monday = 0
    out["is_weekend"] = (out["order_dayofweek"] >= 5).astype(int)

    # derived features
    out["delay_min"] = d["actual_delivery_min"] - d["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / d["promised_eta_min"]
    out["value_per_item"] = d["order_value_inr"] / d["items_count"]

    # binned feature
    out["distance_band"] = pd.cut(d["delivery_distance_km"], bins=DISTANCE_EDGES, labels=DISTANCE_LABELS,
                                  right=True, include_lowest=True).astype(str)
    assert out["distance_band"].isin(DISTANCE_LABELS).all(), "every row must land in a distance band"

    # ordinal encoding
    out["membership_level_code"] = d["membership_level"].map(MEMBERSHIP_ORDER)
    assert out["membership_level_code"].notna().all(), "unknown membership level"

    # one-hot encoding of the nominal columns (fixed categories)
    for col, cats in NOMINAL_CATEGORIES.items():
        cat = pd.Categorical(d[col], categories=cats)
        dummies = pd.get_dummies(cat, prefix=col, dtype=int)
        dummies.index = d.index
        out = pd.concat([out, dummies], axis=1)

    if "refund_requested" in d:
        out["refund_requested"] = d["refund_requested"].astype(int)
    return out


ID_TARGET_COLS = ["order_id", "customer_id", "refund_requested"]


def model_matrix(df: pd.DataFrame, n_segments: int) -> pd.DataFrame:
    """Numeric model matrix (Part B): features from build_features plus a `segment` column,
    with distance_band and segment one-hot encoded on fixed categories. IDs and target removed."""
    X = df.drop(columns=[c for c in ID_TARGET_COLS if c in df.columns]).copy()
    band = pd.get_dummies(pd.Categorical(X.pop("distance_band"), categories=DISTANCE_LABELS),
                          prefix="distance_band", dtype=int)
    seg = pd.get_dummies(pd.Categorical(X.pop("segment").astype(int), categories=list(range(n_segments))),
                         prefix="segment", dtype=int)
    band.index = seg.index = X.index
    return pd.concat([X, band, seg], axis=1).astype(float)


def main() -> None:
    clean = read_clean_orders()
    feats = build_features(clean)
    feats.to_csv(FEATURES_PATH, index=False)
    print("features", feats.shape)
    print(feats["distance_band"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
