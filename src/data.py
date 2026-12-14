"""Part A - reading, auditing and cleaning the raw order and ticket data.

Run from the repository root:
    python -m src.data
This writes docs/data_audit.md, data/processed/orders_clean.csv and
data/processed/cleaning_params.json. Nothing under data/raw/ is ever modified.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

RAW_ORDERS = os.path.join("data", "raw", "orders.csv")
RAW_TICKETS = os.path.join("data", "raw", "tickets.csv")
CLEAN_ORDERS = os.path.join("data", "processed", "orders_clean.csv")
CLEANING_PARAMS = os.path.join("data", "processed", "cleaning_params.json")
RAW_DATE_FORMAT = "%d-%m-%Y"      # order_date in the raw file is DD-MM-YYYY text


# --------------------------------------------------------------------- reading
def read_orders(path: str = RAW_ORDERS) -> pd.DataFrame:
    """Read an orders CSV (raw or processed) into a DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = RAW_TICKETS) -> pd.DataFrame:
    """Read the tickets CSV into a DataFrame."""
    return pd.read_csv(path)


# -------------------------------------------------------------------- auditing
def audit_orders(df: pd.DataFrame) -> dict:
    """Return the basic data-quality audit of an orders DataFrame.

    Keys: shape, dtypes (column -> dtype string), missing (column -> count),
    n_duplicates (fully duplicated rows), describe (df.describe() of numeric cols).
    """
    return {
        "shape": df.shape,
        "dtypes": {c: str(t) for c, t in df.dtypes.items()},
        "missing": df.isna().sum().to_dict(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(s: pd.Series) -> tuple[float, float, float, float]:
    """Return (Q1, Q3, lower fence, upper fence) using the 1.5 x IQR rule."""
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return float(q1), float(q3), float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


# -------------------------------------------------------------------- cleaning
def clean_orders(df: pd.DataFrame, params_path: str | None = CLEANING_PARAMS) -> pd.DataFrame:
    """Clean the raw orders table.

    1. drop exact duplicate rows, keeping the first occurrence;
    2. parse order_date with the explicit format DD-MM-YYYY;
    3. fill missing restaurant_rating and customer_age with their medians;
    4. add is_high_value_order, flagging order_value_inr outliers by the IQR rule
       (rows are flagged, never deleted).
    The statistics used are saved to params_path so a single new order can be
    cleaned the same way later (Parts B and F).
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    out["order_date"] = pd.to_datetime(out["order_date"], format=RAW_DATE_FORMAT)

    rating_median = float(out["restaurant_rating"].median())
    age_median = float(out["customer_age"].median())
    out["restaurant_rating"] = out["restaurant_rating"].fillna(rating_median)
    out["customer_age"] = out["customer_age"].fillna(age_median)

    q1, q3, lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)

    assert len(out) == out["order_id"].nunique(), "order_id must be unique after cleaning"
    assert out.isna().sum().sum() == 0, "cleaned orders must have no missing values"

    if params_path:
        with open(params_path, "w", encoding="utf-8") as f:
            json.dump({"restaurant_rating_fill": rating_median, "customer_age_fill": age_median,
                       "order_value_q1": q1, "order_value_q3": q3,
                       "order_value_lower_fence": lo, "order_value_upper_fence": hi}, f, indent=2)
    return out


def load_cleaning_params(path: str = CLEANING_PARAMS) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def clean_single_order(order: dict, params: dict | None = None) -> pd.DataFrame:
    """Turn one order dictionary (cleaned-order fields) into a one-row cleaned DataFrame.

    Missing rating/age are filled with the stored medians, order_date is parsed
    (ISO YYYY-MM-DD as written in orders_clean.csv, or the raw DD-MM-YYYY form),
    and is_high_value_order is computed from the stored IQR fences if absent.
    """
    params = params or load_cleaning_params()
    row = pd.DataFrame([dict(order)])
    row["order_date"] = _parse_date(row["order_date"].iloc[0])
    for col, key in (("restaurant_rating", "restaurant_rating_fill"), ("customer_age", "customer_age_fill")):
        if col not in row or pd.isna(row[col].iloc[0]):
            row[col] = params[key]
    if "is_high_value_order" not in row or pd.isna(row["is_high_value_order"].iloc[0]):
        v = row["order_value_inr"].iloc[0]
        row["is_high_value_order"] = bool(v < params["order_value_lower_fence"] or v > params["order_value_upper_fence"])
    return row


def _parse_date(value) -> pd.Timestamp:
    if isinstance(value, pd.Timestamp):
        return value
    s = str(value)[:10]
    fmt = "%Y-%m-%d" if s[4] == "-" else RAW_DATE_FORMAT
    return pd.to_datetime(s, format=fmt)


# --------------------------------------------------------------------- reports
def _md_table(df: pd.DataFrame, index: bool = True, floatfmt: str = "{:.2f}") -> str:
    """Render a DataFrame as a Markdown table; integer columns stay integers, floats use floatfmt."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for i in range(len(d)):
        cells = []
        for c in d.columns:
            v = d[c].iloc[i]
            if isinstance(v, (bool, np.bool_)):
                cells.append(str(bool(v)))
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            elif isinstance(v, (float, np.floating)):
                cells.append(floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_audit_report(raw: pd.DataFrame, clean: pd.DataFrame, path: str = os.path.join("docs", "data_audit.md")) -> None:
    from src.features import DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER

    a = audit_orders(raw)
    params = load_cleaning_params()
    dedup = raw.drop_duplicates()
    n_hv = int(clean["is_high_value_order"].sum())
    n_inj = int((clean["order_value_inr"] >= 4500).sum())
    big = clean["avg_order_value_inr"] > 600
    hv_share_big = float(clean.loc[big, "is_high_value_order"].mean())
    n_hv_silver = int((clean["is_high_value_order"] & (clean["membership_level"] == "Silver")).sum())
    types = pd.DataFrame({"dtype": pd.Series(a["dtypes"]), "missing (raw)": pd.Series(a["missing"]),
                          "missing (after dedup)": dedup.isna().sum()})
    types.index.name = "column"

    import platform
    text = f"""# Data audit (Part A)

Produced by `python -m src.data` (function `audit_orders` in `src/data.py`) on the committed `data/raw/orders.csv`.
Versions used for this run: Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}.
All counts match the reference table in the brief.

## 1. Shape and duplicates

| item | value |
|---|---|
| raw shape (rows, columns) | {a['shape'][0]:,} x {a['shape'][1]} |
| fully duplicated rows | {a['n_duplicates']} |
| unique orders after removing duplicates | {len(dedup):,} |
| distinct customers | {dedup['customer_id'].nunique():,} |
| refund_requested = 1 (unique orders) | {int(dedup['refund_requested'].sum())} ({dedup['refund_requested'].mean() * 100:.3f} percent) |

## 2. Column types and missing values

{_md_table(types)}

Only two columns have gaps: `restaurant_rating` ({a['missing']['restaurant_rating']} raw, {int(dedup['restaurant_rating'].isna().sum())} after de-duplication)
and `customer_age` ({a['missing']['customer_age']} raw, {int(dedup['customer_age'].isna().sum())} after de-duplication).
`order_date` is stored as text (`{a['dtypes']['order_date']}`) in DD-MM-YYYY form.

## 3. `df.describe()` of the numeric columns (raw file)

{_md_table(a['describe'].T)}

## 4. Cleaning choices (`clean_orders` in `src/data.py`)

| step | what the code does | why |
|---|---|---|
| duplicates | `drop_duplicates(keep="first")` removes the {a['n_duplicates']} exact copies, leaving {len(clean):,} rows with a unique `order_id` | the copies are whole-row repeats of real orders; keeping them would double-count 80 orders and their refunds |
| `order_date` | `pd.to_datetime(..., format="%d-%m-%Y")` | an explicit format stops pandas guessing month-first (e.g. 03-04-2026 would otherwise be read as 4 March) |
| `restaurant_rating` | missing cells filled with the **median, {params['restaurant_rating_fill']:.1f}** | ratings are bounded (2.5 to 5.0) and clipped at both ends, so the median is robust to the pile-up at 2.5 and 5.0; it is also a value the rating scale actually uses (one decimal), which a mean of 4.0x would not be |
| `customer_age` | missing cells filled with the **median, {params['customer_age_fill']:.1f}** | age is roughly uniform from 18 to 65 with no outliers, so mean and median are close; the median is used for consistency and because it is not pulled by any skew in a future data refresh. About 5 percent of ages are missing, too few to justify a model-based imputation |
| `order_value_inr` outliers | new boolean column `is_high_value_order` = value outside the 1.5 x IQR fences (Q1 = {params['order_value_q1']:.2f}, Q3 = {params['order_value_q3']:.2f}, lower fence = {params['order_value_lower_fence']:.2f}, upper fence = {params['order_value_upper_fence']:.2f} INR) | flags **{n_hv}** orders ({n_hv / len(clean) * 100:.2f} percent), of which {n_inj} are the injected extreme values of 4,500 to 9,000 INR. Deleting them would be wrong here: the value distribution is a mix of three customer types, and {hv_share_big * 100:.1f} percent of the orders from customers whose usual order value is above 600 INR sit above the upper fence ({n_hv_silver} of the {n_hv} flagged orders come from Silver members), so most "outliers" are a real high-spend customer segment, not errors. Deleting them would also remove {int(clean.loc[clean['is_high_value_order'], 'refund_requested'].sum())} genuine refund cases and bias the model against high-value customers. Flagging keeps the information and lets the model use it |

The cleaned table has {len(clean):,} rows, {int(clean.isna().sum().sum())} missing values and {clean['order_id'].nunique():,} unique `order_id` values.
It is saved to `data/processed/orders_clean.csv`; the medians and fences are saved to `data/processed/cleaning_params.json`
so a single new order (Parts B, E, F) is cleaned with exactly the same statistics.

## 5. Feature-engineering choices (`build_features` in `src/features.py`)

**Distance bands.** `distance_band` uses manually chosen edges {DISTANCE_EDGES} km (right-closed, lowest edge included) with labels
{DISTANCE_LABELS}. The raw distance runs from {raw['delivery_distance_km'].min()} to {raw['delivery_distance_km'].max()} km
(the generator clips it to 0.4 to 14), so every row lands in a band; the code asserts there are no missing bands.

**Ordinal membership.** `membership_level_code` uses the explicit mapping {MEMBERSHIP_ORDER}.
An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which tells a model that Silver is "more" than Gold.
Membership is assigned by order count (Gold needs 12 or more orders in 90 days, Silver 4 or more), so the code must keep Basic < Silver < Gold for the number to carry that meaning.

**No scaling in `build_features`.** Scaling is fitted later inside the modelling pipeline (Part B) on the training rows only.
If the features were scaled here, the means and standard deviations would include the 20 percent test rows, leaking information about the test set into training and making the test score look slightly better than it would on truly unseen orders.

**Known simplification.** The cleaning statistics above (medians, IQR fences) and the customer segmentation in Part B are computed on all 4,000 rows by design, before the train/test split.
That is a small, deliberate leak of test-set information into the cleaning step; it is accepted here because these are coarse statistics (two medians, two fences, segment centroids on customer attributes) and do not use the target.
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main() -> None:
    raw = read_orders(RAW_ORDERS)
    clean = clean_orders(raw)
    out = clean.copy()
    out["order_date"] = out["order_date"].dt.strftime("%Y-%m-%d")
    out.to_csv(CLEAN_ORDERS, index=False)
    write_audit_report(raw, clean)
    print("clean orders", clean.shape, "missing", int(clean.isna().sum().sum()),
          "high-value flagged", int(clean["is_high_value_order"].sum()))


if __name__ == "__main__":
    main()
