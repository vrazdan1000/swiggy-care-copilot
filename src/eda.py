"""Part A - exploratory findings written to docs/eda_findings.md.

Run from the repository root:  python -m src.eda
Uses the 4,000 unique orders (raw file with the 80 exact duplicates dropped, before
any imputation, so missing ratings/ages are skipped rather than filled).
"""
from __future__ import annotations

import os

import pandas as pd

from src.data import RAW_ORDERS, _md_table, iqr_fences, read_orders

SUMMARY_COLS = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def five_number_summary(df: pd.DataFrame, cols=SUMMARY_COLS) -> pd.DataFrame:
    rows = {}
    for c in cols:
        s = df[c].dropna()
        rows[c] = {"min": s.min(), "Q1": s.quantile(0.25), "median": s.median(), "Q3": s.quantile(0.75),
                   "max": s.max(), "skewness": s.skew()}
    return pd.DataFrame(rows).T


def iqr_outlier_counts(df: pd.DataFrame, cols=SUMMARY_COLS) -> pd.DataFrame:
    rows = {}
    for c in cols:
        s = df[c].dropna()
        q1, q3, lo, hi = iqr_fences(s)
        rows[c] = {"Q1": q1, "Q3": q3, "IQR": q3 - q1, "lower fence": lo, "upper fence": hi,
                   "below lower": int((s < lo).sum()), "above upper": int((s > hi).sum()),
                   "total outliers": int(((s < lo) | (s > hi)).sum())}
    return pd.DataFrame(rows).T


def target_correlations(df: pd.DataFrame, target: str = "refund_requested") -> pd.DataFrame:
    num = df.select_dtypes("number")
    corr = num.corr()[target].drop(target)
    out = pd.DataFrame({"correlation": corr, "abs": corr.abs()}).sort_values("abs", ascending=False)
    return out


def refund_rate_by(df: pd.DataFrame, col: str) -> pd.DataFrame:
    g = df.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", rate="mean")
    g["refund rate %"] = g["rate"] * 100
    return g.drop(columns="rate").sort_values("refund rate %", ascending=False)


def main(path: str = os.path.join("docs", "eda_findings.md")) -> None:
    df = read_orders(RAW_ORDERS).drop_duplicates().reset_index(drop=True)
    fns = five_number_summary(df)
    most = fns["skewness"].abs().idxmax()
    out = iqr_outlier_counts(df)
    corr = target_correlations(df)
    tier, pay, wx = (refund_rate_by(df, c) for c in ("city_tier", "payment_mode", "weather"))
    delay = (df["actual_delivery_min"] - df["promised_eta_min"])
    delay_corr = delay.corr(df["refund_requested"])
    overall = df["refund_requested"].mean() * 100

    for t in (out,):
        for c in ["below lower", "above upper", "total outliers"]:
            t[c] = t[c].astype(int)

    text = f"""# EDA findings (Part A)

Produced by `python -m src.eda` on the {len(df):,} unique orders (raw file with the 80 exact duplicates removed, before imputation;
missing ratings are skipped, not filled). Overall refund rate: **{overall:.3f} percent**.

## (a) Five-number summary

{_md_table(fns.rename_axis('column'))}

**Most skewed: `{most}`** (skewness {fns.loc[most, 'skewness']:.2f}). Its median ({fns.loc[most, 'median']:.0f} INR) sits close to Q1 while the maximum
({fns.loc[most, 'max']:.0f} INR) is about {fns.loc[most, 'max'] / fns.loc[most, 'Q3']:.0f} times Q3: a long right tail created by the high-spend customer type and the eight injected 4,500 to 9,000 INR orders.
For comparison, `actual_delivery_min` is also right-skewed ({fns.loc['actual_delivery_min', 'skewness']:.2f}, from the occasional very long delay) and `restaurant_rating` is nearly symmetric ({fns.loc['restaurant_rating', 'skewness']:.2f}).

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

{_md_table(out.rename_axis('column'))}

`order_value_inr` has the most outliers ({out.loc['order_value_inr', 'total outliers']}), all above the upper fence; most of them are ordinary orders from high-spend customers
rather than errors, which is why Part A flags them (`is_high_value_order`) instead of deleting them.
`restaurant_rating` outliers are all on the low side ({out.loc['restaurant_rating', 'below lower']} ratings below {out.loc['restaurant_rating', 'lower fence']:.2f}).

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

{_md_table(corr.rename_axis('column'), floatfmt='{:.4f}')}

The two strongest signals are `{corr.index[0]}` and `{corr.index[1]}`. Delivery lateness matters most: the derived delay
(`actual_delivery_min - promised_eta_min`, built in `src/features.py`) correlates **{delay_corr:.4f}** with refunds, stronger than any raw column,
and lower restaurant ratings go with more refunds. Columns such as `customer_age` and `order_value_inr` have almost no linear relation with the target (absolute correlation below 0.01).

## (d) Refund rate by group (group-by aggregation)

### by `city_tier`

{_md_table(tier)}

### by `payment_mode`

{_md_table(pay)}

### by `weather`

{_md_table(wx)}

Tier-2 cities ({tier.loc['Tier-2', 'refund rate %']:.2f} percent) refund more often than Metro ({tier.loc['Metro', 'refund rate %']:.2f} percent), and rainy orders
({wx.loc['Rain', 'refund rate %']:.2f} percent) more than clear ones ({wx.loc['Clear', 'refund rate %']:.2f} percent). Both are consistent with delay driving refunds,
since the generator adds delay for Tier-2 cities and for rain. Among payment modes, `{pay.index[0]}` has the highest rate ({pay['refund rate %'].iloc[0]:.2f} percent)
and `{pay.index[-1]}` the lowest ({pay['refund rate %'].iloc[-1]:.2f} percent).
"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    print(fns.round(3).to_string())
    print(out.to_string())
    print(corr.round(4).to_string())
    print(tier.to_string(), pay.to_string(), wx.to_string(), sep="\n")


if __name__ == "__main__":
    main()
