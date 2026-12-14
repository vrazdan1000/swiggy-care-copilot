# EDA findings (Part A)

Produced by `python -m src.eda` on the 4,000 unique orders (raw file with the 80 exact duplicates removed, before imputation;
missing ratings are skipped, not filled). Overall refund rate: **10.675 percent**.

## (a) Five-number summary

| column | min | Q1 | median | Q3 | max | skewness |
|---|---|---|---|---|---|---|
| order_value_inr | 95.00 | 245.00 | 311.00 | 429.00 | 8874.00 | 12.59 |
| delivery_distance_km | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 | 1.06 |
| actual_delivery_min | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 | 2.60 |
| restaurant_rating | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 | -0.14 |

**Most skewed: `order_value_inr`** (skewness 12.59). Its median (311 INR) sits close to Q1 while the maximum
(8874 INR) is about 21 times Q3: a long right tail created by the high-spend customer type and the eight injected 4,500 to 9,000 INR orders.
For comparison, `actual_delivery_min` is also right-skewed (2.60, from the occasional very long delay) and `restaurant_rating` is nearly symmetric (-0.14).

## (b) Outliers by the 1.5 x IQR rule

Lower fence = Q1 - 1.5 x IQR, upper fence = Q3 + 1.5 x IQR.

| column | Q1 | Q3 | IQR | lower fence | upper fence | below lower | above upper | total outliers |
|---|---|---|---|---|---|---|---|---|
| order_value_inr | 245.00 | 429.00 | 184.00 | -31.00 | 705.00 | 0 | 410 | 410 |
| delivery_distance_km | 2.40 | 5.40 | 3.00 | -2.10 | 9.90 | 0 | 105 | 105 |
| actual_delivery_min | 39.00 | 59.00 | 20.00 | 9.00 | 89.00 | 0 | 105 | 105 |
| restaurant_rating | 3.70 | 4.40 | 0.70 | 2.65 | 5.45 | 12 | 0 | 12 |

`order_value_inr` has the most outliers (410), all above the upper fence; most of them are ordinary orders from high-spend customers
rather than errors, which is why Part A flags them (`is_high_value_order`) instead of deleting them.
`restaurant_rating` outliers are all on the low side (12 ratings below 2.65).

## (c) Correlation of each numeric column with `refund_requested` (sorted by absolute value)

| column | correlation | abs |
|---|---|---|
| actual_delivery_min | 0.3323 | 0.3323 |
| restaurant_rating | -0.1226 | 0.1226 |
| order_hour | 0.0784 | 0.0784 |
| items_count | 0.0503 | 0.0503 |
| avg_order_value_inr | 0.0366 | 0.0366 |
| orders_last_90d | -0.0364 | 0.0364 |
| customer_tenure_days | -0.0175 | 0.0175 |
| delivery_distance_km | 0.0161 | 0.0161 |
| promised_eta_min | 0.0143 | 0.0143 |
| customer_age | -0.0074 | 0.0074 |
| order_value_inr | 0.0032 | 0.0032 |

The two strongest signals are `actual_delivery_min` and `restaurant_rating`. Delivery lateness matters most: the derived delay
(`actual_delivery_min - promised_eta_min`, built in `src/features.py`) correlates **0.3859** with refunds, stronger than any raw column,
and lower restaurant ratings go with more refunds. Columns such as `customer_age` and `order_value_inr` have almost no linear relation with the target (absolute correlation below 0.01).

## (d) Refund rate by group (group-by aggregation)

### by `city_tier`

| city_tier | orders | refunds | refund rate % |
|---|---|---|---|
| Tier-2 | 817 | 107 | 13.10 |
| Metro | 3183 | 320 | 10.05 |

### by `payment_mode`

| payment_mode | orders | refunds | refund rate % |
|---|---|---|---|
| Cash on Delivery | 694 | 84 | 12.10 |
| Wallet | 406 | 46 | 11.33 |
| Card | 743 | 80 | 10.77 |
| UPI | 2157 | 217 | 10.06 |

### by `weather`

| weather | orders | refunds | refund rate % |
|---|---|---|---|
| Rain | 770 | 113 | 14.68 |
| Clear | 3230 | 314 | 9.72 |

Tier-2 cities (13.10 percent) refund more often than Metro (10.05 percent), and rainy orders
(14.68 percent) more than clear ones (9.72 percent). Both are consistent with delay driving refunds,
since the generator adds delay for Tier-2 cities and for rain. Among payment modes, `Cash on Delivery` has the highest rate (12.10 percent)
and `UPI` the lowest (10.06 percent).
