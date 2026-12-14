# Data audit (Part A)

Produced by `python -m src.data` (function `audit_orders` in `src/data.py`) on the committed `data/raw/orders.csv`.
Versions used for this run: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5.
All counts match the reference table in the brief.

## 1. Shape and duplicates

| item | value |
|---|---|
| raw shape (rows, columns) | 4,080 x 21 |
| fully duplicated rows | 80 |
| unique orders after removing duplicates | 4,000 |
| distinct customers | 1,048 |
| refund_requested = 1 (unique orders) | 427 (10.675 percent) |

## 2. Column types and missing values

| column | dtype | missing (raw) | missing (after dedup) |
|---|---|---|---|
| order_id | str | 0 | 0 |
| customer_id | str | 0 | 0 |
| order_date | str | 0 | 0 |
| order_hour | int64 | 0 | 0 |
| city | str | 0 | 0 |
| city_tier | str | 0 | 0 |
| cuisine_category | str | 0 | 0 |
| membership_level | str | 0 | 0 |
| payment_mode | str | 0 | 0 |
| weather | str | 0 | 0 |
| items_count | int64 | 0 | 0 |
| order_value_inr | int64 | 0 | 0 |
| delivery_distance_km | float64 | 0 | 0 |
| promised_eta_min | int64 | 0 | 0 |
| actual_delivery_min | int64 | 0 | 0 |
| restaurant_rating | float64 | 169 | 165 |
| customer_age | float64 | 195 | 189 |
| customer_tenure_days | int64 | 0 | 0 |
| orders_last_90d | int64 | 0 | 0 |
| avg_order_value_inr | int64 | 0 | 0 |
| refund_requested | int64 | 0 | 0 |

Only two columns have gaps: `restaurant_rating` (169 raw, 165 after de-duplication)
and `customer_age` (195 raw, 189 after de-duplication).
`order_date` is stored as text (`str`) in DD-MM-YYYY form.

## 3. `df.describe()` of the numeric columns (raw file)

| index | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080.00 | 17.28 | 3.78 | 10.00 | 14.00 | 18.00 | 20.00 | 23.00 |
| items_count | 4080.00 | 3.59 | 1.58 | 1.00 | 2.00 | 3.00 | 5.00 | 9.00 |
| order_value_inr | 4080.00 | 397.34 | 370.40 | 95.00 | 244.75 | 312.00 | 430.00 | 8874.00 |
| delivery_distance_km | 4080.00 | 4.13 | 2.37 | 0.40 | 2.40 | 3.70 | 5.40 | 14.00 |
| promised_eta_min | 4080.00 | 36.51 | 9.92 | 15.00 | 29.00 | 35.00 | 42.00 | 80.00 |
| actual_delivery_min | 4080.00 | 50.96 | 18.84 | 13.00 | 39.00 | 49.00 | 59.00 | 290.00 |
| restaurant_rating | 3911.00 | 4.08 | 0.49 | 2.50 | 3.70 | 4.10 | 4.40 | 5.00 |
| customer_age | 3885.00 | 40.80 | 13.89 | 18.00 | 28.00 | 41.00 | 53.00 | 65.00 |
| customer_tenure_days | 4080.00 | 557.57 | 293.42 | 3.00 | 417.75 | 588.00 | 755.00 | 1309.00 |
| orders_last_90d | 4080.00 | 10.91 | 5.78 | 1.00 | 5.00 | 13.00 | 15.00 | 22.00 |
| avg_order_value_inr | 4080.00 | 370.72 | 184.17 | 156.00 | 262.00 | 298.50 | 355.00 | 963.00 |
| refund_requested | 4080.00 | 0.11 | 0.31 | 0.00 | 0.00 | 0.00 | 0.00 | 1.00 |

## 4. Cleaning choices (`clean_orders` in `src/data.py`)

| step | what the code does | why |
|---|---|---|
| duplicates | `drop_duplicates(keep="first")` removes the 80 exact copies, leaving 4,000 rows with a unique `order_id` | the copies are whole-row repeats of real orders; keeping them would double-count 80 orders and their refunds |
| `order_date` | `pd.to_datetime(..., format="%d-%m-%Y")` | an explicit format stops pandas guessing month-first (e.g. 03-04-2026 would otherwise be read as 4 March) |
| `restaurant_rating` | missing cells filled with the **median, 4.1** | ratings are bounded (2.5 to 5.0) and clipped at both ends, so the median is robust to the pile-up at 2.5 and 5.0; it is also a value the rating scale actually uses (one decimal), which a mean of 4.0x would not be |
| `customer_age` | missing cells filled with the **median, 41.0** | age is roughly uniform from 18 to 65 with no outliers, so mean and median are close; the median is used for consistency and because it is not pulled by any skew in a future data refresh. About 5 percent of ages are missing, too few to justify a model-based imputation |
| `order_value_inr` outliers | new boolean column `is_high_value_order` = value outside the 1.5 x IQR fences (Q1 = 245.00, Q3 = 429.00, lower fence = -31.00, upper fence = 705.00 INR) | flags **410** orders (10.25 percent), of which 8 are the injected extreme values of 4,500 to 9,000 INR. Deleting them would be wrong here: the value distribution is a mix of three customer types, and 56.9 percent of the orders from customers whose usual order value is above 600 INR sit above the upper fence (355 of the 410 flagged orders come from Silver members), so most "outliers" are a real high-spend customer segment, not errors. Deleting them would also remove 52 genuine refund cases and bias the model against high-value customers. Flagging keeps the information and lets the model use it |

The cleaned table has 4,000 rows, 0 missing values and 4,000 unique `order_id` values.
It is saved to `data/processed/orders_clean.csv`; the medians and fences are saved to `data/processed/cleaning_params.json`
so a single new order (Parts B, E, F) is cleaned with exactly the same statistics.

## 5. Feature-engineering choices (`build_features` in `src/features.py`)

**Distance bands.** `distance_band` uses manually chosen edges [0, 2, 4, 6, 9, 14] km (right-closed, lowest edge included) with labels
['0-2km', '2-4km', '4-6km', '6-9km', '9-14km']. The raw distance runs from 0.4 to 14.0 km
(the generator clips it to 0.4 to 14), so every row lands in a band; the code asserts there are no missing bands.

**Ordinal membership.** `membership_level_code` uses the explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}.
An alphabetical integer encoding would give Basic = 0, Gold = 1, Silver = 2, which tells a model that Silver is "more" than Gold.
Membership is assigned by order count (Gold needs 12 or more orders in 90 days, Silver 4 or more), so the code must keep Basic < Silver < Gold for the number to carry that meaning.

**No scaling in `build_features`.** Scaling is fitted later inside the modelling pipeline (Part B) on the training rows only.
If the features were scaled here, the means and standard deviations would include the 20 percent test rows, leaking information about the test set into training and making the test score look slightly better than it would on truly unseen orders.

**Known simplification.** The cleaning statistics above (medians, IQR fences) and the customer segmentation in Part B are computed on all 4,000 rows by design, before the train/test split.
That is a small, deliberate leak of test-set information into the cleaning step; it is accepted here because these are coarse statistics (two medians, two fences, segment centroids on customer attributes) and do not use the target.
