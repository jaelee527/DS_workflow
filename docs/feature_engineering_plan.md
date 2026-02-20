# Feature Engineering Plan: Fraud Detection

## Context

The `feature_tester.py` diagnostic report (`output/report_fraud.json`) identified key data quality issues and opportunities in `data/fraudTest.csv` (555K rows, 23 cols, target `is_fraud` at ~0.39% fraud rate). This plan implements a feature engineering pipeline that cleans, transforms, and selects the most important features for fraud modeling.

**Output:** `scripts/feature_engineer_fraud.py` — a standalone CLI script.

---

## Step 1: Drop Useless Columns

Remove identifiers and PII that have no predictive value:

| Drop | Reason |
|------|--------|
| `sn` | Row index, r=0.997 with `unix_time` |
| `trans_num` | 100% unique transaction UUID |
| `first`, `last`, `street` | PII, not predictive |

`cc_num`, `unix_time`, `merch_lat`, `merch_long`, `zip` are kept temporarily for feature derivation, then dropped in Step 6.

## Step 2: Datetime & Velocity Features

**From `trans_date_trans_time`** (format `%d-%m-%Y %H:%M`):
- `hour` (0–23) — fraud peaks at unusual hours
- `day_of_week` (0–6)
- `month` (1–12)
- `is_weekend` — binary flag
- `is_night` — binary flag (hour 22–5)

**From `dob`** (format `%d-%m-%Y`):
- `age` — years between dob and transaction date

**Velocity** (grouped by `cc_num`, sorted by `unix_time`):
- `time_since_last_trans` — seconds since previous transaction on same card (-1 for first)

## Step 3: Geographic Features

- `geo_distance_km` — Haversine distance between (`lat`,`long`) and (`merch_lat`,`merch_long`). Large distance = anomalous.

Implemented with vectorized numpy (no extra dependencies).

## Step 4: Amount & Population Features

- `amt_log` — `log1p(amt)` to fix extreme skewness (37.1)
- `amt_zscore_category` — z-score of `amt` within each `category` group (a $500 grocery purchase is very different from $500 travel)
- `amt_pct_rank` — percentile rank, outlier-resistant
- `city_pop_log` — `log1p(city_pop)` to fix skewness (5.6)

## Step 5: Categorical Encoding

| Column | Unique | Encoding |
|--------|--------|----------|
| `gender` | 2 | Binary map (M=1, F=0) |
| `category` | 14 | Frequency encode + smoothed target encode |
| `state` | 50 | Frequency encode |
| `merchant` | 693 | Frequency encode |
| `job` | 478 | Frequency encode |
| `city` | 849 | Frequency encode |

Note: Target encoding on full dataset is acceptable here for feature ranking. Script will print a warning that production use requires train-only fitting.

## Step 6: Drop Intermediate Columns

After all features are derived, drop: `cc_num`, `unix_time`, `merch_lat`, `merch_long`, `zip`, `trans_date_trans_time`, `dob`, `amt`, `city_pop`, `gender`, `category`, `state`, `merchant`, `job`, `city`.

## Step 7: Feature Importance Ranking & Selection

Fit a quick LightGBM classifier (`class_weight="balanced"` for the 0.39% fraud rate) to rank all ~22 engineered features by gain importance. Select top-K (default 20).

Fallback to `sklearn.ensemble.RandomForestClassifier` if LightGBM is not installed.

---

## Expected Engineered Features (22 total)

| # | Feature | Source |
|---|---------|--------|
| 1 | `hour` | datetime extraction |
| 2 | `day_of_week` | datetime extraction |
| 3 | `month` | datetime extraction |
| 4 | `is_weekend` | derived from day_of_week |
| 5 | `is_night` | derived from hour |
| 6 | `age` | dob vs transaction date |
| 7 | `time_since_last_trans` | velocity (cc_num + unix_time) |
| 8 | `geo_distance_km` | haversine distance |
| 9 | `amt_log` | log1p(amt) |
| 10 | `amt_zscore_category` | z-score within category |
| 11 | `amt_pct_rank` | percentile rank |
| 12 | `city_pop_log` | log1p(city_pop) |
| 13 | `lat` | kept as-is |
| 14 | `long` | kept as-is |
| 15 | `gender_bin` | binary map |
| 16 | `category_freq` | frequency encoding |
| 17 | `category_target_enc` | smoothed target encoding |
| 18 | `state_freq` | frequency encoding |
| 19 | `merchant_freq` | frequency encoding |
| 20 | `job_freq` | frequency encoding |
| 21 | `city_freq` | frequency encoding |
| 22 | `city_pop` | kept (after log version created) |

## Pipeline Execution Order

```
load_data → drop_immediate(sn, trans_num, first, last, street)
  → engineer_datetime (hour, dow, month, is_weekend, is_night, age)
  → engineer_velocity (time_since_last_trans via cc_num + unix_time)
  → engineer_geo (geo_distance_km via haversine)
  → engineer_amount (amt_log, amt_zscore_category, amt_pct_rank, city_pop_log)
  → encode_categoricals (gender_bin, *_freq, category_target_enc)
  → drop_intermediate (raw columns no longer needed)
  → rank_features (LightGBM importance → top-K selection)
  → save_outputs (CSV + JSON report)
```

## Files to Create/Modify

- **Create:** `scripts/feature_engineer_fraud.py`
- **Input:** `data/fraudTest.csv`
- **Output:** `output/fraud_features.csv` + `output/feature_importance.json`

## Dependencies to Install

```bash
conda install -y scikit-learn lightgbm
```

## Verification

```bash
python scripts/feature_engineer_fraud.py data/fraudTest.csv \
    --target is_fraud --top-k 20 \
    --output output/fraud_features.csv \
    --report output/feature_importance.json

head output/fraud_features.csv
cat output/feature_importance.json
```

Expected: model-ready CSV with top-K numeric features + `is_fraud`, and a JSON report with ranked feature importances.
