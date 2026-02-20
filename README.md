# Fraud Detection — Feature Engineering Workflow

End-to-end feature cleaning, engineering, and selection pipeline for credit card fraud detection.git log --name-status

## Dataset

| Property | Value |
|----------|-------|
| File | `data/fraudTest.csv` |
| Rows | 555,719 transactions |
| Columns | 23 raw features |
| Target | `is_fraud` (binary, 0.39% positive rate) |
| Missing values | None |

## Scripts

### 1. `scripts/feature_tester.py` — Data Quality Diagnostic

Generic CSV profiler that checks: missing values, duplicates, dtype issues, cardinality, outliers (IQR), skewness, high correlations, target leakage, and suggests feature engineering opportunities.

```bash
python scripts/feature_tester.py data/fraudTest.csv --target is_fraud --output output/report_fraud.json
```

### 2. `scripts/feature_engineer_fraud.py` — Feature Engineering Pipeline

7-step pipeline that transforms raw transaction data into model-ready features:

1. **Drop IDs & PII** — `sn`, `trans_num`, `first`, `last`, `street`
2. **Datetime & velocity** — `hour`, `day_of_week`, `month`, `is_weekend`, `is_night`, `age`, `time_since_last_trans`
3. **Geographic** — `geo_distance_km` (haversine distance between customer and merchant)
4. **Amount transforms** — `amt_log`, `amt_zscore_category`, `amt_pct_rank`, `city_pop_log`
5. **Categorical encoding** — binary, frequency, and smoothed target encoding
6. **Drop intermediates** — remove raw columns after feature derivation
7. **Rank & select** — LightGBM importance + point-biserial correlation + mutual information → top-K

```bash
python scripts/feature_engineer_fraud.py data/fraudTest.csv \
    --target is_fraud \
    --top-k 20 \
    --output output/fraud_features.csv \
    --report output/feature_importance.json
```

## Key Results

| Rank | Feature | LightGBM | PB Corr | MI |
|:----:|---------|:--------:|:-------:|:--:|
| 1 | `age` | 875 | +0.007 | 0.015 |
| 2 | `amt_log` | 853 | +0.098 | 0.012 |
| 3 | `amt_zscore_category` | 813 | +0.170 | 0.013 |
| 4 | `time_since_last_trans` | 597 | -0.011 | 0.001 |
| 5 | `city_freq` | 580 | -0.029 | 0.005 |

- `amt_zscore_category` is the strongest linear predictor (PB corr = +0.17)
- `age` dominates tree-based models but has near-zero linear correlation — non-linear interaction
- `gender_bin` has the highest mutual information (0.038) despite near-zero linear signal

Full ranking in `output/feature_importance.json`.

## Output Files

| File | Description |
|------|-------------|
| `output/report_fraud.json` | Data quality diagnostic report |
| `output/fraud_features.csv` | Model-ready dataset (top-K features + target) |
| `output/feature_importance.json` | Feature ranking with 3 metrics per feature |

## Setup

```bash
conda install pandas numpy scikit-learn lightgbm scipy
```

Requires Python 3.10+.

## Project Structure

```
├── data/
│   ├── fraudTest.csv               # Raw transaction data
│   └── sample_test.csv             # Small test CSV (20 rows)
├── scripts/
│   ├── feature_tester.py           # Generic CSV diagnostic tool
│   └── feature_engineer_fraud.py   # Feature engineering pipeline
├── output/
│   ├── report_fraud.json           # Diagnostic report
│   ├── fraud_features.csv          # Model-ready features
│   └── feature_importance.json     # Feature ranking
└── docs/
    └── feature_engineering_plan.md  # Pipeline design document
```
