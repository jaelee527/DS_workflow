#!/usr/bin/env python3
"""
Feature Engineering Pipeline for Fraud Detection
=================================================
Reads a fraud transaction CSV, engineers features, ranks them by
importance, and outputs a model-ready dataset with the top-K features.

Usage:
    python scripts/feature_engineer_fraud.py data/fraudTest.csv
    python scripts/feature_engineer_fraud.py data/fraudTest.csv --top-k 15
    python scripts/feature_engineer_fraud.py data/fraudTest.csv \\
        --target is_fraud --top-k 20 \\
        --output output/fraud_features.csv \\
        --report output/feature_importance.json
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# Try LightGBM first, fall back to sklearn RandomForest
try:
    import lightgbm as lgb
    _USE_LGBM = True
except ImportError:
    _USE_LGBM = False

from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from scipy.stats import pointbiserialr

# ── ANSI colours ─────────────────────────────────────────────────────────────

BOLD = "\033[1m"
CYAN = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
RED = "\033[91m"
RESET = "\033[0m"


def _header(title: str) -> None:
    print(f"\n{BOLD}{CYAN}{'=' * 60}\n  {title}\n{'=' * 60}{RESET}")


def _info(msg: str) -> None:
    print(f"  {GREEN}>{RESET} {msg}")


def _warn(msg: str) -> None:
    print(f"  {YELLOW}[!]{RESET} {msg}")


# ── Constants ────────────────────────────────────────────────────────────────

IMMEDIATE_DROP = ["sn", "trans_num", "first", "last", "street"]

INTERMEDIATE_DROP = [
    "cc_num", "unix_time",
    "merch_lat", "merch_long", "zip",
    "trans_date_trans_time", "dob",
    "amt", "city_pop",
    "gender", "category", "state", "merchant", "job", "city",
]


# ── Step 1: Load ─────────────────────────────────────────────────────────────

def load_data(csv_path: str, target: str) -> pd.DataFrame:
    _header("LOADING DATA")
    df = pd.read_csv(csv_path, low_memory=False)
    if target not in df.columns:
        print(f"{RED}Error: target column '{target}' not found{RESET}", file=sys.stderr)
        sys.exit(1)
    fraud_rate = df[target].mean() * 100
    _info(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    _info(f"Fraud rate: {fraud_rate:.2f}%")
    return df


# ── Step 2: Drop useless columns ─────────────────────────────────────────────

def drop_immediate_columns(df: pd.DataFrame) -> pd.DataFrame:
    _header("DROPPING IDs & PII")
    to_drop = [c for c in IMMEDIATE_DROP if c in df.columns]
    df = df.drop(columns=to_drop)
    _info(f"Dropped {len(to_drop)} columns: {to_drop}")
    return df


# ── Step 3: Datetime & velocity features ─────────────────────────────────────

def engineer_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    _header("DATETIME FEATURES")

    dt = pd.to_datetime(df["trans_date_trans_time"], format="%d-%m-%Y %H:%M")
    df["hour"] = dt.dt.hour
    df["day_of_week"] = dt.dt.dayofweek
    df["month"] = dt.dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(np.int8)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 5)).astype(np.int8)

    dob = pd.to_datetime(df["dob"], format="%d-%m-%Y")
    df["age"] = (dt - dob).dt.days / 365.25

    _info("Created: hour, day_of_week, month, is_weekend, is_night, age")
    return df


def engineer_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    _header("VELOCITY FEATURES")

    df = df.sort_values(["cc_num", "unix_time"]).reset_index(drop=True)
    df["time_since_last_trans"] = df.groupby("cc_num")["unix_time"].diff().fillna(-1)

    _info("Created: time_since_last_trans (seconds, -1 for first txn per card)")
    return df


# ── Step 4: Geographic features ──────────────────────────────────────────────

def _haversine_np(
    lat1: np.ndarray, lon1: np.ndarray,
    lat2: np.ndarray, lon2: np.ndarray,
) -> np.ndarray:
    R = 6371.0  # Earth radius km
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = (np.sin(dlat / 2) ** 2
         + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2))
         * np.sin(dlon / 2) ** 2)
    return R * 2 * np.arcsin(np.sqrt(a))


def engineer_geo_features(df: pd.DataFrame) -> pd.DataFrame:
    _header("GEOGRAPHIC FEATURES")

    df["geo_distance_km"] = _haversine_np(
        df["lat"].values, df["long"].values,
        df["merch_lat"].values, df["merch_long"].values,
    )
    _info(f"Created: geo_distance_km  (median={df['geo_distance_km'].median():.1f} km)")
    return df


# ── Step 5: Amount & population features ─────────────────────────────────────

def engineer_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    _header("AMOUNT FEATURES")

    df["amt_log"] = np.log1p(df["amt"])

    grp = df.groupby("category")["amt"]
    cat_mean = grp.transform("mean")
    cat_std = grp.transform("std").replace(0, 1)
    df["amt_zscore_category"] = (df["amt"] - cat_mean) / cat_std

    df["amt_pct_rank"] = df["amt"].rank(pct=True)

    df["city_pop_log"] = np.log1p(df["city_pop"])

    _info("Created: amt_log, amt_zscore_category, amt_pct_rank, city_pop_log")
    return df


# ── Step 6: Categorical encoding ─────────────────────────────────────────────

def _frequency_encode(df: pd.DataFrame, col: str) -> pd.Series:
    freq = df[col].value_counts(normalize=True)
    return df[col].map(freq).astype(np.float32)


def _target_encode(
    df: pd.DataFrame, col: str, target: str, smoothing: int = 100
) -> pd.Series:
    global_mean = df[target].mean()
    agg = df.groupby(col)[target].agg(["mean", "count"])
    smooth = (agg["count"] * agg["mean"] + smoothing * global_mean) / (agg["count"] + smoothing)
    return df[col].map(smooth).astype(np.float32)


def encode_categoricals(df: pd.DataFrame, target: str) -> pd.DataFrame:
    _header("CATEGORICAL ENCODING")
    _warn("Target encoding uses full dataset — for production, fit on train only.")

    df["gender_bin"] = (df["gender"] == "M").astype(np.int8)

    df["category_freq"] = _frequency_encode(df, "category")
    df["category_target_enc"] = _target_encode(df, "category", target)

    for col in ["state", "merchant", "job", "city"]:
        df[f"{col}_freq"] = _frequency_encode(df, col)

    _info("Created: gender_bin, category_freq, category_target_enc, "
          "state_freq, merchant_freq, job_freq, city_freq")
    return df


# ── Step 7: Drop intermediates ───────────────────────────────────────────────

def drop_intermediate_columns(df: pd.DataFrame) -> pd.DataFrame:
    _header("DROPPING INTERMEDIATE COLUMNS")
    to_drop = [c for c in INTERMEDIATE_DROP if c in df.columns]
    df = df.drop(columns=to_drop)
    _info(f"Dropped {len(to_drop)} columns")

    remaining_obj = df.select_dtypes(include=["object", "string"]).columns.tolist()
    if remaining_obj:
        _warn(f"Non-numeric columns still present (dropping): {remaining_obj}")
        df = df.drop(columns=remaining_obj)

    _info(f"Final shape before ranking: {df.shape[0]:,} rows x {df.shape[1]} columns")
    return df


# ── Step 8a: Target correlation metrics ──────────────────────────────────────

def compute_target_correlations(df: pd.DataFrame, target: str) -> pd.DataFrame:
    """Compute point-biserial correlation and mutual information for each
    feature against the binary target.

    Point-biserial r: linear association strength + direction (signed).
    Mutual information: non-linear dependency strength (unsigned, in nats).
    """
    _header("TARGET CORRELATION ANALYSIS")

    X = df.drop(columns=[target])
    y = df[target].values

    # -- Point-biserial correlation (works for continuous vs binary) ----------
    pb_corr = {}
    pb_pval = {}
    for col in X.columns:
        vals = X[col].values.astype(np.float64)
        mask = ~np.isnan(vals)
        if mask.sum() < 10:
            pb_corr[col] = np.nan
            pb_pval[col] = np.nan
            continue
        r, p = pointbiserialr(y[mask], vals[mask])
        pb_corr[col] = round(float(r), 5)
        pb_pval[col] = float(p)

    # -- Mutual information (captures non-linear relationships) ---------------
    _info("Computing mutual information (may take a moment)...")
    mi_scores = mutual_info_classif(
        X.fillna(0), y, discrete_features="auto", n_neighbors=5, random_state=42
    )

    corr_df = pd.DataFrame({
        "feature": X.columns,
        "pb_correlation": [pb_corr[c] for c in X.columns],
        "pb_pvalue": [pb_pval[c] for c in X.columns],
        "mutual_info": np.round(mi_scores, 5),
    })

    # Print summary sorted by |correlation|
    corr_sorted = corr_df.copy()
    corr_sorted["abs_pb"] = corr_sorted["pb_correlation"].abs()
    corr_sorted = corr_sorted.sort_values("abs_pb", ascending=False).reset_index(drop=True)

    _info("Point-biserial correlation with target (signed) + mutual information:")
    print(f"    {'Feature':<25s} {'PB Corr':>9s} {'p-value':>10s} {'MI Score':>9s}")
    print(f"    {'─' * 25} {'─' * 9} {'─' * 10} {'─' * 9}")
    for _, row in corr_sorted.iterrows():
        sig = "***" if row["pb_pvalue"] < 0.001 else "** " if row["pb_pvalue"] < 0.01 else "*  " if row["pb_pvalue"] < 0.05 else "   "
        print(f"    {row['feature']:<25s} {row['pb_correlation']:>+8.4f}  {sig:>4s}      {row['mutual_info']:>8.5f}")

    corr_sorted.drop(columns=["abs_pb"], inplace=True)
    return corr_sorted


# ── Step 8b: Feature importance ranking ───────────────────────────────────────

def rank_features(
    df: pd.DataFrame, target: str, top_k: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    _header("FEATURE IMPORTANCE (LightGBM / RF)")

    X = df.drop(columns=[target])
    y = df[target]

    if _USE_LGBM:
        _info("Using LightGBM (fast, gain-based importance)")
        model = lgb.LGBMClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
    else:
        _warn("LightGBM not available — falling back to RandomForest (slower)")
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )

    model.fit(X, y)

    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    importance_df["rank"] = importance_df.index + 1

    actual_k = min(top_k, len(importance_df))
    selected = importance_df.head(actual_k)["feature"].tolist()

    _info(f"Top-{actual_k} features selected out of {len(importance_df)}")
    for _, row in importance_df.head(actual_k).iterrows():
        bar = "#" * max(1, int(row["importance"] / importance_df["importance"].max() * 30))
        print(f"    {int(row['rank']):>2}. {row['feature']:<25s} {bar} ({row['importance']:.0f})")

    df_selected = df[selected + [target]]
    return importance_df, df_selected


# ── Step 9: Save outputs ─────────────────────────────────────────────────────

def save_outputs(
    df_selected: pd.DataFrame,
    importance_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    output_path: str,
    report_path: str,
    target: str,
    top_k: int,
) -> None:
    _header("SAVING OUTPUTS")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df_selected.to_csv(out, index=False)
    _info(f"CSV: {out}  ({df_selected.shape[0]:,} rows x {df_selected.shape[1]} cols)")

    # Merge importance + correlation into a single ranking table
    merged = importance_df.merge(corr_df, on="feature", how="left")

    report = {
        "timestamp": datetime.now().isoformat(),
        "output_shape": list(df_selected.shape),
        "top_k": top_k,
        "model": "LightGBM" if _USE_LGBM else "RandomForest",
        "feature_ranking": [
            {
                "rank": int(r["rank"]),
                "feature": r["feature"],
                "importance": round(float(r["importance"]), 2),
                "pb_correlation": round(float(r["pb_correlation"]), 5) if pd.notna(r["pb_correlation"]) else None,
                "pb_pvalue": float(r["pb_pvalue"]) if pd.notna(r["pb_pvalue"]) else None,
                "mutual_info": round(float(r["mutual_info"]), 5) if pd.notna(r["mutual_info"]) else None,
            }
            for _, r in merged.iterrows()
        ],
        "selected_features": [
            c for c in df_selected.columns if c != target
        ],
    }

    rpt = Path(report_path)
    rpt.parent.mkdir(parents=True, exist_ok=True)
    rpt.write_text(json.dumps(report, indent=2))
    _info(f"Report: {rpt}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature Engineering Pipeline for Fraud Detection"
    )
    parser.add_argument("csv", help="Path to the input CSV file")
    parser.add_argument("--target", "-t", default="is_fraud", help="Target column name")
    parser.add_argument("--top-k", type=int, default=20, help="Number of top features to select")
    parser.add_argument("--output", "-o", default="output/fraud_features.csv", help="Output CSV path")
    parser.add_argument("--report", "-r", default="output/feature_importance.json", help="Output JSON report path")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"{RED}Error: file not found – {csv_path}{RESET}", file=sys.stderr)
        sys.exit(1)

    df = load_data(str(csv_path), args.target)
    df = drop_immediate_columns(df)
    df = engineer_datetime_features(df)
    df = engineer_velocity_features(df)
    df = engineer_geo_features(df)
    df = engineer_amount_features(df)
    df = encode_categoricals(df, args.target)
    df = drop_intermediate_columns(df)

    corr_df = compute_target_correlations(df, args.target)
    importance_df, df_selected = rank_features(df, args.target, args.top_k)
    save_outputs(df_selected, importance_df, corr_df, args.output, args.report, args.target, args.top_k)

    print(f"\n{BOLD}{GREEN}Done.{RESET}\n")


if __name__ == "__main__":
    main()
