#!/usr/bin/env python3
"""
Feature Cleaning & Engineering Tester
======================================
Comprehensive diagnostic tool for tabular (CSV) data.
Produces a full report on data quality issues and suggests
feature engineering transformations.

Usage:
    python scripts/feature_tester.py data.csv
    python scripts/feature_tester.py data.csv --output report.json
    python scripts/feature_tester.py data.csv --target y --top-k 20
"""

import argparse
import json
import sys
import warnings
from pathlib import Path
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Colour helpers (for terminal output) ─────────────────────────────────────

RED = "\033[91m"
YELLOW = "\033[93m"
GREEN = "\033[92m"
CYAN = "\033[96m"
BOLD = "\033[1m"
RESET = "\033[0m"


def _header(title: str) -> str:
    bar = "=" * 60
    return f"\n{BOLD}{CYAN}{bar}\n  {title}\n{bar}{RESET}"


def _warn(msg: str) -> str:
    return f"  {YELLOW}[!]{RESET} {msg}"


def _ok(msg: str) -> str:
    return f"  {GREEN}[OK]{RESET} {msg}"


def _err(msg: str) -> str:
    return f"  {RED}[!!]{RESET} {msg}"


# ── 1. Basic Profiling ───────────────────────────────────────────────────────

def profile_basic(df: pd.DataFrame) -> Dict[str, Any]:
    mem_mb = df.memory_usage(deep=True).sum() / 1e6
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "memory_mb": round(mem_mb, 2),
        "dtypes": df.dtypes.astype(str).value_counts().to_dict(),
        "duplicated_rows": int(df.duplicated().sum()),
    }


# ── 2. Missing Values ────────────────────────────────────────────────────────

def analyse_missing(df: pd.DataFrame) -> Dict[str, Any]:
    total = len(df)
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    details = {
        col: {
            "count": int(cnt),
            "pct": round(cnt / total * 100, 2),
            "suggested_action": _suggest_missing_action(df[col], cnt / total),
        }
        for col, cnt in missing.items()
    }
    return {
        "total_cells": int(total * len(df.columns)),
        "total_missing": int(missing.sum()),
        "pct_missing": round(missing.sum() / (total * len(df.columns)) * 100, 2),
        "columns": details,
    }


def _suggest_missing_action(series: pd.Series, pct: float) -> str:
    if pct > 0.60:
        return "DROP column (>60% missing)"
    if pct > 0.30:
        return "FLAG with indicator + impute or drop"
    if series.dtype in ("float64", "int64", "float32", "int32"):
        return "IMPUTE with median (numeric)"
    return "IMPUTE with mode (categorical)"


# ── 3. Duplicate Analysis ────────────────────────────────────────────────────

def analyse_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    dup_rows = int(df.duplicated().sum())
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=False) <= 1]
    return {
        "duplicate_rows": dup_rows,
        "pct_duplicate_rows": round(dup_rows / len(df) * 100, 2) if len(df) else 0,
        "constant_columns": constant_cols,
    }


# ── 4. Dtype Recommendations ─────────────────────────────────────────────────

def recommend_dtypes(df: pd.DataFrame) -> Dict[str, str]:
    recs: Dict[str, str] = {}
    for col in df.columns:
        s = df[col]
        if s.dtype == "object":
            n_unique = s.nunique(dropna=True)
            ratio = n_unique / len(s) if len(s) else 1
            if ratio < 0.05:
                recs[col] = "category (low cardinality)"
            elif _looks_numeric(s):
                recs[col] = "numeric (parse strings to float/int)"
            elif _looks_datetime(s):
                recs[col] = "datetime (parse to datetime64)"
        elif s.dtype == "float64":
            if (s.dropna() % 1 == 0).all():
                recs[col] = "int (all whole numbers stored as float)"
        elif s.dtype == "int64":
            if s.nunique() <= 2:
                recs[col] = "bool / binary flag"
    return recs


def _looks_numeric(s: pd.Series, sample_n: int = 200) -> bool:
    sample = s.dropna().head(sample_n)
    if len(sample) == 0:
        return False
    try:
        pd.to_numeric(sample, errors="raise")
        return True
    except (ValueError, TypeError):
        return False


def _looks_datetime(s: pd.Series, sample_n: int = 50) -> bool:
    sample = s.dropna().head(sample_n)
    if len(sample) == 0:
        return False
    try:
        pd.to_datetime(sample, errors="raise", infer_datetime_format=True)
        return True
    except (ValueError, TypeError):
        return False


# ── 5. Cardinality Analysis ──────────────────────────────────────────────────

def analyse_cardinality(df: pd.DataFrame) -> Dict[str, Any]:
    rows = len(df)
    result = {}
    for col in df.columns:
        n_unique = df[col].nunique(dropna=True)
        ratio = n_unique / rows if rows else 0
        encoding = _suggest_encoding(df[col], n_unique, ratio)
        result[col] = {
            "unique": n_unique,
            "pct_unique": round(ratio * 100, 2),
            "suggested_encoding": encoding,
        }
    return result


def _suggest_encoding(s: pd.Series, n_unique: int, ratio: float) -> str:
    if s.dtype in ("float64", "float32", "int64", "int32"):
        return "keep numeric"
    if n_unique <= 2:
        return "binary encode (0/1)"
    if n_unique <= 10:
        return "one-hot encode"
    if n_unique <= 50:
        return "target encode or ordinal encode"
    if ratio > 0.5:
        return "HIGH cardinality – hash, embed, or drop"
    return "target encode or frequency encode"


# ── 6. Outlier Detection (numeric) ───────────────────────────────────────────

def detect_outliers(df: pd.DataFrame) -> Dict[str, Any]:
    num_cols = df.select_dtypes(include="number").columns
    results = {}
    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lower) | (s > upper)).sum())
        if n_out > 0:
            results[col] = {
                "n_outliers_iqr": n_out,
                "pct_outliers": round(n_out / len(s) * 100, 2),
                "range": [round(float(lower), 4), round(float(upper), 4)],
                "min": round(float(s.min()), 4),
                "max": round(float(s.max()), 4),
                "suggested_action": (
                    "CLIP or WINSORIZE" if n_out / len(s) < 0.05 else "INVESTIGATE distribution"
                ),
            }
    return results


# ── 7. Skewness & Transform Suggestions ─────────────────────────────────────

def analyse_skewness(df: pd.DataFrame) -> Dict[str, Any]:
    num_cols = df.select_dtypes(include="number").columns
    results = {}
    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 10:
            continue
        skew = float(s.skew())
        if abs(skew) > 1.0:
            results[col] = {
                "skewness": round(skew, 3),
                "suggested_transform": _suggest_transform(s, skew),
            }
    return results


def _suggest_transform(s: pd.Series, skew: float) -> str:
    if (s > 0).all():
        if abs(skew) > 2:
            return "log1p (strong positive skew, all positive)"
        return "sqrt (moderate skew, all positive)"
    if skew > 1:
        return "yeo-johnson (positive skew, has negatives)"
    return "yeo-johnson (negative skew)"


# ── 8. Correlation (numeric) ─────────────────────────────────────────────────

def analyse_correlation(
    df: pd.DataFrame, threshold: float = 0.90
) -> Dict[str, Any]:
    num_df = df.select_dtypes(include="number")
    if num_df.shape[1] < 2:
        return {"high_correlation_pairs": []}
    corr = num_df.corr()
    pairs = []
    seen = set()
    for i in range(len(corr.columns)):
        for j in range(i + 1, len(corr.columns)):
            r = corr.iloc[i, j]
            if abs(r) >= threshold:
                a, b = corr.columns[i], corr.columns[j]
                if (a, b) not in seen:
                    seen.add((a, b))
                    pairs.append({
                        "col_a": a,
                        "col_b": b,
                        "correlation": round(float(r), 4),
                        "action": "consider dropping one (multicollinearity)",
                    })
    return {"high_correlation_pairs": pairs, "threshold": threshold}


# ── 9. Target Leakage Check (optional) ───────────────────────────────────────

def check_target_leakage(
    df: pd.DataFrame, target: str, threshold: float = 0.95
) -> List[Dict[str, Any]]:
    if target not in df.columns:
        return []
    num_df = df.select_dtypes(include="number")
    if target not in num_df.columns:
        return []
    suspects = []
    for col in num_df.columns:
        if col == target:
            continue
        r = num_df[target].corr(num_df[col])
        if abs(r) >= threshold:
            suspects.append({
                "column": col,
                "correlation_with_target": round(float(r), 4),
                "warning": "POSSIBLE LEAKAGE – very high correlation with target",
            })
    return suspects


# ── 10. Feature Engineering Suggestions ──────────────────────────────────────

def suggest_features(df: pd.DataFrame) -> List[str]:
    suggestions: List[str] = []
    dt_cols = df.select_dtypes(include="datetime").columns.tolist()
    obj_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

    # detect datetimes hiding as strings
    for col in obj_cols:
        if _looks_datetime(df[col]):
            dt_cols.append(col)

    if dt_cols:
        suggestions.append(
            f"DATETIME features from {dt_cols}: extract year, month, day, "
            "day_of_week, hour, is_weekend, elapsed_days"
        )

    num_cols = df.select_dtypes(include="number").columns
    if len(num_cols) >= 2:
        top = list(num_cols[:5])
        suggestions.append(
            f"INTERACTION features: pairwise ratios / products among {top}"
        )

    for col in num_cols:
        s = df[col].dropna()
        if len(s) > 50 and s.nunique() > 20:
            suggestions.append(
                f"BINNING: discretize '{col}' into quantile bins (qcut)"
            )
            break  # one example is enough

    cat_cols = [c for c in obj_cols if df[c].nunique() <= 50]
    if len(cat_cols) >= 2:
        suggestions.append(
            f"CROSS features: combine categorical pairs from {cat_cols[:4]}"
        )

    text_cols = [c for c in obj_cols if df[c].dropna().str.len().mean() > 50]
    if text_cols:
        suggestions.append(
            f"TEXT features from {text_cols}: char_count, word_count, TF-IDF"
        )

    return suggestions


# ── Report Assembly ──────────────────────────────────────────────────────────

def run_full_report(
    df: pd.DataFrame,
    target: Optional[str] = None,
    top_k: int = 30,
    corr_threshold: float = 0.90,
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "basic_profile": profile_basic(df),
        "missing_values": analyse_missing(df),
        "duplicates": analyse_duplicates(df),
        "dtype_recommendations": recommend_dtypes(df),
        "cardinality": analyse_cardinality(df),
        "outliers": detect_outliers(df),
        "skewness_transforms": analyse_skewness(df),
        "correlation": analyse_correlation(df, threshold=corr_threshold),
        "feature_suggestions": suggest_features(df),
    }
    if target:
        report["target_leakage"] = check_target_leakage(df, target)
    return report


# ── Pretty-print to terminal ─────────────────────────────────────────────────

def print_report(report: Dict[str, Any]) -> None:
    bp = report["basic_profile"]
    print(_header("BASIC PROFILE"))
    print(f"  Rows: {bp['rows']:,}   Columns: {bp['columns']}   Memory: {bp['memory_mb']} MB")
    print(f"  Dtypes: {bp['dtypes']}")
    if bp["duplicated_rows"]:
        print(_warn(f"{bp['duplicated_rows']:,} duplicate rows ({bp['duplicated_rows']/bp['rows']*100:.1f}%)"))
    else:
        print(_ok("No duplicate rows"))

    # Missing
    mv = report["missing_values"]
    print(_header("MISSING VALUES"))
    if mv["total_missing"] == 0:
        print(_ok("No missing values"))
    else:
        print(_warn(f"{mv['total_missing']:,} missing cells ({mv['pct_missing']}%)"))
        for col, info in list(mv["columns"].items())[:15]:
            print(f"    {col:<30s} {info['count']:>7,} ({info['pct']:.1f}%)  -> {info['suggested_action']}")

    # Duplicates / constants
    dup = report["duplicates"]
    print(_header("DUPLICATES & CONSTANTS"))
    if dup["duplicate_rows"]:
        print(_warn(f"{dup['duplicate_rows']:,} duplicate rows"))
    else:
        print(_ok("No duplicate rows"))
    if dup["constant_columns"]:
        print(_err(f"Constant columns (drop these): {dup['constant_columns']}"))
    else:
        print(_ok("No constant columns"))

    # Dtype recommendations
    dr = report["dtype_recommendations"]
    print(_header("DTYPE RECOMMENDATIONS"))
    if not dr:
        print(_ok("All dtypes look reasonable"))
    else:
        for col, rec in dr.items():
            print(f"    {col:<30s} -> {rec}")

    # Cardinality (show only high-cardinality or notable)
    card = report["cardinality"]
    high_card = {k: v for k, v in card.items() if "HIGH" in v.get("suggested_encoding", "")}
    print(_header("CARDINALITY"))
    if high_card:
        for col, info in high_card.items():
            print(_warn(f"{col}: {info['unique']:,} unique ({info['pct_unique']}%) -> {info['suggested_encoding']}"))
    else:
        print(_ok("No problematic high-cardinality columns"))

    # Outliers
    out = report["outliers"]
    print(_header("OUTLIERS (IQR method)"))
    if not out:
        print(_ok("No significant outliers detected"))
    else:
        for col, info in list(out.items())[:10]:
            print(_warn(f"{col}: {info['n_outliers_iqr']} outliers ({info['pct_outliers']}%) -> {info['suggested_action']}"))

    # Skewness
    sk = report["skewness_transforms"]
    print(_header("SKEWED FEATURES"))
    if not sk:
        print(_ok("No highly skewed features"))
    else:
        for col, info in list(sk.items())[:10]:
            print(_warn(f"{col}: skew={info['skewness']} -> {info['suggested_transform']}"))

    # Correlation
    corr = report["correlation"]
    print(_header(f"HIGH CORRELATIONS (|r| >= {corr['threshold']})"))
    if not corr["high_correlation_pairs"]:
        print(_ok("No highly correlated feature pairs"))
    else:
        for p in corr["high_correlation_pairs"]:
            print(_warn(f"{p['col_a']} <-> {p['col_b']}: r={p['correlation']}"))

    # Target leakage
    if "target_leakage" in report:
        print(_header("TARGET LEAKAGE CHECK"))
        if not report["target_leakage"]:
            print(_ok("No obvious leakage detected"))
        else:
            for item in report["target_leakage"]:
                print(_err(f"{item['column']}: r={item['correlation_with_target']} {item['warning']}"))

    # Feature suggestions
    print(_header("FEATURE ENGINEERING SUGGESTIONS"))
    for i, s in enumerate(report["feature_suggestions"], 1):
        print(f"  {i}. {s}")
    if not report["feature_suggestions"]:
        print("  (no automatic suggestions)")

    print(f"\n{BOLD}Report generated at {report['timestamp']}{RESET}\n")


# ── CLI entry point ──────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Feature Cleaning & Engineering Tester – diagnose CSV data quality"
    )
    parser.add_argument("csv", help="Path to the input CSV file")
    parser.add_argument("--output", "-o", help="Save JSON report to this path")
    parser.add_argument("--target", "-t", help="Target column name (enables leakage check)")
    parser.add_argument("--top-k", type=int, default=30, help="Max items shown per section")
    parser.add_argument("--corr-threshold", type=float, default=0.90, help="Correlation alert threshold")
    parser.add_argument("--sep", default=",", help="CSV delimiter (default: comma)")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"{RED}Error: file not found – {csv_path}{RESET}", file=sys.stderr)
        sys.exit(1)

    print(f"{BOLD}Loading {csv_path} ...{RESET}")
    df = pd.read_csv(csv_path, sep=args.sep, low_memory=False)
    print(f"  Loaded {len(df):,} rows x {len(df.columns)} columns\n")

    report = run_full_report(
        df,
        target=args.target,
        top_k=args.top_k,
        corr_threshold=args.corr_threshold,
    )

    print_report(report)

    if args.output:
        out_path = Path(args.output)
        try:
            out_path.write_text(json.dumps(report, indent=2, default=str))
            print(f"{GREEN}JSON report saved to {out_path}{RESET}")
        except FileNotFoundError:
            with open(out_path, "w") as file: 
                json.dump(report, file)

if __name__ == "__main__":
    main()
