from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FeatureBuildResult:
    df_enriched: pd.DataFrame
    X: pd.DataFrame
    feature_columns: list[str]


def _safe_div(num: pd.Series, den: pd.Series, fill: float = 0.0) -> pd.Series:
    out = num / den.replace(0, np.nan)
    return out.replace([np.inf, -np.inf], np.nan).fillna(fill)


def build_features(df: pd.DataFrame, label_column: str | None = None) -> FeatureBuildResult:
    if len(df) == 0:
        raise ValueError("Empty dataframe")

    # Preserve any numeric columns already present in the input (e.g. anonymized PCA components).
    passthrough_numeric: list[str] = []
    for c in df.columns:
        if c in {"transaction_id", "user_id", "timestamp", "location"}:
            continue
        if label_column is not None and c == label_column:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            passthrough_numeric.append(c)

    out = df.copy()

    ts = out["timestamp"]
    out["hour"] = ts.dt.hour.astype(int)
    out["day_of_week"] = ts.dt.dayofweek.astype(int)
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)

    # Cyclical encodings
    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24.0)
    out["dow_sin"] = np.sin(2 * np.pi * out["day_of_week"] / 7.0)
    out["dow_cos"] = np.cos(2 * np.pi * out["day_of_week"] / 7.0)

    # Amount transforms
    out["amount_is_negative"] = (out["amount"] < 0).astype(int)
    out["amount_abs"] = out["amount"].abs()
    out["amount_log1p"] = np.log1p(out["amount_abs"])

    # Per-user aggregates
    g = out.groupby("user_id", sort=False)
    out["user_txn_count_total"] = g["transaction_id"].transform("size").astype(float)
    out["user_amount_mean"] = g["amount"].transform("mean")
    out["user_amount_median"] = g["amount"].transform("median")
    out["user_amount_std"] = g["amount"].transform("std").fillna(0.0)

    # Robust MAD per user
    user_median_map = out.groupby("user_id")["amount"].median()
    abs_dev = (out["amount"] - out["user_id"].map(user_median_map)).abs()
    user_mad_map = abs_dev.groupby(out["user_id"]).median()
    out["user_amount_mad"] = out["user_id"].map(user_mad_map).fillna(0.0)

    robust_scale = 1.4826 * out["user_amount_mad"].replace(0.0, np.nan)
    out["amount_robust_z"] = ((out["amount"] - out["user_amount_median"]) / robust_scale).fillna(0.0)
    out["amount_robust_z"] = out["amount_robust_z"].clip(-20.0, 20.0)

    out["amount_ratio_user_mean"] = _safe_div(out["amount_abs"], out["user_amount_mean"].abs(), fill=0.0)
    out["amount_ratio_user_mean"] = out["amount_ratio_user_mean"].clip(0.0, 50.0)

    # Frequency per user (transactions/day observed)
    out["date"] = ts.dt.date
    out["user_active_days"] = g["date"].transform("nunique").astype(float)
    out["user_txn_per_day"] = _safe_div(out["user_txn_count_total"], out["user_active_days"], fill=0.0)

    # User time pattern probabilities
    out["user_hour_count"] = out.groupby(["user_id", "hour"], sort=False)["transaction_id"].transform("size").astype(float)
    out["user_hour_prob"] = _safe_div(out["user_hour_count"], out["user_txn_count_total"], fill=0.0)

    out["user_dow_count"] = out.groupby(["user_id", "day_of_week"], sort=False)["transaction_id"].transform("size").astype(float)
    out["user_dow_prob"] = _safe_div(out["user_dow_count"], out["user_txn_count_total"], fill=0.0)

    # Location features (categorical but encoded via frequencies)
    out["user_location_count"] = out.groupby(["user_id", "location"], sort=False)["transaction_id"].transform("size").astype(float)
    out["user_location_prob"] = _safe_div(out["user_location_count"], out["user_txn_count_total"], fill=0.0)

    out["location_global_count"] = out.groupby(["location"], sort=False)["transaction_id"].transform("size").astype(float)
    out["location_global_prob"] = out["location_global_count"] / float(len(out))

    # Burstiness: time since previous transaction (per user)
    out["_row_id"] = np.arange(len(out), dtype=np.int64)
    out = out.sort_values(["user_id", "timestamp", "_row_id"], kind="mergesort")
    out["delta_prev_minutes"] = (
        out.groupby("user_id")["timestamp"].diff().dt.total_seconds().div(60.0)
    )
    global_median_delta = float(out["delta_prev_minutes"].median(skipna=True)) if out["delta_prev_minutes"].notna().any() else 0.0
    out["delta_prev_minutes"] = out["delta_prev_minutes"].fillna(global_median_delta)

    out["user_delta_median"] = out.groupby("user_id", sort=False)["delta_prev_minutes"].transform("median").replace(0.0, np.nan)
    out["delta_ratio_user"] = _safe_div(out["delta_prev_minutes"], out["user_delta_median"], fill=1.0)
    out["delta_prev_minutes_log1p"] = np.log1p(out["delta_prev_minutes"].clip(lower=0.0))

    out = out.sort_values(["_row_id"], kind="mergesort").drop(columns=["_row_id"])

    # Model feature set
    feature_columns = [
        # passthrough numeric inputs first (if any)
        *passthrough_numeric,
        "amount_log1p",
        "amount_is_negative",
        "amount_robust_z",
        "amount_ratio_user_mean",
        "user_txn_per_day",
        "user_hour_prob",
        "user_dow_prob",
        "user_location_prob",
        "location_global_prob",
        "delta_prev_minutes_log1p",
        "delta_ratio_user",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "is_weekend",
    ]

    # Deduplicate while preserving order
    seen: set[str] = set()
    feature_columns = [c for c in feature_columns if not (c in seen or seen.add(c))]

    X = out[feature_columns].astype(float).replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0.0)

    return FeatureBuildResult(df_enriched=out, X=X, feature_columns=feature_columns)
