from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


_CANONICAL_COLS = {
    "transaction_id": [
        "transaction_id",
        "txn_id",
        "tx_id",
        "id",
        "trans_num",
        "trans_id",
        "transactionid",
        "txnid",
    ],
    "user_id": [
        "user_id",
        "userid",
        "customer_id",
        "customerid",
        "account_id",
        "accountid",
        "user",
        "customer",
        "cc_num",
    ],
    "amount": [
        "amount",
        "transaction_amount",
        "txn_amount",
        "amt",
        "value",
        "price",
        "total",
    ],
    "timestamp": [
        "timestamp",
        "datetime",
        "trans_date_trans_time",
        "transaction_date_time",
        "transaction_datetime",
        "trans_datetime",
        "date_time",
        "transaction_time",
        "time",
        "date",
        "created_at",
    ],
    "location": [
        "location",
        "merchant_location",
        "city",
        "country",
        "state",
        "region",
        "geo",
    ],
}

_LABEL_CANDIDATES = [
    "label",
    "is_fraud",
    "fraud",
    "class",
    "target",
    "y",
    "anomaly",
    "is_anomaly",
]


@dataclass(frozen=True)
class PreprocessResult:
    df: pd.DataFrame
    label_column: str | None


def _normalize_col(name: str) -> str:
    name = name.strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def _build_rename_map(columns: Iterable[str]) -> dict[str, str]:
    normalized = {_normalize_col(c): c for c in columns}
    rename: dict[str, str] = {}

    for canonical, synonyms in _CANONICAL_COLS.items():
        for syn in synonyms:
            if syn in normalized:
                rename[normalized[syn]] = canonical
                break

    return rename


def preprocess_transactions(raw_df: pd.DataFrame, label_column: str | None = None) -> PreprocessResult:
    df = raw_df.copy()

    # Normalize column names and map common synonyms to canonical names.
    df.columns = [_normalize_col(c) for c in df.columns]
    rename_map = _build_rename_map(df.columns)
    if rename_map:
        df = df.rename(columns=rename_map)

    # Some real-world datasets (e.g., anonymized fraud datasets) may not include user_id.
    # In that case, treat all transactions as belonging to a single synthetic user.
    if "user_id" not in df.columns:
        df["user_id"] = "global"

    required = {"amount", "timestamp"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + ". Found columns: "
            + ", ".join(sorted(df.columns))
        )

    # Detect label column if not provided.
    detected_label: str | None = None
    if label_column and label_column in df.columns:
        detected_label = label_column
    else:
        for cand in _LABEL_CANDIDATES:
            if cand in df.columns:
                detected_label = cand
                break

    # Parse/normalize core types first (avoid turning missing user_id into string "nan")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")

    # Treat blank user_id as missing
    df["user_id"] = df["user_id"].replace(r"^\s*$", np.nan, regex=True)

    if "location" not in df.columns:
        df["location"] = "unknown"
    else:
        df["location"] = df["location"].astype(str).replace({"nan": "unknown"})

    # Impute missing amounts (median) when possible
    if df["amount"].isna().any():
        median_amount = df["amount"].median(skipna=True)
        if not np.isfinite(median_amount):
            raise ValueError("Amount column could not be parsed (all values missing/non-numeric).")
        df["amount"] = df["amount"].fillna(median_amount)

    # Drop rows where timestamp or user_id is missing (cannot be reliably imputed)
    before = len(df)
    df = df.dropna(subset=["timestamp", "user_id"]).copy()
    if len(df) == 0:
        raise ValueError("All rows were dropped after parsing timestamp/amount/user_id.")

    # Finalize ids as strings
    df["user_id"] = df["user_id"].astype(str)

    if "transaction_id" not in df.columns:
        df["transaction_id"] = np.arange(len(df), dtype=np.int64).astype(str)
    else:
        df["transaction_id"] = df["transaction_id"].astype(str)

    # De-dup
    if df["transaction_id"].nunique(dropna=False) == len(df):
        # Unique transaction ids; no action
        pass
    else:
        df = df.drop_duplicates(subset=["transaction_id"], keep="first").copy()

    # If transaction_id is not reliable, also remove full-row duplicates.
    df = df.drop_duplicates(keep="first").copy()

    # Normalize location empties
    df["location"] = df["location"].replace({"": "unknown", "none": "unknown", "null": "unknown"})

    # Ensure stable ordering for time features downstream
    df = df.sort_values(["user_id", "timestamp", "transaction_id"], kind="mergesort").reset_index(drop=True)

    # Basic sanity
    if not np.isfinite(df["amount"]).all():
        raise ValueError("Non-finite values found in amount after preprocessing.")

    # Informational: if many rows were dropped, user sees it via API metadata (stored upstream).
    _ = before

    return PreprocessResult(df=df, label_column=detected_label)
