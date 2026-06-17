from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support


def find_label_column(df: pd.DataFrame) -> str | None:
    for cand in ["label", "is_fraud", "fraud", "class", "target", "y", "anomaly", "is_anomaly"]:
        if cand in df.columns:
            return cand
    return None


def compute_classification_metrics(y_true: pd.Series, y_pred: pd.Series) -> dict[str, Any]:
    y_true = pd.to_numeric(y_true, errors="coerce").fillna(0).astype(int)
    y_pred = y_pred.astype(int)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        average="binary",
        zero_division=0,
    )

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confusion_matrix": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "support": {"positives": int((y_true == 1).sum()), "negatives": int((y_true == 0).sum())},
    }


def score_summary(scores_0_1: np.ndarray) -> dict[str, float]:
    s = np.asarray(scores_0_1, dtype=float)
    if s.size == 0:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0, "mean": 0.0}

    q = np.quantile(s, [0.5, 0.9, 0.95, 0.99])
    return {
        "min": float(np.min(s)),
        "p50": float(q[0]),
        "p90": float(q[1]),
        "p95": float(q[2]),
        "p99": float(q[3]),
        "max": float(np.max(s)),
        "mean": float(np.mean(s)),
    }
