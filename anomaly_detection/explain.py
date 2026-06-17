from __future__ import annotations

import numpy as np
import pandas as pd


def build_reasons(
    df_enriched: pd.DataFrame,
    is_anomaly: pd.Series,
    *,
    feature_columns: list[str] | None = None,
    X_scaled: np.ndarray | None = None,
    top_k: int = 3,
) -> pd.Series:
    """Return a string reasons column (blank for non-anomalies).

    The system uses:
    - human-friendly heuristics (amount/time/location/burst)
    - plus an optional generic fallback: top standardized feature deviations
      (useful for anonymized datasets with numeric components like v1..v28).
    """

    reasons = pd.Series([""] * len(df_enriched), index=df_enriched.index, dtype="object")
    if len(df_enriched) == 0:
        return reasons

    idx = is_anomaly[is_anomaly].index
    if len(idx) == 0:
        return reasons

    dfa = df_enriched.loc[idx]

    # Heuristic flags (interpretable, dataset-agnostic)
    high_amount = (dfa["amount_ratio_user_mean"] >= 3.0) | (dfa["amount_robust_z"] >= 3.0)
    unusual_hour = (dfa["user_hour_prob"] <= 0.05) & (dfa["user_txn_count_total"] >= 20)
    unusual_dow = (dfa["user_dow_prob"] <= 0.05) & (dfa["user_txn_count_total"] >= 20)
    rapid_repeat = (dfa["delta_ratio_user"] <= 0.2) & (dfa["user_txn_count_total"] >= 5)
    unusual_location = (
        (dfa["location"].astype(str).str.lower() != "unknown")
        & (dfa["user_location_prob"] <= 0.1)
        & (dfa["user_txn_count_total"] >= 10)
    )

    # Build per-row reason strings
    out = []
    use_generic = feature_columns is not None and X_scaled is not None and len(feature_columns) == X_scaled.shape[1]
    excluded = {"hour_sin", "hour_cos", "dow_sin", "dow_cos"}
    explainable_cols = (
        [c for c in (feature_columns or []) if c not in excluded]
        if use_generic
        else []
    )
    if use_generic:
        explainable_idx = np.array([feature_columns.index(c) for c in explainable_cols], dtype=int)

    for i, row in dfa.iterrows():
        r: list[str] = []

        if bool(high_amount.loc[i]):
            user_med = float(row.get("user_amount_median", np.nan))
            z = float(row.get("amount_robust_z", 0.0))
            ratio = float(row.get("amount_ratio_user_mean", 0.0))
            r.append(
                f"Unusually high amount vs user baseline (amount={row['amount']:.2f}, user_median={user_med:.2f}, z={z:.1f}, ratio={ratio:.1f}x)"
            )

        if bool(unusual_hour.loc[i]):
            prob = float(row.get("user_hour_prob", 0.0))
            r.append(f"Abnormal transaction hour for user (hour={int(row['hour'])}, user_hour_prob={prob:.1%})")

        if bool(unusual_dow.loc[i]):
            prob = float(row.get("user_dow_prob", 0.0))
            r.append(
                f"Abnormal day-of-week for user (dow={int(row['day_of_week'])}, user_dow_prob={prob:.1%})"
            )

        if bool(rapid_repeat.loc[i]):
            delta = float(row.get("delta_prev_minutes", np.nan))
            ratio = float(row.get("delta_ratio_user", 1.0))
            r.append(
                f"Rapid repeat transaction vs user’s typical pacing (minutes_since_prev={delta:.2f}, ratio_to_user_median={ratio:.2f})"
            )

        if bool(unusual_location.loc[i]):
            loc = str(row.get("location", "unknown"))
            prob = float(row.get("user_location_prob", 0.0))
            r.append(f"Unusual location for user (location={loc}, user_location_prob={prob:.1%})")

        if not r:
            # Generic fallback: highlight which model inputs are most extreme.
            if use_generic and explainable_cols:
                row_pos = int(i)
                z = np.abs(X_scaled[row_pos, explainable_idx])
                if np.isfinite(z).any():
                    top = np.argsort(-z)[: max(1, int(top_k))]
                    parts = [f"{explainable_cols[j]}(|z|={float(z[j]):.1f})" for j in top]
                    r.append("Extreme feature deviations: " + ", ".join(parts))
                else:
                    r.append("High anomaly score relative to peers (review recommended)")
            else:
                r.append("High anomaly score relative to peers (review recommended)")

        out.append("; ".join(r))

    reasons.loc[idx] = out
    return reasons
