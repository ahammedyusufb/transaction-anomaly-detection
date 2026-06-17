from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from .config import AnalysisConfig
from .data import PreprocessResult, preprocess_transactions
from .evaluation import compute_classification_metrics, find_label_column, score_summary
from .explain import build_reasons
from .features import FeatureBuildResult, build_features
from .models import IsolationForestDetector, OneClassSVMDetector


@dataclass(frozen=True)
class AnalysisResult:
    model: str
    threshold_used: float
    results_df: pd.DataFrame
    score_summary: dict[str, float]
    metrics: dict[str, Any] | None
    model_info: dict[str, Any]
    feature_columns: list[str]
    bundle: dict[str, Any]


def _normalize_scores(raw_scores: np.ndarray) -> np.ndarray:
    raw = np.asarray(raw_scores, dtype=float)
    if raw.size == 0:
        return raw

    lo = float(np.min(raw))
    hi = float(np.max(raw))
    if hi - lo < 1e-12:
        return np.zeros_like(raw)
    return (raw - lo) / (hi - lo)


def _threshold_from_fraction(scores_0_1: np.ndarray, fraction: float) -> float:
    fraction = float(fraction)
    fraction = min(max(fraction, 1e-6), 0.499999)
    return float(np.quantile(scores_0_1, 1.0 - fraction))


def _fit_and_score(df: pd.DataFrame, config: AnalysisConfig, model_name: str) -> AnalysisResult:
    prep: PreprocessResult = preprocess_transactions(df, label_column=config.label_column)
    feat: FeatureBuildResult = build_features(prep.df, label_column=prep.label_column)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feat.X.values)

    if model_name == "isolation_forest":
        detector = IsolationForestDetector(
            n_estimators=config.iforest_n_estimators,
            max_samples=config.iforest_max_samples,
            random_state=config.random_state,
        )
    elif model_name == "oneclass_svm":
        nu = float(config.ocsvm_nu) if config.ocsvm_nu is not None else float(config.anomaly_fraction)
        detector = OneClassSVMDetector(
            nu=nu,
            kernel=config.ocsvm_kernel,
            gamma=config.ocsvm_gamma,
            random_state=config.random_state,
            prefer_sgd=True,
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")

    detector.fit(X_scaled)
    raw_scores = detector.anomaly_score(X_scaled)
    scores = _normalize_scores(raw_scores)

    threshold_used = float(config.threshold) if config.threshold is not None else _threshold_from_fraction(scores, config.anomaly_fraction)
    is_anomaly = scores >= threshold_used

    # 2D embedding for cluster-ish visualization
    pca = PCA(n_components=2, random_state=config.random_state)
    emb = pca.fit_transform(X_scaled)

    df_out = feat.df_enriched.copy()
    df_out["anomaly_score"] = scores
    df_out["is_anomaly"] = is_anomaly
    df_out["model"] = model_name
    df_out["pca1"] = emb[:, 0]
    df_out["pca2"] = emb[:, 1]

    df_out["reasons"] = build_reasons(
        df_out,
        pd.Series(is_anomaly, index=df_out.index),
        feature_columns=feat.feature_columns,
        X_scaled=X_scaled,
        top_k=3,
    )

    # Produce a compact, interface-friendly results frame
    keep_cols = [
        "transaction_id",
        "user_id",
        "amount",
        "timestamp",
        "location",
        "anomaly_score",
        "is_anomaly",
        "model",
        "reasons",
        "pca1",
        "pca2",
        # key interpretable engineered fields
        "amount_ratio_user_mean",
        "amount_robust_z",
        "user_txn_per_day",
        "user_hour_prob",
        "user_dow_prob",
        "user_location_prob",
        "delta_prev_minutes",
        "delta_ratio_user",
    ]

    for c in keep_cols:
        if c not in df_out.columns:
            df_out[c] = np.nan

    results_df = df_out[keep_cols].copy()
    results_df["timestamp"] = pd.to_datetime(results_df["timestamp"], utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    metrics: dict[str, Any] | None = None
    label_col = prep.label_column or find_label_column(prep.df)
    if label_col is not None and label_col in prep.df.columns:
        metrics = compute_classification_metrics(prep.df[label_col], pd.Series(is_anomaly, index=prep.df.index))

    bundle = {
        "config": config.model_dump(),
        "feature_columns": feat.feature_columns,
        "scaler": scaler,
        "detector": detector,
        "pca": pca,
    }

    return AnalysisResult(
        model=model_name,
        threshold_used=threshold_used,
        results_df=results_df,
        score_summary=score_summary(scores),
        metrics=metrics,
        model_info=detector.model_info(),
        feature_columns=feat.feature_columns,
        bundle=bundle,
    )


def run_analysis(df: pd.DataFrame, config: AnalysisConfig) -> dict[str, AnalysisResult]:
    """Run analysis for one model or both.

    Returns a dict keyed by model name.
    """

    if config.model == "both":
        res_if = _fit_and_score(df, config, "isolation_forest")
        res_svm = _fit_and_score(df, config, "oneclass_svm")
        return {"isolation_forest": res_if, "oneclass_svm": res_svm}

    return {config.model: _fit_and_score(df, config, config.model)}


def save_bundle(bundle: dict[str, Any], path: str) -> None:
    dump(bundle, path)
