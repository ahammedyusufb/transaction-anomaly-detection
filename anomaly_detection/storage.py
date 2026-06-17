from __future__ import annotations

import json
import os
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .pipeline import AnalysisResult, save_bundle


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class DatasetInfo:
    dataset_id: str
    dataset_dir: Path
    filename: str
    created_at: str
    row_count: int
    columns: list[str]


@dataclass(frozen=True)
class AnalysisInfo:
    dataset_id: str
    analysis_id: str
    analysis_dir: Path
    model: str
    created_at: str


class FileStorage:
    def __init__(self, base_dir: str | Path | None = None) -> None:
        base = Path(base_dir) if base_dir is not None else Path(os.getenv("DATA_DIR", "data"))
        self.base_dir = base
        self.datasets_dir = self.base_dir / "datasets"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)

    def create_dataset_from_csv_bytes(self, csv_bytes: bytes, filename: str) -> DatasetInfo:
        dataset_id = uuid.uuid4().hex
        ds_dir = self.datasets_dir / dataset_id
        ds_dir.mkdir(parents=True, exist_ok=True)

        raw_path = ds_dir / "raw.csv"
        raw_path.write_bytes(csv_bytes)

        df = pd.read_csv(raw_path)
        meta = {
            "dataset_id": dataset_id,
            "filename": filename,
            "created_at": _utc_now_iso(),
            "row_count": int(len(df)),
            "columns": list(df.columns),
        }
        (ds_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        return DatasetInfo(
            dataset_id=dataset_id,
            dataset_dir=ds_dir,
            filename=filename,
            created_at=meta["created_at"],
            row_count=meta["row_count"],
            columns=meta["columns"],
        )

    def load_dataset_df(self, dataset_id: str) -> pd.DataFrame:
        raw_path = self.datasets_dir / dataset_id / "raw.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_id}")
        return pd.read_csv(raw_path)

    def create_analysis(self, dataset_id: str, result: AnalysisResult) -> AnalysisInfo:
        analysis_id = uuid.uuid4().hex
        analysis_dir = self.datasets_dir / dataset_id / "analyses" / analysis_id
        analysis_dir.mkdir(parents=True, exist_ok=True)

        created_at = _utc_now_iso()

        # Persist results
        results_path = analysis_dir / "results.csv"
        result.results_df.to_csv(results_path, index=False)

        # Persist metadata
        (analysis_dir / "config.json").write_text(
            json.dumps(result.bundle.get("config", {}), indent=2), encoding="utf-8"
        )
        (analysis_dir / "summary.json").write_text(
            json.dumps(
                {
                    "dataset_id": dataset_id,
                    "analysis_id": analysis_id,
                    "created_at": created_at,
                    "model": result.model,
                    "threshold_used": result.threshold_used,
                    "n_rows": int(len(result.results_df)),
                    "n_anomalies": int(result.results_df["is_anomaly"].sum()),
                    "score_summary": result.score_summary,
                    "model_info": result.model_info,
                    "feature_columns": result.feature_columns,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        if result.metrics is not None:
            (analysis_dir / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")

        # Persist model bundle for future scoring
        save_bundle(result.bundle, str(analysis_dir / "model.joblib"))

        return AnalysisInfo(
            dataset_id=dataset_id,
            analysis_id=analysis_id,
            analysis_dir=analysis_dir,
            model=result.model,
            created_at=created_at,
        )

    def load_results_df(self, dataset_id: str, analysis_id: str) -> pd.DataFrame:
        p = self.datasets_dir / dataset_id / "analyses" / analysis_id / "results.csv"
        if not p.exists():
            raise FileNotFoundError(f"Results not found for dataset={dataset_id} analysis={analysis_id}")
        return pd.read_csv(p)

    def load_summary(self, dataset_id: str, analysis_id: str) -> dict[str, Any]:
        p = self.datasets_dir / dataset_id / "analyses" / analysis_id / "summary.json"
        if not p.exists():
            raise FileNotFoundError(f"Summary not found for dataset={dataset_id} analysis={analysis_id}")
        return json.loads(p.read_text(encoding="utf-8"))

    def load_metrics(self, dataset_id: str, analysis_id: str) -> dict[str, Any] | None:
        p = self.datasets_dir / dataset_id / "analyses" / analysis_id / "metrics.json"
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
