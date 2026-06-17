from __future__ import annotations

import io
from typing import Any

import pandas as pd
from fastapi import Body, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from anomaly_detection.config import AnalysisConfig
from anomaly_detection.pipeline import run_analysis
from anomaly_detection.storage import FileStorage

from .schemas import (
    AnalyzeJsonRequest,
    AnalyzeJsonResponse,
    AnalyzeResponse,
    ResultsResponse,
    UploadResponse,
)


app = FastAPI(title="Transaction Anomaly Detection API", version="1.0.0")
storage = FileStorage()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename")
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV uploads are supported")

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Empty file")

    try:
        info = storage.create_dataset_from_csv_bytes(contents, filename=file.filename)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {e}")

    return UploadResponse(
        dataset_id=info.dataset_id,
        filename=info.filename,
        row_count=info.row_count,
        columns=info.columns,
    )


def _basic_comparison(analyses: list[dict[str, Any]]) -> dict[str, Any] | None:
    # If both analyses have labeled metrics, compare by F1.
    with_metrics = [a for a in analyses if a.get("metrics")]
    if len(with_metrics) == 2:
        a0, a1 = with_metrics
        f0 = float(a0["metrics"].get("f1", 0.0))
        f1 = float(a1["metrics"].get("f1", 0.0))
        best = a0["model"] if f0 >= f1 else a1["model"]
        return {"selection": "labeled_f1", "best_model": best, "f1": {a0["model"]: f0, a1["model"]: f1}}

    # Unlabeled: compare overlap of top anomalies
    if len(analyses) == 2:
        a0, a1 = analyses
        top0 = set(a0.get("top_anomaly_ids", []))
        top1 = set(a1.get("top_anomaly_ids", []))
        if top0 and top1:
            inter = len(top0 & top1)
            union = len(top0 | top1)
            return {"selection": "unlabeled_overlap", "top_overlap_jaccard": inter / union if union else 0.0}

    return None


@app.post("/analyze/{dataset_id}", response_model=AnalyzeResponse)
def analyze_dataset(
    dataset_id: str,
    config: AnalysisConfig = Body(default_factory=AnalysisConfig),
) -> AnalyzeResponse:
    try:
        df = storage.load_dataset_df(dataset_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Dataset not found")

    try:
        results_by_model = run_analysis(df, config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    analyses: list[dict[str, Any]] = []
    for model_name, res in results_by_model.items():
        info = storage.create_analysis(dataset_id, res)

        # top anomaly transaction ids for unlabeled comparison
        top_ids = (
            res.results_df.sort_values("anomaly_score", ascending=False)
            .head(min(200, len(res.results_df)))
            .loc[lambda d: d["is_anomaly"]]
            ["transaction_id"]
            .astype(str)
            .tolist()
        )

        analyses.append(
            {
                "analysis_id": info.analysis_id,
                "model": model_name,
                "threshold_used": res.threshold_used,
                "n_rows": int(len(res.results_df)),
                "n_anomalies": int(res.results_df["is_anomaly"].sum()),
                "score_summary": res.score_summary,
                "metrics": res.metrics,
                "top_anomaly_ids": top_ids,
            }
        )

    comparison = _basic_comparison(analyses) if config.model == "both" else None

    return AnalyzeResponse(dataset_id=dataset_id, analyses=analyses, comparison=comparison)


@app.get("/results/{dataset_id}/{analysis_id}")
def get_results(
    dataset_id: str,
    analysis_id: str,
    only_anomalies: bool = Query(True),
    limit: int = Query(200, ge=1, le=10000),
    format: str = Query("json", pattern="^(json|csv)$"),
) -> Any:
    if format == "csv":
        path = storage.datasets_dir / dataset_id / "analyses" / analysis_id / "results.csv"
        if not path.exists():
            raise HTTPException(status_code=404, detail="Results not found")
        return FileResponse(path)

    try:
        df = storage.load_results_df(dataset_id, analysis_id)
        summary = storage.load_summary(dataset_id, analysis_id)
        metrics = storage.load_metrics(dataset_id, analysis_id)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="Results not found")

    if only_anomalies and "is_anomaly" in df.columns:
        df = df[df["is_anomaly"] == True]  # noqa: E712

    if "anomaly_score" in df.columns:
        df = df.sort_values("anomaly_score", ascending=False)

    df = df.head(limit)

    # Convert NaNs to None for JSON
    records = df.where(pd.notnull(df), None).to_dict(orient="records")

    return ResultsResponse(
        dataset_id=dataset_id,
        analysis_id=analysis_id,
        model=str(summary.get("model")),
        threshold_used=float(summary.get("threshold_used")),
        n_rows=int(summary.get("n_rows")),
        n_anomalies=int(summary.get("n_anomalies")),
        score_summary=summary.get("score_summary") or {},
        metrics=metrics,
        results=records,
    )


@app.post("/analyze-json", response_model=AnalyzeJsonResponse)
def analyze_json(req: AnalyzeJsonRequest) -> AnalyzeJsonResponse:
    try:
        df = pd.DataFrame(req.transactions)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid transactions payload: {e}")

    try:
        results_by_model = run_analysis(df, req.config)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {e}")

    analyses: list[dict[str, Any]] = []
    for model_name, res in results_by_model.items():
        top = (
            res.results_df.sort_values("anomaly_score", ascending=False)
            .head(req.config.max_anomalies_returned)
            .to_dict(orient="records")
        )
        analyses.append(
            {
                "model": model_name,
                "threshold_used": res.threshold_used,
                "n_rows": int(len(res.results_df)),
                "n_anomalies": int(res.results_df["is_anomaly"].sum()),
                "score_summary": res.score_summary,
                "metrics": res.metrics,
                "top_results": top,
            }
        )

    comparison = None
    if req.config.model == "both" and len(analyses) == 2:
        # lightweight unlabeled comparison: overlap of top transaction ids
        a0, a1 = analyses
        ids0 = {str(r.get("transaction_id")) for r in a0.get("top_results", [])}
        ids1 = {str(r.get("transaction_id")) for r in a1.get("top_results", [])}
        inter = len(ids0 & ids1)
        union = len(ids0 | ids1)
        comparison = {"top_overlap_jaccard": inter / union if union else 0.0}

    return AnalyzeJsonResponse(analyses=analyses, comparison=comparison)
