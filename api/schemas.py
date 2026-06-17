from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from anomaly_detection.config import AnalysisConfig


class UploadResponse(BaseModel):
    dataset_id: str
    filename: str
    row_count: int
    columns: list[str]


class AnalyzeResponse(BaseModel):
    dataset_id: str
    analyses: list[dict[str, Any]]
    comparison: dict[str, Any] | None = None


class ResultsResponse(BaseModel):
    dataset_id: str
    analysis_id: str
    model: str
    threshold_used: float
    n_rows: int
    n_anomalies: int
    score_summary: dict[str, float]
    metrics: dict[str, Any] | None
    results: list[dict[str, Any]]


class AnalyzeJsonRequest(BaseModel):
    config: AnalysisConfig = Field(default_factory=AnalysisConfig)
    transactions: list[dict[str, Any]]


class AnalyzeJsonResponse(BaseModel):
    analyses: list[dict[str, Any]]
    comparison: dict[str, Any] | None = None
