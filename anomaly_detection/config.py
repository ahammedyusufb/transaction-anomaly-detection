from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


ModelChoice = Literal["isolation_forest", "oneclass_svm", "both"]


class AnalysisConfig(BaseModel):
    model: ModelChoice = "isolation_forest"

    # Classification control
    anomaly_fraction: float = Field(
        0.01,
        gt=0.0,
        lt=0.5,
        description="If threshold is not provided, flag the top anomaly_fraction by score.",
    )
    threshold: float | None = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Explicit anomaly score threshold in [0,1]. Overrides anomaly_fraction.",
    )

    # Reproducibility
    random_state: int = 42

    # Isolation Forest
    iforest_n_estimators: int = Field(300, ge=50, le=2000)
    iforest_max_samples: int | Literal["auto"] = "auto"

    # One-Class SVM (secondary). nu is an upper bound on anomalies.
    ocsvm_nu: float | None = Field(None, gt=0.0, lt=1.0)
    ocsvm_kernel: Literal["rbf", "linear"] = "rbf"
    ocsvm_gamma: float | Literal["scale", "auto"] = "scale"

    # Evaluation
    label_column: str | None = Field(
        None,
        description="Optional label column name. If not set, common label column names are auto-detected.",
    )

    # Output controls
    max_anomalies_returned: int = Field(500, ge=10, le=5000)
