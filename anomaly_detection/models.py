from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM


try:
    # Scalable linear One-Class SVM (available in newer scikit-learn)
    from sklearn.linear_model import SGDOneClassSVM  # type: ignore

    _HAS_SGD_OCSVM = True
except Exception:  # pragma: no cover
    SGDOneClassSVM = None  # type: ignore
    _HAS_SGD_OCSVM = False


class BaseDetector:
    name: str

    def fit(self, X: np.ndarray) -> "BaseDetector":
        raise NotImplementedError

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """Return raw anomaly scores where higher means more anomalous."""
        raise NotImplementedError

    def model_info(self) -> dict:
        return {"detector": self.name}


@dataclass
class IsolationForestDetector(BaseDetector):
    n_estimators: int = 300
    max_samples: int | str = "auto"
    random_state: int = 42

    def __post_init__(self) -> None:
        self.name = "isolation_forest"
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            n_jobs=-1,
            random_state=self.random_state,
            contamination="auto",
        )

    def fit(self, X: np.ndarray) -> "IsolationForestDetector":
        self.model.fit(X)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        # IsolationForest: higher score_samples => more normal; invert.
        return -self.model.score_samples(X)


@dataclass
class OneClassSVMDetector(BaseDetector):
    nu: float = 0.05
    kernel: str = "rbf"
    gamma: float | str = "scale"
    random_state: int = 42
    prefer_sgd: bool = True

    def __post_init__(self) -> None:
        self.name = "oneclass_svm"
        self.backend = "libsvm"
        self.model = None

    def fit(self, X: np.ndarray) -> "OneClassSVMDetector":
        n_samples = X.shape[0]

        if self.prefer_sgd and _HAS_SGD_OCSVM and n_samples >= 5000:
            # Linear One-Class SVM trained with SGD (scales to larger n)
            self.backend = "sgd"
            self.model = SGDOneClassSVM(
                nu=self.nu,
                shuffle=True,
                random_state=self.random_state,
                max_iter=2000,
                tol=1e-3,
            )
        else:
            self.backend = "libsvm"
            self.model = OneClassSVM(
                nu=self.nu,
                kernel=self.kernel,
                gamma=self.gamma,
            )

        self.model.fit(X)
        return self

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        # decision_function > 0 => inlier; invert so higher means more anomalous.
        return -self.model.decision_function(X)

    def model_info(self) -> dict:
        return {"detector": self.name, "backend": self.backend, "kernel": self.kernel}
