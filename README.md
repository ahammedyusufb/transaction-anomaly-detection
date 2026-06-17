# Transaction Anomaly & Fraud Detection Engine

An enterprise-grade, unsupervised machine learning platform for identifying anomalous and potentially fraudulent financial transactions from structured data. The engine fuses localized behavioral profiling, cyclical time encoding, robust statistical metrics, and high-performance anomaly models to surface risk vectors and produce granular, human-readable explanations—without any dependency on historical fraud labels.

> **Note:** This is an internship project developed for learning and demonstration purposes.

---

## Table of Contents

1. [Overview](#overview)
2. [Key Capabilities](#key-capabilities)
3. [System Architecture](#system-architecture)
4. [Technology Stack](#technology-stack)
5. [Quickstart](#quickstart)
6. [Configuration & Environment Overrides](#configuration--environment-overrides)
7. [Repository Structure](#repository-structure)
8. [Schema Ingestion & Normalization](#schema-ingestion--normalization)
9. [REST API Reference](#rest-api-reference)
10. [Documentation & Extended Reading](#documentation--extended-reading)
11. [License & Acknowledgements](#license--acknowledgements)

---

## Overview

Modern fraud detection faces a fundamental challenge: fraudulent behavior evolves continuously, and labeled fraud data is scarce, expensive, and frequently outdated. This platform addresses the problem through a fully **unsupervised** pipeline that learns the behavioral baseline of each user and isolates transactions that deviate from established patterns.

The solution is delivered as two independently scalable microservices:

* **Analytics API** — A FastAPI service responsible for data ingestion, feature engineering, model inference, and scoring.
* **Operations Dashboard** — A Streamlit client that consumes API responses to visualize score distributions, top-risk records, Jaccard agreement indices, and 2D PCA projections.

Both services are orchestrated through Docker Compose and persist state via bind-mounted volumes, ensuring that datasets, evaluation outputs, PCA projections, and serialized model artifacts survive container restarts.

---

## Key Capabilities

### 1. Multi-Dimensional Behavioral & Temporal Feature Engineering

Detection is performed not on raw transaction values but on a curated feature space that captures individual behavioral deviation.

* **Robust Spending Baselines (MAD-Based Z-Scores).** Classical Z-scores are distorted by extreme outliers. The pipeline computes a **Median Absolute Deviation (MAD)** robust Z-score per user:
  $$Z_{\text{robust}} = \frac{x_i - \mathrm{median}(X)}{1.4826 \times \mathrm{MAD}(X)}$$
  This prevents masking effects and produces stable spending thresholds.

* **Cyclical Temporal Encoding.** Hours (0–23) and weekdays (0–6) are encoded via sine and cosine transformations to eliminate artificial boundary discontinuities:
  $$x_{\sin} = \sin\!\left(\frac{2\pi \cdot t}{T}\right), \quad x_{\cos} = \cos\!\left(\frac{2\pi \cdot t}{T}\right)$$
  Time coordinates are mapped onto a continuous unit circle.

* **Pacing & Velocity Indicators.** Time delta since the previous transaction is compared against each user's historical median delta, exposing burst behavior and card-testing patterns.

* **Localized Context Probabilities.** Per-user empirical probabilities are estimated for recurring hours, weekdays, and merchant locations, enabling detection of anomalous geo-temporal combinations.

### 2. Scalable Hybrid Unsupervised Modeling

Two complementary unsupervised architectures run in parallel to maximize coverage across anomaly shapes.

* **Primary Model — Isolation Forest** (O(N log N) complexity). Exploits the principle that anomalies are easier to isolate near the root of randomized decision trees.
* **Secondary Model — One-Class SVM.** Learns a tight boundary around normal observations in high-dimensional feature space.
* **Dynamic Scaling.** Kernelized OC-SVMs scale poorly on large data. When N ≥ 10,000, the engine automatically substitutes `SGDOneClassSVM`, a linear estimator trained via stochastic gradient descent, ensuring predictable runtime.
* **Cohesive Score Normalization.** Outputs from both models are min-max scaled to a uniform `[0, 1]` range, enabling consistent thresholding and cross-model comparison.

### 3. Two-Layer Explainability Engine

Unsupervised models are commonly perceived as opaque. This platform provides a hybrid explainability layer designed for operational trust.

* **Layer 1 — Domain Heuristics.** Flagged transactions are checked against engineered dimensions to produce human-readable rationales (e.g., *"Unusually high amount vs. user baseline"*, *"Abnormal transaction hour for user"*).
* **Layer 2 — Statistical Feature Deviance.** For anonymized or latent features (such as PCA components V₁ … V₂₈), the engine surfaces the top-k features exhibiting the largest absolute standardized deviance, identifying precisely why the model isolated the observation.

### 4. Decoupled, API-First Architecture

* **Asynchronous Backend.** FastAPI with Uvicorn delivers high-throughput request handling for batch CSV uploads and single-line JSON transaction streams.
* **Independent Front-End.** The Streamlit dashboard communicates exclusively through REST endpoints, allowing each tier to scale as an independent microservice.
* **Persistent State.** Bind-mounted volumes preserve raw CSVs, evaluation metrics, PCA projections, and serialized model objects (`model.joblib`) across container lifecycles.
* **Standardized Contracts.** OpenAPI documentation is auto-generated and exposed through Swagger UI for integration testing and client generation.

---

## System Architecture

```
┌────────────────────────┐         ┌──────────────────────────┐
│   Streamlit Dashboard  │  HTTP   │      FastAPI Service     │
│   (Operations & UX)    │ ──────► │  /upload /analyze /results│
│   Port 8501            │ ◄────── │  /analyze-json           │
└────────────────────────┘         │  Port 8000               │
                                    └────────────┬─────────────┘
                                                 │
                                                 ▼
                                    ┌──────────────────────────┐
                                    │   Engine Pipeline        │
                                    │  ┌────────────────────┐  │
                                    │  │ 1. Schema Ingestion│  │
                                    │  │ 2. Feature Engineer│  │
                                    │  │ 3. Isolation Forest│  │
                                    │  │ 4. One-Class SVM   │  │
                                    │  │ 5. Score Fusion    │  │
                                    │  │ 6. Explainability  │  │
                                    │  └────────────────────┘  │
                                    └────────────┬─────────────┘
                                                 │
                                                 ▼
                                    ┌──────────────────────────┐
                                    │  Persistent Volume       │
                                    │  ./data  (CSVs, models,  │
                                    │  metrics, projections)   │
                                    └──────────────────────────┘
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language & Core Utilities** | Python 3.x, NumPy, Pandas |
| **Machine Learning** | Scikit-Learn — `IsolationForest`, `OneClassSVM`, `SGDOneClassSVM`, `StandardScaler` |
| **API Framework** | FastAPI, Uvicorn, Pydantic |
| **Visualization & Dashboard** | Streamlit, Plotly |
| **Infrastructure** | Docker, Docker Compose, Bash |
| **Persistence** | Bind-mounted volumes, Joblib serialization |

---

## Quickstart

The entire platform—API, dashboard, and shared persistent volume—can be launched with a single command from the project root.

```bash
# Clone the repository
git clone <repository-url>
cd Anomaly-Detection

# Launch all services
./start.sh
```

The launcher automatically resolves port conflicts and provisions the persistent data volume on first run.

### Service Endpoints

| Service | URL | Purpose |
| :--- | :--- | :--- |
| Interactive API Documentation (Swagger UI) | <http://localhost:8000/docs> | Endpoint exploration, schema inspection, request testing |
| Operations Dashboard | <http://localhost:8501> | Visualization, anomaly review, model comparison |

---

## Configuration & Environment Overrides

The launcher honors the following environment variables for advanced deployments:

```bash
# Override default ports when 8000 or 8501 are occupied on the host
API_HOST_PORT=8001 DASH_HOST_PORT=8502 ./start.sh

# Increase the dashboard HTTP timeout for large datasets (e.g., >100k rows)
API_TIMEOUT_SECONDS=1800 ./start.sh
```

For developers running services without Docker, the Python entry points are:

```bash
# API service (from project root)
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload

# Dashboard service (from project root)
streamlit run dashboard/app.py --server.port 8501
```

---

## Repository Structure

```
Anomaly-Detection/
├── anomaly_detection/        Core algorithmic package
│   ├── data.py               Schema-agnostic preprocessing, column aliasing, type coercion, median imputation
│   ├── features.py           Robust MAD Z-scores, cyclical encodings, velocity metrics
│   ├── models.py             Model orchestration, dynamic scaling, score normalization
│   ├── explain.py            Heuristic and statistical explanation generation
│   ├── pipeline.py           End-to-end orchestration of the inference flow
│   ├── evaluation.py         Metric computation and threshold calibration
│   ├── storage.py            Artifact persistence and retrieval
│   └── config.py             Centralized configuration management
├── api/                      FastAPI application
│   └── main.py               REST endpoints for ingestion, analysis, and JSON streaming
├── dashboard/                Streamlit operations console
│   └── app.py                Metric visualization, top-anomaly review, PCA projections
├── data/                     Persistent volume (datasets, models, metrics)
├── sample_data/              Example CSV inputs for smoke testing
├── Dockerfile.api            Container image definition for the API service
├── Dockerfile.dashboard      Container image definition for the dashboard service
├── docker-compose.yml        Multi-service orchestration
├── start.sh                  Cross-platform launcher with port resolution
├── requirements.txt          Python dependency manifest
└── README.md                 This document
```

---

## Schema Ingestion & Normalization

The ingestion layer accepts arbitrary tabular schemas and normalizes common synonyms into canonical pipeline columns.

| Canonical Field | Recognized Synonyms | Required | Description |
| :--- | :--- | :---: | :--- |
| `transaction_id` | `txn_id`, `tx_id`, `id`, `trans_num`, `trans_id` | No | Auto-generated sequentially if omitted |
| `user_id` | `customer_id`, `account_id`, `cc_num` | No | Defaults to `"global"` if missing |
| `amount` | `transaction_amount`, `amt`, `value`, `total` | **Yes** | Numeric value; median-imputed if null |
| `timestamp` | `datetime`, `trans_date_trans_time`, `created_at`, `date` | **Yes** | Normalized to `datetime64[ns, UTC]` |
| `location` | `merchant_location`, `city`, `state`, `country`, `region` | No | Defaults to `"unknown"` if omitted |

Any additional numeric columns present in the source data—including anonymized latent features such as V₁ … V₂₈—are automatically preserved and routed directly into the model input matrix.

---

## REST API Reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/upload` | Multipart upload of a raw CSV dataset. Returns a unique `dataset_id`. |
| `POST` | `/analyze/{dataset_id}` | Triggers the inference pipeline with a configurable JSON payload (model selection, threshold strategy, target labels). Returns an `analysis_id`. |
| `GET` | `/results/{dataset_id}/{analysis_id}` | Retrieves predictions. Supports filters (anomalies only) and output formats (`json`, `csv`). |
| `POST` | `/analyze-json` | Accepts a JSON array of transaction records for real-time scoring without disk persistence. |

Full request/response schemas and interactive testing are available through the Swagger UI at <http://localhost:8000/docs>.

---

## License
This project was developed as part of an internship engagement at IBM.The architecture, modeling approach, and engineering practices reflect professional standards expected in commercial analytics platforms.
Special thanks to the IBM team for mentorship, domain expertise, and the opportunity to design and deliver a production-oriented fraud detection system.
