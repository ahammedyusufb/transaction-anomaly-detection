# Transaction Anomaly Detection System — Full Guide (Docs + Dashboard Manual + Q&A)

This document is the “everything” guide for the project: how it works, why each choice was made, what the dashboard controls mean, how to interpret outputs, and a large set of questions (and answers) you can expect in demos/interviews.

---

## Table of Contents
1. Problem statement & goals
2. System overview & architecture
3. How to run (Docker) + configuration
4. Data inputs: required columns, optional columns, and column aliasing
5. Preprocessing: exact rules
6. Feature engineering: exact features and intuition
7. Modeling: Isolation Forest + One‑Class SVM (scoring, thresholds)
8. Explainability: “reasons” generation
9. Outputs: result columns + summary details (how to interpret)
10. API reference: endpoints + examples
11. Dashboard manual: what each option does + what each chart/table means
12. Performance/scalability notes (10k+ transactions)
13. Troubleshooting (common errors & fixes)
14. Limitations
15. Future improvements (bonus features)
16. Interview / demo Q&A (high coverage)

---

## 1) Problem statement & goals

**Problem**: Given structured financial transactions (CSV or API JSON), identify anomalous or potentially fraudulent transactions **without requiring labels** (unsupervised).

**Primary goals**:
- Robust ingestion and preprocessing of messy tabular data
- Feature engineering that captures **per-user behavior** and **time patterns**
- Unsupervised scoring with at least two models
- Interpretable results (“why was this flagged?”)
- A functional API + dashboard for analysis

**Non-goals** (what this is not):
- A production fraud decision engine that automatically blocks transactions
- A supervised fraud classifier tuned to a specific institution’s fraud patterns

---

## 2) System overview & architecture

### Components
- **Core package**: `anomaly_detection/`
  - Preprocessing, feature engineering, model training/scoring, explainability
- **Backend API**: `api/` (FastAPI)
  - Upload CSV → create dataset ID
  - Trigger analysis on dataset → produce `analysis_id`
  - Retrieve results (JSON/CSV)
- **Dashboard**: `dashboard/` (Streamlit)
  - Upload file, run analysis, view results + charts
- **Storage**: `data/` on disk (bind-mounted in Docker)
  - Raw uploaded CSVs + analysis artifacts (results + metadata)

### End-to-end data flow
1. User uploads CSV (dashboard or `/upload` API)
2. API stores raw dataset under `data/datasets/<dataset_id>/raw.csv`
3. User triggers analysis (`/analyze/<dataset_id>`)
4. Pipeline:
   - preprocess → build features → scale → fit detector → score → threshold
   - create explanations (“reasons”)
   - compute metrics if label column exists
   - compute PCA embedding for visualization
5. API writes:
   - `results.csv` (full scored table)
   - `summary.json` (quick stats)
   - `metrics.json` (if labels)
   - `model.joblib` (bundle)
6. Dashboard fetches results and renders tables/charts.

---

## 3) How to run (Docker) + configuration

### Quickstart
```bash
./start.sh
```
The script auto-selects free host ports if `8000` or `8501` are taken.

### Common environment overrides
- **Port conflicts**:
  ```bash
  API_HOST_PORT=8001 DASH_HOST_PORT=8502 ./start.sh
  ```
- **Large dataset / long analyses (dashboard HTTP timeout)**:
  ```bash
  API_TIMEOUT_SECONDS=1800 ./start.sh
  ```

### Where data is stored
By default, the project writes to `./data/` on the host.

In Docker:
- API container uses `DATA_DIR=/app/data`
- Compose mounts `./data:/app/data`

So your uploads and analyses persist across restarts.

---

## 4) Data inputs: required columns, optional columns, and column aliasing

### Required (minimum)
Your dataset must include:
- **`amount`** (numeric)
- **`timestamp`** (parseable datetime string)

### Optional (strongly recommended)
- **`user_id`** (string / identifier)
- **`transaction_id`** (string / unique identifier)
- **`location`** (string, optional)

If **`user_id` is missing**, the pipeline creates a synthetic `user_id="global"` and will treat all rows as one “user”. This makes per-user behavior features less informative, but still allows anomaly scoring.

### Labels (optional)
If your CSV contains a label column, the system will compute **Precision / Recall / F1** for the anomaly classification.

Auto-detected label column names include:
- `label`, `is_fraud`, `fraud`, `class`, `target`, `y`, `anomaly`, `is_anomaly`

You can also manually specify a label column in the dashboard or via API config.

### Column normalization
All column names are normalized:
- trimmed
- lowercased
- non-alphanumeric characters become `_`

Example: `Trans Date/Time` → `trans_date_time`.

### Column alias mapping (synonyms)
Preprocessing maps many common dataset column names onto canonical names.

| Canonical | Common synonyms recognized |
|---|---|
| `transaction_id` | `transaction_id`, `txn_id`, `tx_id`, `id`, `trans_num`, `trans_id` |
| `user_id` | `user_id`, `customer_id`, `account_id`, `cc_num` |
| `amount` | `amount`, `transaction_amount`, `amt`, `value`, `total` |
| `timestamp` | `timestamp`, `datetime`, `trans_date_trans_time`, `transaction_datetime`, `created_at`, `date` |
| `location` | `location`, `merchant_location`, `city`, `state`, `country`, `region` |

**Note**: If your dataset uses a non-datetime “time since start” column (like Kaggle `creditcard.csv` `Time` in seconds), you must convert it to a real datetime string column before analysis.

---

## 5) Preprocessing: exact rules

Preprocessing is implemented in `anomaly_detection/data.py`.

### Steps performed
1. **Clone dataframe** (no in-place mutation of input)
2. **Normalize column names** and apply alias mapping to canonical columns
3. **Ensure `user_id` exists**
   - If missing, create `user_id="global"`
4. **Validate required columns**: `amount`, `timestamp`
5. **Detect label column** (if any)
6. **Type normalization**
   - `timestamp` → `datetime64[ns, UTC]` (invalid parses become `NaT`)
   - `amount` → numeric (invalid parses become `NaN`)
7. **Missing values**
   - Blank `user_id` treated as missing
   - Missing `amount` imputed with **median** (if possible)
   - Rows missing `timestamp` or `user_id` are dropped
8. **IDs**
   - If `transaction_id` missing, create it as sequential strings
   - Coerce ids to strings
9. **Duplicates**
   - Drop duplicates by `transaction_id` (keep first)
   - Also drop full-row duplicates
10. **Location**
    - If missing, set to `"unknown"`
    - Empty/none/null strings become `"unknown"`
11. **Sort**
    - Sort by `user_id`, `timestamp`, `transaction_id` to stabilize time-based features

### Why these choices?
- Median-imputing amount keeps dataset size stable and avoids bias from dropping many rows.
- Dropping rows without timestamps avoids making invalid time-derived features.
- Sorting ensures “previous transaction” features behave deterministically.

---

## 6) Feature engineering: exact features and intuition

Feature building is implemented in `anomaly_detection/features.py`.

### Guiding idea
Fraud/anomalies often show up as:
- **amount deviations** from a user’s typical spend
- **timing anomalies** (unusual hour/day)
- **velocity/burst anomalies** (rapid repeats)
- **location anomalies** (unusual location for the user)
- **extreme values** in other numeric signals (e.g., anonymized PCA components)

### Passthrough numeric columns (important)
If your input dataset already contains numeric columns (e.g., `v1..v28`, `lat`, `long`, etc.), they are automatically included as model inputs **in addition** to the engineered features.

This is critical for anonymized datasets where the main signal is in those components.

### Engineered feature groups

#### A) Time features (per transaction)
- `hour`, `day_of_week`, `is_weekend`
- Cyclic encodings:
  - `hour_sin`, `hour_cos` using $2\pi \cdot \text{hour}/24$
  - `dow_sin`, `dow_cos` using $2\pi \cdot \text{dow}/7$

#### B) Amount features
- `amount_abs` (absolute value)
- `amount_log1p = log(1 + amount_abs)`
- `amount_is_negative` (1 if amount < 0)

#### C) Per-user behavior baselines
For each `user_id`:
- `user_txn_count_total`
- `user_amount_mean`
- `user_amount_median`
- `user_amount_std`
- Robust dispersion using MAD:
  - $\text{MAD} = \text{median}(|x_i - \text{median}(x)|)$
  - Robust scale $\approx 1.4826 \cdot \text{MAD}$
  - `amount_robust_z = (amount - user_amount_median) / (1.4826 * user_amount_mad)`
  - clipped to [-20, 20]

Deviation features:
- `amount_ratio_user_mean = amount_abs / |user_amount_mean|` (clipped to [0, 50])

#### D) User frequency
- `user_active_days` = unique dates observed
- `user_txn_per_day = user_txn_count_total / user_active_days`

#### E) User time pattern probabilities
These capture “does this user usually transact at this hour/day?”
- `user_hour_prob = count(user, hour) / total(user)`
- `user_dow_prob = count(user, dow) / total(user)`

#### F) Location features
- `user_location_prob = count(user, location) / total(user)`
- `location_global_prob = count(location) / total(rows)`

#### G) Burstiness / velocity
- `delta_prev_minutes` = minutes since the previous transaction for the same user
  - missing values filled with global median delta
- `user_delta_median` = median delta per user
- `delta_ratio_user = delta_prev_minutes / user_delta_median`
- `delta_prev_minutes_log1p = log(1 + max(delta_prev_minutes, 0))`

### Scaling
All features are fed into `StandardScaler` before modeling:
- zero mean, unit variance

---

## 7) Modeling: Isolation Forest + One‑Class SVM

Modeling is implemented in:
- `anomaly_detection/models.py`
- `anomaly_detection/pipeline.py`

### Model 1 (primary): Isolation Forest
**Why**: Fast, strong baseline for tabular anomaly detection, scales well to large datasets.

Scoring:
- `IsolationForest.score_samples(X)` returns higher for normal points
- We invert it so **higher = more anomalous**:
  - `raw_score = -score_samples(X)`

Key configurable parameters (API config):
- `iforest_n_estimators` (default 300)
- `iforest_max_samples` (`auto` by default)

### Model 2 (secondary): One‑Class SVM
**Why**: Different inductive bias; can catch different anomaly shapes.

Backends:
- Uses `SGDOneClassSVM` (linear, scalable) when available and dataset is large
- Otherwise uses classic `OneClassSVM` (kernelized)

Scoring:
- `decision_function(X)` higher for normal
- Invert so **higher = more anomalous**:
  - `raw_score = -decision_function(X)`

Key configurable parameters:
- `ocsvm_nu` (if not set, uses `anomaly_fraction`)
- `ocsvm_kernel` (`rbf` or `linear`)
- `ocsvm_gamma`

### Score normalization (0–1)
Raw anomaly scores are min-max normalized per run:
- `score_0_1 = (raw - min(raw)) / (max(raw) - min(raw))`

**Interpretation**:
- Scores are comparable **within the same run**
- Scores are not guaranteed comparable across runs (different models/datasets)

### Thresholding (classification)
Two ways to classify anomalies:
1. **Explicit threshold** (`threshold` in [0,1])
   - Flag if `anomaly_score >= threshold`
2. **Top-fraction threshold** (`anomaly_fraction`)
   - Choose threshold as quantile:
     - `threshold_used = quantile(scores, 1 - anomaly_fraction)`

Example:
- `anomaly_fraction = 0.01` means “flag the top 1% most anomalous scores”.

### Running both models
If config `model="both"`, the API runs both models and returns a basic comparison:
- If labels exist: choose best by F1
- If unlabeled: report overlap of top anomalies (Jaccard)

---

## 8) Explainability: “reasons” generation

Explainability is implemented in `anomaly_detection/explain.py`.

A transaction is assigned reasons **only if it is flagged** (is_anomaly=True). Reasons are a semicolon-separated string.

### Heuristic reasons (human-friendly)
A flagged transaction can include:
- **High amount vs user baseline**
  - if `amount_ratio_user_mean >= 3` or `amount_robust_z >= 3`
- **Abnormal transaction hour**
  - if `user_hour_prob <= 0.05` and user has enough history
- **Abnormal day-of-week**
  - if `user_dow_prob <= 0.05` and user has enough history
- **Rapid repeat transaction**
  - if `delta_ratio_user <= 0.2` (much faster than normal)
- **Unusual location**
  - if location is known and `user_location_prob <= 0.1`

### Generic fallback (for anonymized numeric features)
If none of the human heuristics fire, the system adds:
- `Extreme feature deviations: <feature>(|z|=...), <feature>(|z|=...), ...`

This is computed from standardized feature values (after scaling), and is especially useful for datasets like `V1..V28` where anomalies are not easily “amount/time/location” explainable.

---

## 9) Outputs: result columns + summary details

### Result table columns (what you see in the dashboard)
The main output is a per-transaction table with (at minimum):
- `transaction_id`
- `user_id`
- `amount`
- `timestamp` (ISO string, UTC)
- `location`
- `anomaly_score` (0–1; higher = more anomalous)
- `is_anomaly` (boolean)
- `model` (`isolation_forest` or `oneclass_svm`)
- `reasons` (string)

And additional columns for interpretability/visualization:
- `pca1`, `pca2` (2D PCA projection for scatter plot)
- Key engineered signals:
  - `amount_ratio_user_mean`, `amount_robust_z`
  - `user_txn_per_day`
  - `user_hour_prob`, `user_dow_prob`, `user_location_prob`
  - `delta_prev_minutes`, `delta_ratio_user`

### Summary details (what “Summary” means in the dashboard)
The summary section shows:
- `model`: which detector produced the results
- `threshold_used`: the final threshold that was applied
- `n_rows`: total rows scored
- `n_anomalies`: number of flagged rows
- `score_summary`: statistics over `anomaly_score`:
  - `min`, `mean`, `p50`, `p90`, `p95`, `p99`, `max`

**How to interpret `score_summary`**:
- If `p99` is close to `max`, anomalies are not sharply separated (harder problem).
- If `p95` is much lower than `max`, anomalies form a clear tail.
- Use it to pick a sensible threshold:
  - Example: if `p99=0.82` and `max=1.0`, setting threshold ~0.90 will flag less than 1%.

### Labeled evaluation details
If a label column exists, you’ll see:
- `precision`: fraction of flagged anomalies that are truly fraud (label=1)
- `recall`: fraction of true fraud caught by flagging
- `f1`: harmonic mean of precision and recall
- confusion matrix: `tp`, `fp`, `tn`, `fn`

Important: In unsupervised settings, you typically optimize for **high recall** (don’t miss fraud) and manage analyst workload with threshold/fraction.

---

## 10) API reference: endpoints + examples

Base URL: `http://localhost:<API_HOST_PORT>` (commonly 8000 or auto-selected)

### `GET /health`
Returns `{ "status": "ok" }`.

### `POST /upload` (CSV)
Upload a CSV file.

Example (curl):
```bash
curl -F "file=@transactions.csv" http://localhost:8000/upload
```
Response includes `dataset_id`.

### `POST /analyze/{dataset_id}`
Triggers analysis.

Body is an `AnalysisConfig` object.
Example:
```json
{
  "model": "isolation_forest",
  "anomaly_fraction": 0.01,
  "threshold": null,
  "label_column": "is_fraud"
}
```

If `model="both"`, response includes both analyses plus a comparison.

### `GET /results/{dataset_id}/{analysis_id}`
Query params:
- `format`: `json` (default) or `csv`
- `only_anomalies`: default `true`
- `limit`: default `200`

Examples:
- Download full CSV:
  ```bash
  curl -L "http://localhost:8000/results/<dataset>/<analysis>?format=csv" -o results.csv
  ```
- Get top anomalies JSON:
  ```bash
  curl "http://localhost:8000/results/<dataset>/<analysis>?only_anomalies=true&limit=200"
  ```

### `POST /analyze-json`
Analyze a list of transaction dicts directly (no file storage). Useful for integration and “near-real-time” scoring.

---

## 11) Dashboard manual (what each option does)

Dashboard file: `dashboard/app.py`

### 11.1 Sidebar: Connection
- **API base URL**
  - Where the dashboard sends requests.
  - If running via Docker Compose, it usually auto-fills with `http://api:8000` (internal Docker network).
  - If you run the dashboard outside Docker, you’ll usually set this to `http://localhost:<API_HOST_PORT>`.

### 11.2 Sidebar: Analysis settings
- **Model**
  - *Isolation Forest*: faster and recommended as default.
  - *One‑Class SVM*: alternative detector, sometimes catches different patterns.
  - *Both (compare)*: runs both and provides a lightweight comparison.

- **Anomaly fraction**
  - Used only when you are **not** using an explicit threshold.
  - Meaning: “flag the top X% most anomalous transactions”.
  - Example: 0.01 = top 1%.

- **Use explicit score threshold**
  - If enabled, the slider value below becomes the cutoff.
  - Flag if `anomaly_score >= threshold`.

- **Threshold (0–1)**
  - Controls strictness directly.
  - Higher threshold → fewer flags.

- **Label column (optional)**
  - If your CSV has labels but not under a recognized name, specify it here.
  - Enables precision/recall/F1.

### 11.3 Upload section
- **Upload CSV**
  - Select a CSV file locally.
  - The dashboard uploads it to the API and stores a `dataset_id`.

### 11.4 Run analysis section
- **Run**
  - Triggers `/analyze/<dataset_id>`.
  - Shows a “Running analysis…” status pill while processing.
  - On success, analysis IDs are stored and shown in Results.

### 11.5 Results section
- **Select analysis**
  - If you ran multiple models or multiple runs, select which analysis to view.

- **Summary**
  - `threshold_used`, `n_rows`, `n_anomalies`, `score_summary`.

- **Labeled evaluation** (only if labels exist)
  - JSON metrics: precision/recall/F1 and confusion matrix.

- **Fraud vs legit** (pie chart)
  - Flagged (potential fraud) vs not flagged.
  - This is a workload/volume view, not “true fraud rate” unless you have labels.

- **Flagged transactions**
  - A ranked table (highest anomaly scores first) with the “reasons” text.

- **Visualizations**
  - Amount distribution histogram (colored by flagged/not)
  - Anomaly score distribution histogram
  - PCA scatter (“anomaly clusters”)
  - Hour-of-day bar chart (count vs anomaly count)

- **User-based anomaly tracking**
  - Counts anomalies by `user_id` and shows top 25 users.
  - Useful for triage: “which users are most suspicious overall?”

- **Download full results CSV**
  - Exports the full scored table.

---

## 12) Performance/scalability notes (10k+ transactions)

This project is designed to handle **10k+ rows** comfortably.

Key notes:
- Isolation Forest is the recommended default for large datasets.
- One‑Class SVM with RBF kernels can be expensive on very large `n`.
  - The implementation uses a scalable linear SGD backend when available.
- Feature engineering uses groupby operations; performance is primarily driven by:
  - number of rows
  - number of users
  - number of unique locations

Practical tips:
- For very large datasets (hundreds of thousands of rows), start with:
  - `model=isolation_forest`
  - `anomaly_fraction` between 0.002 and 0.02

---

## 13) Troubleshooting (common errors & fixes)

### “Missing required columns: timestamp”
Cause: Your dataset uses a different column name or your time column is not parseable.

Fixes:
- Ensure you have a datetime column. For example, rename `trans_date_trans_time` to `timestamp`.
- Ensure it’s parseable (ISO format recommended like `2026-04-30T10:12:00Z`).

### “Missing required columns: user_id”
This is no longer required. If missing, `user_id` becomes `global`.

For card datasets with `cc_num`, it is automatically used as `user_id`.

### Port error: “Bind for 0.0.0.0:8000 failed: port is already allocated”
Cause: Something else on your machine uses port 8000.

Fix:
```bash
API_HOST_PORT=8001 ./start.sh
```

### Dashboard says API errors
Cause: dashboard pointing to wrong API base.

Fix:
- In the dashboard sidebar, set “API base URL” to the correct host URL.

### Big CSV uploads / long runs time out
Fix:
```bash
API_TIMEOUT_SECONDS=1800 ./start.sh
```

### Exit code 130 after running `./start.sh`
This usually means you pressed Ctrl+C to stop Docker Compose.

---

## 14) Limitations
- Unsupervised methods can flag legitimate rare behavior.
- Cold-start users (new users with few transactions) have weaker per-user baselines.
- Location is treated as categorical frequency; true geospatial distance modeling is not included.
- Min-max normalized anomaly scores are relative per-run; not a global “fraud probability”.

---

## 15) Future improvements (bonus features)
- Streaming simulation + incremental scoring endpoint
- Database integration (PostgreSQL/MongoDB) for ingest and history
- Alerting pipeline (email/webhook) for flagged transactions
- Analyst feedback loop to tune thresholds and train supervised models
- Advanced explainability (e.g., SHAP approximations)

---

## 16) Interview / demo Q&A (high coverage)

Below are the kinds of questions you can expect (and strong answers). Customize them to your audience.

### A) Product/Problem questions
**Q: What problem does this solve?**
- It detects suspicious transactions when labels are missing or unreliable.
- It ranks transactions by risk and provides reasons for triage.

**Q: Why unsupervised instead of supervised?**
- Fraud labels can be delayed, incomplete, or biased.
- Unsupervised detection provides immediate value and can bootstrap labeling.

**Q: What does “anomaly” mean here?**
- A transaction that deviates from peer behavior and/or the user’s historical behavior in engineered feature space.

### B) Data & preprocessing questions
**Q: What are the minimum required fields?**
- A numeric amount and a parseable timestamp.

**Q: How do you handle missing values?**
- Median imputation for missing amounts.
- Drop rows missing timestamp or user identifier (since those are hard to impute correctly).

**Q: How do you handle duplicates?**
- De-dup by transaction_id when present; then de-dup full rows.

**Q: How do you handle different column names?**
- Canonical mapping: common synonyms are renamed to standard names (amount/timestamp/user_id/etc.).

### C) Feature engineering questions
**Q: What features capture “deviation from user’s normal behavior”?**
- Robust z-score vs user median using MAD.
- Ratio of amount vs user mean.

**Q: What features capture frequency/velocity?**
- Transactions/day observed per user.
- Time since previous transaction (minutes) and ratio to user median delta.

**Q: Why use MAD-based robust z-scores?**
- It’s robust to outliers and skewed spending distributions.

**Q: How do you handle new users with little history?**
- Features fall back to global medians/probabilities; explanations may be generic.

### D) Modeling questions
**Q: Why Isolation Forest as the primary model?**
- Strong unsupervised baseline for tabular data.
- Scales better than kernel SVM on large N.

**Q: Why include One‑Class SVM at all?**
- Different geometry assumptions; can detect boundary anomalies IF may miss.
- Provides comparison and sanity checking.

**Q: Why StandardScaler?**
- Many models are sensitive to feature scale; scaling makes features comparable.

**Q: Why are anomaly scores normalized to 0–1?**
- Makes thresholding and dashboard interpretation consistent.
- Downside: scores are per-run relative.

### E) Threshold / operational questions
**Q: What’s the difference between `anomaly_fraction` and `threshold`?**
- `anomaly_fraction`: pick a cutoff so top X% are flagged.
- `threshold`: fixed cutoff in score space.

**Q: How do you pick a threshold in practice?**
- Use anomaly_fraction to align to analyst capacity.
- If labels exist, tune threshold/fraction to maximize F1 or meet a recall target.

**Q: What happens if I set anomaly_fraction too high?**
- You’ll flag too many transactions → analyst overload.

### F) Evaluation questions
**Q: How do you evaluate without labels?**
- Inspect score distribution and top anomalies.
- Look for coherent reasons (amount/time/location/burst).
- Compare model overlap when running both.

**Q: What do precision/recall mean in this context?**
- Precision = how many flagged are truly fraud.
- Recall = how many true fraud are caught.
- In fraud, high recall is often prioritized.

### G) Explainability questions
**Q: How do you explain anomalies?**
- Human heuristics (amount/time/location/burst) generate reasons.
- Generic fallback uses top standardized feature deviations.

**Q: Is this “model explainability” like SHAP?**
- Not yet. This is a pragmatic hybrid: domain heuristics + feature deviation highlights.
- SHAP-like methods are a future improvement.

### H) System/API/UI questions
**Q: What endpoints exist?**
- Upload, analyze, get results (JSON/CSV), analyze-json.

**Q: How does the dashboard interact with the API?**
- It uploads CSV to `/upload`, then calls `/analyze/<dataset_id>`, then reads `/results/...`.

**Q: How do you store results?**
- Filesystem storage under `data/datasets/<dataset_id>/analyses/<analysis_id>/`.

### I) Scalability questions
**Q: Can it handle 10k+ transactions?**
- Yes; Isolation Forest is the default and fast.
- One‑Class SVM may be slower on very large datasets.

**Q: What are the bottlenecks?**
- Feature engineering groupbys and large CSV I/O.
- Kernel SVM on large N.

### J) Security/compliance questions
**Q: What about PII?**
- Raw CSVs are stored on disk in `data/`. In real deployments, you’d add access controls, encryption at rest, and strict logging policies.

**Q: Is the system safe to use for automated decisions?**
- Not as-is. It’s designed for analyst triage, not automatic blocking.

---

## Appendix: “What should I say in a demo?” (short script)
- “We ingest a transaction CSV, normalize columns, and engineer per-user + time-based features.”
- “We score anomalies using Isolation Forest (and optionally One-Class SVM) and normalize the scores to 0–1.”
- “We classify anomalies using a configurable threshold or a top-fraction policy.”
- “For each flagged transaction, we produce human-readable reasons (amount/time/burst/location or extreme feature deviations).”
- “The dashboard shows top anomalies, score distributions, PCA clusters, and user-level anomaly tracking.”
