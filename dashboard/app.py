from __future__ import annotations

import io
import os

import pandas as pd
import plotly.express as px
import requests
import streamlit as st


DEFAULT_API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
DEFAULT_TIMEOUT_SECONDS = float(os.getenv("API_TIMEOUT_SECONDS", "600"))

st.set_page_config(page_title="Transaction Anomaly Detection", layout="wide")
st.title("Transaction Anomaly Detection (Unsupervised)")


def api_post(url: str, **kwargs):
    r = requests.post(url, timeout=DEFAULT_TIMEOUT_SECONDS, **kwargs)
    if r.status_code >= 400:
        raise RuntimeError(f"API error {r.status_code}: {r.text}")
    return r


def api_get(url: str, **kwargs):
    r = requests.get(url, timeout=DEFAULT_TIMEOUT_SECONDS, **kwargs)
    if r.status_code >= 400:
        raise RuntimeError(f"API error {r.status_code}: {r.text}")
    return r


with st.sidebar:
    st.header("Connection")
    api_base = st.text_input("API base URL", value=DEFAULT_API_BASE)

    st.header("Analysis settings")
    model_choice = st.selectbox(
        "Model",
        ["Isolation Forest", "One-Class SVM", "Both (compare)"],
        index=0,
    )

    anomaly_fraction = st.slider(
        "Anomaly fraction (used if no explicit threshold)",
        min_value=0.001,
        max_value=0.2,
        value=0.01,
        step=0.001,
    )

    use_threshold = st.checkbox("Use explicit score threshold", value=False)
    threshold = st.number_input(
        "Threshold (0–1)",
        min_value=0.0,
        max_value=1.0,
        value=0.98,
        step=0.01,
        disabled=not use_threshold,
    )

    label_column = st.text_input("Label column (optional)", value="")


st.header("1) Upload CSV")
uploaded = st.file_uploader(
    "Upload a transaction CSV with columns like transaction_id, user_id (optional), amount, timestamp, location",
    type=["csv"],
)

if "dataset_id" not in st.session_state:
    st.session_state.dataset_id = None
if "analyses" not in st.session_state:
    st.session_state.analyses = []

col1, col2 = st.columns([1, 2])

with col1:
    if uploaded and st.button("Upload to API", type="primary"):
        try:
            r = api_post(
                f"{api_base}/upload",
                files={"file": (uploaded.name, uploaded.getvalue(), "text/csv")},
            )
            payload = r.json()
            st.session_state.dataset_id = payload["dataset_id"]
            st.success(f"Uploaded dataset_id={payload['dataset_id']} ({payload['row_count']} rows)")
        except Exception as e:
            st.error(str(e))

with col2:
    st.write("Dataset:", st.session_state.dataset_id or "(none)")


st.header("2) Run analysis")

def to_api_model(choice: str) -> str:
    return {
        "Isolation Forest": "isolation_forest",
        "One-Class SVM": "oneclass_svm",
        "Both (compare)": "both",
    }[choice]


if st.session_state.dataset_id:
    if st.button("Run", type="primary"):
        cfg = {
            "model": to_api_model(model_choice),
            "anomaly_fraction": anomaly_fraction,
            "threshold": threshold if use_threshold else None,
            "label_column": label_column.strip() or None,
        }

        status = st.status("Running analysis…", state="running", expanded=False)
        try:
            r = api_post(f"{api_base}/analyze/{st.session_state.dataset_id}", json=cfg)
            payload = r.json()
            st.session_state.analyses = payload.get("analyses", [])
            status.update(label="Analysis complete", state="complete", expanded=False)
            if payload.get("comparison"):
                st.info(payload["comparison"])
        except Exception as e:
            status.update(label="Analysis failed", state="error", expanded=True)
            st.error(str(e))
else:
    st.info("Upload a dataset first.")


st.header("3) Results")
if st.session_state.analyses:
    analysis_labels = [f"{a['model']}  ({a['analysis_id']})" for a in st.session_state.analyses]
    selected = st.selectbox("Select analysis", analysis_labels, index=0)
    selected_analysis = st.session_state.analyses[analysis_labels.index(selected)]

    dataset_id = st.session_state.dataset_id
    analysis_id = selected_analysis["analysis_id"]

    try:
        # Fetch full CSV for visualizations (10k rows is fine)
        r = api_get(f"{api_base}/results/{dataset_id}/{analysis_id}", params={"format": "csv"})
        df = pd.read_csv(io.StringIO(r.text))

        if "is_anomaly" in df.columns:
            # Robustly coerce string/bool representations to bool
            if df["is_anomaly"].dtype != bool:
                df["is_anomaly"] = (
                    df["is_anomaly"]
                    .astype(str)
                    .str.strip()
                    .str.lower()
                    .isin(["true", "1", "yes", "y", "t"])
                )

        n_rows = int(selected_analysis.get("n_rows", len(df)))
        n_anoms = int(selected_analysis.get("n_anomalies", int(df["is_anomaly"].sum())))
        st.subheader("Summary")
        st.write(
            {
                "model": selected_analysis.get("model"),
                "threshold_used": selected_analysis.get("threshold_used"),
                "n_rows": n_rows,
                "n_anomalies": n_anoms,
                "score_summary": selected_analysis.get("score_summary"),
            }
        )

        if selected_analysis.get("metrics"):
            st.subheader("Labeled evaluation")
            st.json(selected_analysis["metrics"])

        st.subheader("Fraud vs legit")
        flagged = int(df["is_anomaly"].sum()) if "is_anomaly" in df.columns else int(selected_analysis.get("n_anomalies", 0))
        total = int(len(df))
        pie_df = pd.DataFrame(
            {
                "category": ["Flagged (potential fraud)", "Not flagged (likely legit)"],
                "count": [flagged, max(0, total - flagged)],
            }
        )
        st.plotly_chart(px.pie(pie_df, names="category", values="count"), use_container_width=True)

        st.subheader("Flagged transactions")
        anoms = df[df["is_anomaly"] == True].sort_values("anomaly_score", ascending=False)  # noqa: E712
        st.dataframe(
            anoms.head(200)[
                [
                    "transaction_id",
                    "user_id",
                    "amount",
                    "timestamp",
                    "location",
                    "anomaly_score",
                    "reasons",
                ]
            ],
            use_container_width=True,
        )

        st.subheader("Visualizations")
        v1, v2 = st.columns(2)

        with v1:
            st.caption("Amount distribution")
            fig = px.histogram(df, x="amount", color="is_anomaly", nbins=50)
            st.plotly_chart(fig, use_container_width=True)

            st.caption("Anomaly score distribution")
            fig2 = px.histogram(df, x="anomaly_score", color="is_anomaly", nbins=50)
            st.plotly_chart(fig2, use_container_width=True)

        with v2:
            st.caption("Anomaly clusters (PCA projection)")
            fig3 = px.scatter(
                df,
                x="pca1",
                y="pca2",
                color="is_anomaly",
                hover_data=["transaction_id", "user_id", "amount", "anomaly_score"],
            )
            st.plotly_chart(fig3, use_container_width=True)

            st.caption("Time patterns by hour")
            # timestamp is ISO string; parse hour quickly
            ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
            by_hour = pd.DataFrame({"hour": ts.dt.hour, "is_anomaly": df["is_anomaly"]})
            counts = by_hour.groupby("hour").size().rename("count").reset_index()
            anom_counts = by_hour[by_hour["is_anomaly"] == True].groupby("hour").size().rename("anomalies").reset_index()  # noqa: E712
            merged = counts.merge(anom_counts, on="hour", how="left").fillna(0)
            fig4 = px.bar(merged, x="hour", y=["count", "anomalies"], barmode="group")
            st.plotly_chart(fig4, use_container_width=True)

        st.subheader("User-based anomaly tracking")
        user_counts = (
            anoms.groupby("user_id")
            .size()
            .rename("anomaly_count")
            .sort_values(ascending=False)
            .head(25)
            .reset_index()
        )
        st.dataframe(user_counts, use_container_width=True)

        st.download_button(
            "Download full results CSV",
            data=r.text,
            file_name=f"results_{dataset_id}_{analysis_id}.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error(str(e))
else:
    st.info("Run an analysis to see results.")
