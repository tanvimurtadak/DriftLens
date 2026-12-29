
import pandas as pd
import plotly.express as px
import requests
import streamlit as st


API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="DriftLens History",
    page_icon="📈",
    layout="wide",
)

st.title("Monitoring History")
st.caption("Explore saved batches and compare feature drift over time.")

st.divider()


# ==========================================
# 1. LOAD HISTORY
# ==========================================

@st.cache_data(ttl=5)
def load_history():

    response = requests.get(
        f"{API_URL}/monitoring/history",
        params={"limit": 500},
        timeout=15,
    )

    response.raise_for_status()

    return response.json()


@st.cache_data(ttl=5)
def load_batches():

    response = requests.get(
        f"{API_URL}/batches",
        timeout=15,
    )

    response.raise_for_status()

    return response.json()


try:

    history_data = load_history()
    batches_data = load_batches()

except requests.RequestException as error:

    st.error(f"Unable to load history: {error}")
    st.stop()


history = history_data["history"]
batches = batches_data["batches"]


# ==========================================
# 2. SUMMARY
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total batches", len(batches))

with col2:
    st.metric("Monitoring runs", len(history))

with col3:
    total_alerts = sum(item["alert_count"] for item in history)
    st.metric("Total recorded alerts", total_alerts)


st.divider()


# ==========================================
# 3. BATCH HISTORY
# ==========================================

st.subheader("Submitted Batches")

if batches:

    batch_df = pd.DataFrame(batches)

    st.dataframe(
        batch_df,
        use_container_width=True,
        hide_index=True,
    )

else:

    st.info("No batches have been submitted yet.")


st.divider()


# ==========================================
# 4. MONITORING HISTORY
# ==========================================

st.subheader("Previous Monitoring Runs")

if history:

    history_df = pd.DataFrame([
        {
            "Monitoring ID": item["monitoring_id"],
            "Batch ID": item["batch_id"],
            "Monitored At": item["monitored_at"],
            "Alert Count": item["alert_count"],
            "Status": item["monitoring_result"]["status"],
        }
        for item in history
    ])

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True,
    )

    # ======================================
    # 5. SELECT A BATCH
    # ======================================

    st.subheader("Inspect a Monitoring Run")

    batch_ids = list(dict.fromkeys(
        item["batch_id"] for item in history
    ))

    selected_batch = st.selectbox(
        "Select a batch",
        batch_ids,
    )

    selected_runs = [
        item for item in history
        if item["batch_id"] == selected_batch
    ]

    for run in selected_runs:

        result = run["monitoring_result"]

        st.markdown(
            f"**Monitoring run:** {run['monitoring_id']}"
        )

        st.write(
            f"Status: {result['status'].replace('_', ' ').title()}"
        )

        feature_rows = []

        for feature, metrics in result["features"].items():

            feature_rows.append({
                "Feature": feature,
                "Type": metrics["feature_type"],
                "PSI": metrics["psi"],
                "Severity": metrics["psi_severity"],
            })

        if feature_rows:

            feature_df = pd.DataFrame(feature_rows)

            st.dataframe(
                feature_df,
                use_container_width=True,
                hide_index=True,
            )

        st.divider()

    # ======================================
    # 6. COMPARE PSI ACROSS BATCHES
    # ======================================

    st.subheader("Compare Feature Drift Across Batches")

    comparison_rows = []

    for item in history:

        result = item["monitoring_result"]

        for feature, metrics in result["features"].items():

            comparison_rows.append({
                "Batch ID": item["batch_id"],
                "Monitored At": item["monitored_at"],
                "Feature": feature,
                "PSI": metrics["psi"],
            })

    comparison_df = pd.DataFrame(comparison_rows)

    if not comparison_df.empty:

        available_features = sorted(
            comparison_df["Feature"].unique()
        )

        selected_features = st.multiselect(
            "Choose features to compare",
            available_features,
            default=available_features[:3],
        )

        if selected_features:

            filtered_df = comparison_df[
                comparison_df["Feature"].isin(selected_features)
            ].copy()

            filtered_df["Monitored At"] = pd.to_datetime(
                filtered_df["Monitored At"],
                utc=True,
            )

            fig = px.line(
                filtered_df.sort_values("Monitored At"),
                x="Monitored At",
                y="PSI",
                color="Feature",
                markers=True,
                hover_data=["Batch ID"],
                title="PSI changes across monitoring runs",
            )

            fig.add_hline(
                y=0.10,
                line_dash="dash",
                annotation_text="PSI 0.10",
            )

            fig.add_hline(
                y=0.25,
                line_dash="dash",
                annotation_text="PSI 0.25",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

        else:

            st.info("Select at least one feature to compare.")

else:

    st.info(
        "No monitoring history exists yet. "
        "Submit and monitor some batches first."
    )


# ==========================================
# 7. REFRESH
# ==========================================

if st.button("Refresh monitoring history"):

    st.cache_data.clear()
    st.rerun()
