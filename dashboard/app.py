
import uuid

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from src.driftlens.simulation.drift_simulator import create_drift_batch


# =====================================================
# 1. CONFIGURATION
# =====================================================

API_URL = "http://127.0.0.1:8000"

REQUIRED_COLUMNS = [
    "age", "job", "marital", "education", "default",
    "balance", "housing", "loan", "contact", "day",
    "month", "campaign", "pdays", "previous", "poutcome",
]


# =====================================================
# 2. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DriftLens",
    page_icon="📊",
    layout="wide",
)

st.title("DriftLens")
st.caption("Machine Learning Data Monitoring and Reliability Platform")
st.divider()


# =====================================================
# 3. API CONNECTION
# =====================================================

def check_api():
    try:
        response = requests.get(
            f"{API_URL}/health",
            timeout=5,
        )
        return response.status_code == 200

    except requests.RequestException:
        return False


api_status = check_api()

col1, col2 = st.columns(2)

with col1:
    if api_status:
        st.success("API Connected")
    else:
        st.error("API Disconnected")

with col2:
    st.metric(
        "Monitoring Engine",
        "Available" if api_status else "Unavailable",
    )

st.divider()


# =====================================================
# 4. HELPER FUNCTIONS
# =====================================================

def prepare_records(dataframe):
    """Convert a DataFrame into JSON-friendly records."""

    clean = dataframe.astype(object).where(
        pd.notna(dataframe),
        None,
    )

    return clean.to_dict(orient="records")


def submit_batch(dataframe):
    """Submit a DataFrame to the DriftLens API."""

    if not api_status:
        st.error("Start the FastAPI server first.")
        return

    if dataframe.empty:
        st.error("Cannot submit an empty batch.")
        return

    batch_id = str(uuid.uuid4())

    payload = {
        "batch_id": batch_id,
        "records": prepare_records(dataframe),
    }

    try:
        response = requests.post(
            f"{API_URL}/batches",
            json=payload,
            timeout=60,
        )

        if response.status_code == 201:
            st.session_state["batch_id"] = batch_id
            st.session_state["monitoring_result"] = None

            st.success("Batch submitted successfully!")
            st.json(response.json())

        else:
            st.error(
                f"Batch submission rejected "
                f"(HTTP {response.status_code})"
            )
            st.code(response.text)

    except requests.RequestException as error:
        st.error(f"API request failed: {error}")


# =====================================================
# 5. DATA UPLOAD
# =====================================================

st.header("Data Input")

uploaded_file = st.file_uploader(
    "Upload your Bank Marketing CSV dataset",
    type=["csv"],
)

reference_data = None

if uploaded_file is not None:

    try:
        reference_data = pd.read_csv(
            uploaded_file,
            sep=None,
            engine="python",
        )

        st.success("Dataset loaded successfully.")

        st.write("Dataset preview")
        st.dataframe(
            reference_data.head(10),
            use_container_width=True,
        )

        st.write(f"Total records: {len(reference_data)}")

    except Exception as error:
        st.error(f"Unable to read dataset: {error}")


# =====================================================
# 6. NORMAL BATCH SUBMISSION
# =====================================================

st.divider()
st.header("Submit Normal Incoming Batch")

if reference_data is not None:

    normal_batch = reference_data.drop(
        columns=["y", "duration"],
        errors="ignore",
    )

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(normal_batch.columns)
    )

    extra_columns = (
        set(normal_batch.columns) - set(REQUIRED_COLUMNS)
    )

    if missing_columns:
        st.error(f"Missing columns: {sorted(missing_columns)}")

    elif extra_columns:
        st.error(f"Unexpected columns: {sorted(extra_columns)}")

    else:
        st.caption(
            "Target and post-outcome leakage columns are excluded."
        )

        if st.button(
            "Submit Normal Batch",
            use_container_width=True,
        ):
            submit_batch(normal_batch)


# =====================================================
# 7. DRIFT SIMULATOR
# =====================================================

st.divider()
st.header("Drift Simulation Engine")

st.write(
    "Generate controlled data changes and submit them "
    "to the monitoring system."
)

if reference_data is None:

    st.info("Upload a reference CSV dataset to use the simulator.")

else:

    # Preserve y for concept-drift experiments.
    simulation_reference = reference_data.drop(
        columns=["duration"],
        errors="ignore",
    ).copy()

    scenario = st.selectbox(
        "Select drift scenario",
        [
            "numeric",
            "missingness",
            "categorical",
            "concept",
            "schema",
        ],
        format_func=lambda value: {
            "numeric": "Numerical Drift",
            "missingness": "Missing-Value Drift",
            "categorical": "Categorical Drift",
            "concept": "Concept Drift",
            "schema": "Schema Change",
        }[value],
    )

    intensity = st.slider(
        "Drift intensity",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
    )

    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=100000,
        value=42,
        step=1,
    )

    st.caption(
        "Intensity controls the size or proportion of simulated changes. "
        "Schema changes remove the age column and are expected to be "
        "rejected by API validation."
    )

    if st.button(
        "Generate Simulated Batch",
        type="primary",
        use_container_width=True,
    ):

        try:
            simulated = create_drift_batch(
                reference=simulation_reference,
                scenario=scenario,
                intensity=float(intensity),
                random_state=int(random_state),
            )

            st.session_state["simulated_batch"] = simulated
            st.session_state["simulated_scenario"] = scenario

            st.success(
                f"{scenario.title()} drift batch generated!"
            )

        except Exception as error:
            st.error(f"Simulation failed: {error}")


# =====================================================
# 8. SIMULATED BATCH PREVIEW
# =====================================================

simulated_batch = st.session_state.get("simulated_batch")

if simulated_batch is not None:

    st.subheader("Simulated Batch Preview")

    st.write(
        f"Scenario: **{st.session_state['simulated_scenario']}**"
    )

    metric1, metric2 = st.columns(2)

    with metric1:
        st.metric("Rows", len(simulated_batch))

    with metric2:
        st.metric("Columns", len(simulated_batch.columns))

    st.dataframe(
        simulated_batch.head(10),
        use_container_width=True,
    )

    if "y" in simulated_batch.columns:

        st.subheader("Target Distribution")

        target_counts = (
            simulated_batch["y"]
            .value_counts(dropna=False)
            .rename_axis("label")
            .reset_index(name="count")
        )

        fig = px.bar(
            target_counts,
            x="label",
            y="count",
            title="Target Label Distribution",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    if st.button(
        "Submit Simulated Batch to API",
        type="primary",
        use_container_width=True,
    ):
        submit_batch(simulated_batch)


# =====================================================
# 9. RUN DRIFT MONITORING
# =====================================================

st.divider()
st.header("Run Drift Monitoring")

batch_id = st.session_state.get("batch_id")

if batch_id:

    st.write(f"Current batch ID: `{batch_id}`")

    if st.button(
        "Run Drift Detection",
        type="primary",
        use_container_width=True,
    ):

        try:
            response = requests.post(
                f"{API_URL}/batches/{batch_id}/monitor",
                timeout=120,
            )

            if response.status_code == 200:

                result = response.json()

                st.session_state["monitoring_result"] = result

                st.success("Drift monitoring completed!")

            else:
                st.error(
                    f"Monitoring failed: {response.text}"
                )

        except requests.RequestException as error:
            st.error(f"Monitoring request failed: {error}")

else:
    st.info(
        "Submit a normal or simulated batch before running monitoring."
    )


# =====================================================
# 10. MONITORING RESULTS
# =====================================================

result_data = st.session_state.get("monitoring_result")

if result_data:

    result = result_data["monitoring_result"]

    st.divider()
    st.header("Monitoring Results")

    metric1, metric2, metric3 = st.columns(3)

    with metric1:
        st.metric(
            "Records Monitored",
            result["record_count"],
        )

    with metric2:
        st.metric(
            "Drift Alerts",
            result["alert_count"],
        )

    with metric3:
        status = result["status"]

        st.metric(
            "Monitoring Status",
            status.replace("_", " ").title(),
        )

    if status == "drift_detected":
        st.warning(
            "Distribution changes detected in one or more features."
        )
    else:
        st.success(
            "No drift detected under the current monitoring rules."
        )

    # Feature results
    st.subheader("Feature-Level Results")

    features = result["features"]

    if features:

        feature_df = pd.DataFrame.from_dict(
            features,
            orient="index",
        ).reset_index()

        feature_df = feature_df.rename(
            columns={"index": "feature"}
        )

        st.dataframe(
            feature_df,
            use_container_width=True,
        )

        chart_df = feature_df[
            ["feature", "psi"]
        ].copy()

        chart_df["psi"] = pd.to_numeric(
            chart_df["psi"],
            errors="coerce",
        )

        chart_df = chart_df.dropna(subset=["psi"])

        if not chart_df.empty:

            st.subheader("Population Stability Index")

            fig = px.bar(
                chart_df.sort_values(
                    "psi",
                    ascending=False,
                ),
                x="feature",
                y="psi",
                title="PSI by Feature",
            )

            fig.add_hline(
                y=0.10,
                line_dash="dash",
                annotation_text="0.10",
            )

            fig.add_hline(
                y=0.25,
                line_dash="dash",
                annotation_text="0.25",
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

    else:
        st.info("No feature results available.")

    # Alerts
    st.subheader("Drift Alerts")

    alerts = result["alerts"]

    if alerts:
        st.dataframe(
            pd.DataFrame(alerts),
            use_container_width=True,
        )
    else:
        st.success("No drift alerts were generated.")

    # Persistent alert summary
    st.subheader("Persistent Alert Summary")

    alert_summary = result_data.get("alert_summary")

    if alert_summary:
        st.json(alert_summary)
    else:
        st.info("No persistent alert summary was returned.")

    # Skipped tests
    skipped_tests = result.get("skipped_tests", [])

    if skipped_tests:

        with st.expander("View skipped statistical tests"):
            st.dataframe(
                pd.DataFrame(skipped_tests),
                use_container_width=True,
            )

    with st.expander("View complete monitoring response"):
        st.json(result_data)


# =====================================================
# 11. ACTIVE ALERTS
# =====================================================

st.divider()
st.header("Active Alerts")

if st.button("Refresh Active Alerts"):

    try:
        response = requests.get(
            f"{API_URL}/alerts",
            timeout=15,
        )

        if response.status_code == 200:

            alert_data = response.json()

            st.session_state["active_alert_data"] = alert_data

        else:
            st.error(response.text)

    except requests.RequestException as error:
        st.error(f"Unable to retrieve alerts: {error}")


active_alert_data = st.session_state.get("active_alert_data")

if active_alert_data:

    st.metric(
        "Active Alerts",
        active_alert_data["count"],
    )

    if active_alert_data["alerts"]:
        st.dataframe(
            pd.DataFrame(active_alert_data["alerts"]),
            use_container_width=True,
        )
    else:
        st.success("There are currently no active alerts.")


# =====================================================
# 12. MONITORING HISTORY
# =====================================================

st.divider()
st.header("Monitoring History")

if st.button("Refresh Monitoring History"):

    try:
        response = requests.get(
            f"{API_URL}/monitoring/history",
            timeout=15,
        )

        if response.status_code == 200:
            st.session_state["history_data"] = response.json()
        else:
            st.error(response.text)

    except requests.RequestException as error:
        st.error(f"Unable to retrieve history: {error}")


history_data = st.session_state.get("history_data")

if history_data:

    history = history_data.get("history", [])

    if history:
        st.dataframe(
            pd.DataFrame([
                {
                    "Batch ID": item["batch_id"],
                    "Monitored At": item["monitored_at"],
                    "Alert Count": item["alert_count"],
                }
                for item in history
            ]),
            use_container_width=True,
        )
    else:
        st.info("No monitoring history available yet.")


# =====================================================
# 13. FOOTER
# =====================================================

st.divider()

st.caption(
    "DriftLens | ML Data Monitoring and Reliability Platform"
)
