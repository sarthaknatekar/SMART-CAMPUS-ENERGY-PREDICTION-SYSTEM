
import streamlit as st
import pandas as pd
import plotly.express as px
import requests
from pathlib import Path
from datetime import datetime
#python -m streamlit run dashboard/app.py
# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Smart Campus Energy System",
    page_icon="⚡",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENERGY_FILE = PROJECT_ROOT / "data" / "processed" / "energy_processed.csv"
ANOMALY_FILE = PROJECT_ROOT / "data" / "processed" / "energy_anomaly_results.csv"

API_URL = "http://127.0.0.1:8000"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.main {
    background-color: #f7f9fc;
}
.metric-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e6eaf0;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_energy_data():
    return pd.read_csv(ENERGY_FILE, parse_dates=["timestamp"])

@st.cache_data
def load_anomaly_data():
    return pd.read_csv(ANOMALY_FILE, parse_dates=["timestamp"])

try:
    energy_df = load_energy_data()
    anomaly_df = load_anomaly_data()

except FileNotFoundError as e:
    st.error(f"Dataset file not found: {e}")
    st.stop()

except Exception as e:
    st.error(f"Error loading datasets: {e}")
    st.stop()

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("⚡ Smart Campus Energy Prediction System")

st.caption(
    "Machine Learning and MLOps-based energy monitoring, "
    "prediction and anomaly detection dashboard."
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Overview",
        "Energy Analytics",
        "Building Comparison",
        "Anomaly Detection",
        "Live Prediction"
    ]
)

buildings = sorted(energy_df["building_id"].dropna().unique())

selected_buildings = st.sidebar.multiselect(
    "Select Buildings",
    buildings,
    default=buildings
)

filtered_df = energy_df[
    energy_df["building_id"].isin(selected_buildings)
].copy()

filtered_anomalies = anomaly_df[
    anomaly_df["building_id"].isin(selected_buildings)
].copy()

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.subheader("Campus Energy Overview")

    total_energy = filtered_df["energy_consumption"].sum()
    average_energy = filtered_df["energy_consumption"].mean()
    total_records = len(filtered_df)

    anomaly_count = 0
    if "anomaly_status" in filtered_anomalies.columns:
        anomaly_count = (
            filtered_anomalies["anomaly_status"]
            .astype(str)
            .str.lower()
            .eq("anomaly")
            .sum()
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Energy Consumption", f"{total_energy:,.2f}")
    col2.metric("Average Consumption", f"{average_energy:,.2f}")
    col3.metric("Detected Anomalies", f"{anomaly_count:,}")
    col4.metric("Buildings Monitored", len(selected_buildings))

    st.divider()

    st.subheader("Energy Consumption Trend")

    trend_df = (
        filtered_df.groupby("timestamp", as_index=False)
        ["energy_consumption"].sum()
    )

    fig = px.line(
        trend_df,
        x="timestamp",
        y="energy_consumption",
        title="Total Energy Consumption Over Time",
        labels={
            "timestamp": "Date and Time",
            "energy_consumption": "Energy Consumption"
        }
    )

    st.plotly_chart(fig, width="stretch")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Average Consumption by Building")

        building_avg = (
            filtered_df.groupby("building_id", as_index=False)
            ["energy_consumption"].mean()
        )

        fig = px.bar(
            building_avg,
            x="building_id",
            y="energy_consumption",
            color="building_id",
            title="Building-wise Average Consumption"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:
        st.subheader("Consumption Distribution")

        fig = px.histogram(
            filtered_df,
            x="energy_consumption",
            nbins=40,
            title="Energy Consumption Distribution"
        )

        st.plotly_chart(fig, width="stretch")

# --------------------------------------------------
# ENERGY ANALYTICS
# --------------------------------------------------

elif page == "Energy Analytics":

    st.subheader("Energy Consumption Analytics")

    col1, col2 = st.columns(2)

    with col1:
        hourly_avg = (
            filtered_df.groupby("hour", as_index=False)
            ["energy_consumption"].mean()
        )

        fig = px.line(
            hourly_avg,
            x="hour",
            y="energy_consumption",
            markers=True,
            title="Average Energy Consumption by Hour"
        )

        st.plotly_chart(fig, width="stretch")

    with col2:
        daily_avg = (
            filtered_df.groupby("day_of_week", as_index=False)
            ["energy_consumption"].mean()
        )

        fig = px.bar(
            daily_avg,
            x="day_of_week",
            y="energy_consumption",
            title="Average Consumption by Day of Week"
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Weekend vs Weekday")

    weekend_df = (
        filtered_df.groupby("is_weekend", as_index=False)
        ["energy_consumption"].mean()
    )

    weekend_df["Day Type"] = weekend_df["is_weekend"].map({
        0: "Weekday",
        1: "Weekend"
    })

    fig = px.bar(
        weekend_df,
        x="Day Type",
        y="energy_consumption",
        color="Day Type",
        title="Average Weekday and Weekend Consumption"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Dataset Preview")
    st.dataframe(filtered_df.head(100), width="stretch")

# --------------------------------------------------
# BUILDING COMPARISON
# --------------------------------------------------

elif page == "Building Comparison":

    st.subheader("Building-wise Energy Comparison")

    building_stats = (
        filtered_df.groupby("building_id")
        ["energy_consumption"]
        .agg(["mean", "max", "min", "sum"])
        .reset_index()
    )

    building_stats.columns = [
        "Building",
        "Average Consumption",
        "Maximum Consumption",
        "Minimum Consumption",
        "Total Consumption"
    ]

    st.dataframe(building_stats, width="stretch")

    fig = px.bar(
        building_stats,
        x="Building",
        y="Total Consumption",
        color="Building",
        title="Total Energy Consumption by Building"
    )

    st.plotly_chart(fig, width="stretch")

    fig = px.box(
        filtered_df,
        x="building_id",
        y="energy_consumption",
        color="building_id",
        title="Consumption Distribution by Building"
    )

    st.plotly_chart(fig, width="stretch")

# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

elif page == "Anomaly Detection":

    st.subheader("Energy Anomaly Detection")

    if "anomaly_status" not in filtered_anomalies.columns:
        st.error("The anomaly_status column was not found in the anomaly dataset.")

    else:
        anomaly_counts = (
            filtered_anomalies["anomaly_status"]
            .value_counts()
            .reset_index()
        )

        anomaly_counts.columns = ["Status", "Count"]

        col1, col2 = st.columns(2)

        with col1:
            fig = px.pie(
                anomaly_counts,
                names="Status",
                values="Count",
                title="Normal vs Anomalous Records"
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            fig = px.bar(
                anomaly_counts,
                x="Status",
                y="Count",
                color="Status",
                title="Anomaly Count"
            )
            st.plotly_chart(fig, width="stretch")

        st.subheader("Anomalies Over Time")

        anomalies_only = filtered_anomalies[
            filtered_anomalies["anomaly_status"]
            .astype(str).str.lower() == "anomaly"
        ]

        if not anomalies_only.empty:
            fig = px.scatter(
                filtered_anomalies,
                x="timestamp",
                y="energy_consumption",
                color="anomaly_status",
                title="Normal and Anomalous Energy Readings",
                hover_data=["building_id"]
            )

            st.plotly_chart(fig, width="stretch")

            st.subheader("Detected Anomaly Records")
            st.dataframe(
                anomalies_only,
                width="stretch"

            )

        else:
            st.info("No anomalies found in the selected buildings.")

# --------------------------------------------------
# LIVE PREDICTION
# --------------------------------------------------

elif page == "Live Prediction":

    st.subheader("⚡ Live Energy Prediction")

    st.write(
        "Enter the latest building information to predict "
        "energy consumption using the trained Random Forest model."
    )

    with st.form("prediction_form"):

        building_id = st.selectbox(
            "Select Building",
            buildings
        )

        prediction_timestamp = st.datetime_input(
            "Prediction Date and Time",
            value=datetime.now()
        )

        lag_1 = st.number_input(
            "Previous Hour Consumption (lag_1)",
            min_value=0.0,
            value=200.0
        )

        lag_24 = st.number_input(
            "Previous Day Same Hour Consumption (lag_24)",
            min_value=0.0,
            value=200.0
        )

        rolling_mean_24 = st.number_input(
            "24-Hour Rolling Average",
            min_value=0.0,
            value=200.0
        )

        predict_button = st.form_submit_button(
            "Predict Energy Consumption"
        )

    if predict_button:

        payload = {
            "building_id": str(building_id),
            "timestamp": prediction_timestamp.isoformat(),
            "lag_1": lag_1,
            "lag_24": lag_24,
            "rolling_mean_24": rolling_mean_24
        }

        try:
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()

                st.success("Prediction completed successfully!")

                st.metric(
                    "Predicted Energy Consumption",
                    f"{result.get('predicted_energy', result.get('prediction', 'Check API response'))}"
                )

                st.json(result)

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.RequestException:
            st.error(
                "Could not connect to FastAPI. "
                "Make sure your API server is running on port 8000."
            )

    st.divider()

    st.subheader("🔍 Live Anomaly Detection")

    with st.form("anomaly_form"):

        anomaly_energy = st.number_input(
            "Observed Energy Consumption",
            min_value=0.0,
            value=250.0
        )

        anomaly_timestamp = st.datetime_input(
            "Observation Date and Time",
            value=datetime.now(),
            key="anomaly_timestamp"
        )

        anomaly_lag_1 = st.number_input(
            "Previous Hour Consumption",
            min_value=0.0,
            value=200.0,
            key="anomaly_lag_1"
        )

        anomaly_lag_24 = st.number_input(
            "Previous Day Same Hour Consumption",
            min_value=0.0,
            value=200.0,
            key="anomaly_lag_24"
        )

        anomaly_rolling = st.number_input(
            "24-Hour Rolling Average",
            min_value=0.0,
            value=200.0,
            key="anomaly_rolling"
        )

        anomaly_button = st.form_submit_button(
            "Check for Anomaly"
        )

    if anomaly_button:

        payload = {
            "energy_consumption": anomaly_energy,
            "timestamp": anomaly_timestamp.isoformat(),
            "lag_1": anomaly_lag_1,
            "lag_24": anomaly_lag_24,
            "rolling_mean_24": anomaly_rolling
        }

        try:
            response = requests.post(
                f"{API_URL}/anomaly",
                json=payload,
                timeout=10
            )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Anomaly Detection Result")

                st.json(result)

                status = str(
                    result.get("status",
                    result.get("anomaly_status", ""))
                ).lower()

                if status == "anomaly" or result.get("is_anomaly") is True:
                    st.error("Anomaly detected. This reading is unusual.")

                elif status == "normal" or result.get("is_anomaly") is False:
                    st.success("The reading is classified as normal.")

                else:
                    st.info("Review the API response for the model result.")

            else:
                st.error(f"API Error: {response.text}")

        except requests.exceptions.RequestException:
            st.error(
                "Could not connect to FastAPI. "
                "Make sure your API server is running on port 8000."
            )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Smart Campus Energy Prediction System | "
    "Random Forest | Isolation Forest | MLflow | FastAPI | Streamlit"
)
