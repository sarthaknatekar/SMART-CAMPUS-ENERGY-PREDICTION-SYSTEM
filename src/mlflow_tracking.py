
import os
import joblib
import mlflow
import numpy as np
import pandas as pd
#python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

# Project root directory (parent of src)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "energy_processed.csv"
)

ANOMALY_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "energy_anomaly_results.csv"
)

RF_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "energy_prediction_model.pkl"
)

IF_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "energy_anomaly_model.pkl"
)

# ==================================================
# 2. CHECK REQUIRED FILES
# ==================================================

required_files = [
    DATA_PATH,
    ANOMALY_PATH,
    RF_MODEL_PATH,
    IF_MODEL_PATH
]

for file_path in required_files:
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Required file not found: {file_path}"
        )

print("All required project files found.")

# ==================================================
# 3. CONFIGURE MLFLOW WITH SQLITE
# ==================================================

DB_PATH = os.path.join(PROJECT_ROOT, "mlflow.db")

mlflow.set_tracking_uri(
    "sqlite:///" + DB_PATH.replace("\\", "/")
)

mlflow.set_experiment("Smart Campus Energy Prediction")

print("MLflow tracking configured successfully.")

# ==================================================
# 4. LOAD RANDOM FOREST MODEL
# ==================================================

df = pd.read_csv(DATA_PATH)

df["timestamp"] = pd.to_datetime(df["timestamp"])

rf_artifact = joblib.load(RF_MODEL_PATH)

rf_model = rf_artifact["model"]

feature_columns = rf_artifact["feature_columns"]

print("\nRandom Forest model loaded.")

# ==================================================
# 5. PREPARE TEST DATA
# ==================================================

features = [
    "building_id",
    "hour",
    "day",
    "month",
    "day_of_week",
    "is_weekend",
    "lag_1",
    "lag_24",
    "rolling_mean_24"
]

X = pd.get_dummies(
    df[features],
    columns=["building_id"],
    dtype=int
)

# Match the exact training feature columns
X = X.reindex(
    columns=feature_columns,
    fill_value=0
)

y = df["energy_consumption"]

# Chronological 80:20 split
timestamps = sorted(df["timestamp"].unique())

split_index = int(len(timestamps) * 0.8)

test_timestamps = timestamps[split_index:]

test_mask = df["timestamp"].isin(test_timestamps)

X_test = X.loc[test_mask]
y_test = y.loc[test_mask]

# ==================================================
# 6. EVALUATE RANDOM FOREST
# ==================================================

predictions = rf_model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\nRandom Forest Evaluation:")
print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

# ==================================================
# 7. TRACK RANDOM FOREST EXPERIMENT
# ==================================================

with mlflow.start_run(
    run_name="Random_Forest_Energy_Prediction"
):

    mlflow.log_param(
        "algorithm", "Random Forest Regressor"
    )

    mlflow.log_param(
        "n_estimators", rf_model.n_estimators
    )

    mlflow.log_param(
        "max_depth", rf_model.max_depth
    )

    mlflow.log_param(
        "random_state", 42
    )

    mlflow.log_param(
        "train_test_split", "80:20 chronological"
    )

    mlflow.log_metric("MAE", float(mae))
    mlflow.log_metric("RMSE", float(rmse))
    mlflow.log_metric("R2_Score", float(r2))

    mlflow.log_artifact(
        RF_MODEL_PATH,
        artifact_path="model"
    )

    print("\nRandom Forest experiment tracked.")

# ==================================================
# 8. LOAD ISOLATION FOREST MODEL
# ==================================================

anomaly_df = pd.read_csv(ANOMALY_PATH)

if_artifact = joblib.load(IF_MODEL_PATH)

if_model = if_artifact["model"]

print("\nIsolation Forest model loaded.")

# ==================================================
# 9. CALCULATE ANOMALY STATISTICS
# ==================================================

total_records = len(anomaly_df)

anomaly_count = (
    anomaly_df["anomaly_status"]
    .eq("Anomaly")
    .sum()
)

normal_count = total_records - anomaly_count

anomaly_percentage = (
    anomaly_count / total_records
) * 100 if total_records else 0

print("\nAnomaly Detection Results:")
print("Total records:", total_records)
print("Normal records:", normal_count)
print("Anomalies:", anomaly_count)
print(
    "Anomaly percentage:",
    round(anomaly_percentage, 2), "%"
)

# ==================================================
# 10. TRACK ISOLATION FOREST EXPERIMENT
# ==================================================

with mlflow.start_run(
    run_name="Isolation_Forest_Anomaly_Detection"
):

    mlflow.log_param(
        "algorithm", "Isolation Forest"
    )

    mlflow.log_param(
        "n_estimators", if_model.n_estimators
    )

    mlflow.log_param(
        "contamination", if_model.contamination
    )

    mlflow.log_param(
        "random_state", 42
    )

    mlflow.log_metric(
        "total_records", int(total_records)
    )

    mlflow.log_metric(
        "anomaly_count", int(anomaly_count)
    )

    mlflow.log_metric(
        "normal_count", int(normal_count)
    )

    mlflow.log_metric(
        "anomaly_percentage",
        float(anomaly_percentage)
    )

    mlflow.log_artifact(
        IF_MODEL_PATH,
        artifact_path="model"
    )

    mlflow.log_artifact(
        ANOMALY_PATH,
        artifact_path="results"
    )

    print("\nIsolation Forest experiment tracked.")

# ==================================================
# 11. COMPLETION
# ==================================================

print("\n" + "=" * 50)
print("MLFLOW EXPERIMENT TRACKING COMPLETED!")
print("=" * 50)

print("\nExperiments:")
print("1. Random Forest Energy Prediction")
print("2. Isolation Forest Anomaly Detection")

print("\nTracking database:", DB_PATH)
print("Open MLflow UI to view your experiments.")
