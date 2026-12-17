
import os
import joblib
import pandas as pd

from datetime import datetime
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
#python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
# ==================================================
# 1. PROJECT PATHS
# ==================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

RF_MODEL_PATH = os.path.join(
    PROJECT_ROOT,
    "models",
    "energy_prediction_model.pkl"
)

IF_MODEL_PATH = os.path.join(
    PROJECT_ROOT, "models", "energy_anomaly_model_improved.pkl"
)

# ==================================================
# 2. LOAD TRAINED MODELS
# ==================================================

try:
    rf_artifact = joblib.load(RF_MODEL_PATH)
    if_artifact = joblib.load(IF_MODEL_PATH)

    rf_model = rf_artifact["model"]
    rf_features = rf_artifact["feature_columns"]

    if_model = if_artifact["model"]
    if_features = if_artifact["feature_columns"]

    print("Random Forest model loaded successfully.")
    print("Isolation Forest model loaded successfully.")

except FileNotFoundError as error:
    raise RuntimeError(
        f"Model file not found: {error}"
    )

except Exception as error:
    raise RuntimeError(
        f"Error loading models: {error}"
    )

# ==================================================
# 3. CREATE FASTAPI APPLICATION
# ==================================================

app = FastAPI(
    title="Smart Campus Energy Prediction API",
    description=(
        "API for building energy prediction "
        "and energy anomaly detection."
    ),
    version="1.0.0"
)

# ==================================================
# 4. REQUEST MODELS
# ==================================================

class PredictionRequest(BaseModel):

    building_id: str = Field(
        examples=["building_1"]
    )

    timestamp: datetime

    lag_1: float = Field(ge=0)
    lag_24: float = Field(ge=0)
    rolling_mean_24: float = Field(ge=0)


class AnomalyRequest(BaseModel):

    energy_consumption: float = Field(ge=0)

    timestamp: datetime

    lag_1: float = Field(ge=0)
    lag_24: float = Field(ge=0)
    rolling_mean_24: float = Field(ge=0)


# ==================================================
# 5. HOME ENDPOINT
# ==================================================

@app.get("/")
def home():

    return {
        "message": "Smart Campus Energy Prediction API",
        "status": "running",
        "docs": "/docs"
    }


# ==================================================
# 6. HEALTH CHECK ENDPOINT
# ==================================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "prediction_model": "loaded",
        "anomaly_model": "loaded"
    }


# ==================================================
# 7. ENERGY PREDICTION ENDPOINT
# ==================================================

@app.post("/predict")
def predict_energy(request: PredictionRequest):

    try:

        timestamp = request.timestamp

        input_data = pd.DataFrame([{

            "building_id": request.building_id,

            "hour": timestamp.hour,

            "day": timestamp.day,

            "month": timestamp.month,

            "day_of_week": timestamp.weekday(),

            "is_weekend": int(timestamp.weekday() >= 5),

            "lag_1": request.lag_1,

            "lag_24": request.lag_24,

            "rolling_mean_24": request.rolling_mean_24

        }])

        # One-hot encoding
        input_data = pd.get_dummies(
            input_data,
            columns=["building_id"],
            dtype=int
        )

        # Match training feature columns
        input_data = input_data.reindex(
            columns=rf_features,
            fill_value=0
        )

        # Generate prediction
        prediction = rf_model.predict(input_data)[0]

        return {

            "building_id": request.building_id,

            "timestamp": timestamp.isoformat(),

            "predicted_energy_consumption": round(
                float(prediction), 3
            ),

            "model": "Random Forest Regressor"

        }

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


# ==================================================
# 8. ANOMALY DETECTION ENDPOINT
# ==================================================

@app.post("/anomaly")
def detect_anomaly(request: AnomalyRequest):

    try:

        timestamp = request.timestamp

        input_data = pd.DataFrame([{

            "energy_consumption": request.energy_consumption,

            "hour": timestamp.hour,

            "day_of_week": timestamp.weekday(),

            "lag_1": request.lag_1,

            "lag_24": request.lag_24,

            "rolling_mean_24": request.rolling_mean_24

        }])

        # NEW FEATURES
        input_data["change_from_lag1"] = (
            input_data["energy_consumption"] - input_data["lag_1"]
        )

        input_data["change_from_rolling_mean"] = (
            input_data["energy_consumption"] -
            input_data["rolling_mean_24"]
        )

        input_data = input_data.reindex(
            columns=if_features,
            fill_value=0
        )

        result = if_model.predict(input_data)[0]

        anomaly_score = -float(
            if_model.decision_function(input_data)[0]
        )

        status = "Anomaly" if result == -1 else "Normal"

        return {
            "energy_consumption": request.energy_consumption,
            "anomaly_status": status,
            "anomaly_score": round(anomaly_score, 5),
            "model": "Isolation Forest Improved"
        }

    except Exception as error:

        raise HTTPException(status_code=400, detail=str(error))

        # Match training feature columns
        input_data = input_data.reindex(
            columns=if_features,
            fill_value=0
        )
        # Debug input data
        print("INPUT DATA:")
        print(input_data)

        print("FEATURE COLUMNS:")
        print(input_data.columns.tolist())

        # Predict anomaly
        result = if_model.predict(input_data)[0]

        # Calculate anomaly score
        anomaly_score = -float(
            if_model.decision_function(input_data)[0]
        )

        status = (
            "Anomaly" if result == -1 else "Normal"
        )

        return {

            "energy_consumption": request.energy_consumption,

            "anomaly_status": status,

            "anomaly_score": round(
                anomaly_score, 5
            ),

            "model": "Isolation Forest"

        }

    except Exception as error:

        raise HTTPException(
            status_code=400,
            detail=str(error)
        )
