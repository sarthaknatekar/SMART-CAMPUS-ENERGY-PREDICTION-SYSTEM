# ⚡ Smart Campus Energy Prediction System

A machine learning-based project that predicts building energy consumption and detects unusual energy usage patterns using historical energy data.

The system combines **Random Forest Regression** for energy prediction and **Improved Isolation Forest** for anomaly detection, with an interactive Streamlit dashboard and a FastAPI backend.

---

## 📌 Project Overview

Efficient energy management is important for reducing energy wastage and improving resource utilization in campus buildings.

This project uses historical energy consumption data from two buildings to:
- Predict future energy consumption based on historical readings and time-based features.
- Identify unusual energy consumption patterns.
- Visualize energy trends and model predictions through an interactive dashboard.

The project demonstrates an end-to-end machine learning workflow, from data preprocessing and model training to API integration and dashboard visualization.

---

## ✨ Key Features

### 1. Energy Consumption Prediction
- Uses Random Forest Regression.
- Predicts energy consumption using historical and time-based features.
- Uses lag features and rolling averages.
- Evaluates model performance using MAE, RMSE, and R².

### 2. Energy Anomaly Detection
- Uses an Improved Isolation Forest model.
- Identifies unusual energy consumption patterns.
- Includes engineered features to capture changes in energy usage.
- Generates anomaly scores to indicate unusual readings.

### 3. Interactive Dashboard
- Built using Streamlit.
- Allows users to enter building and energy-related inputs.
- Displays energy predictions and anomaly detection results.
- Provides an easy-to-use interface for interacting with the models.

### 4. REST API
- Built using FastAPI.
- Connects the trained machine learning models with the dashboard.
- Provides separate endpoints for prediction and anomaly detection.

---

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Tracking | MLflow |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Data Visualization | Matplotlib, Seaborn, Plotly |
| Database | SQLite |
| Model Serialization | Joblib |
| Development | Jupyter Notebook, Git, GitHub |

---

## 🤖 Machine Learning Models

### Energy Prediction — Random Forest Regressor

The Random Forest Regressor is trained to predict energy consumption using building information, timestamp features, previous energy readings, and rolling averages.

**Model Performance:**

| Metric | Result |
|---|---:|
| MAE | 3.747 |
| RMSE | 6.9653 |
| R² Score | 0.9531 |

The model achieved an R² score of approximately 0.95 on the test dataset.

### Anomaly Detection — Improved Isolation Forest

The Improved Isolation Forest identifies unusual energy consumption patterns.

Additional engineered features:
- Change from previous reading (`lag_1`).
- Change from 24-hour rolling average.

The model uses an unsupervised learning approach to identify potential anomalies.

**Note:** Anomaly detection has not been evaluated against a labelled ground-truth dataset, so accuracy and precision/recall are not reported.

---

## 📂 Project Structure

```text
Smart-Campus-Energy-Prediction-System/
│
├── api/
│   └── main.py
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── energy_anomaly_model.pkl
│   └── energy_anomaly_model_improved.pkl
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_model_training.ipynb
│   ├── 03_anomaly_detection.ipynb
│   └── 04_energy_anomaly_model_improved.ipynb
│
├── src/
│   ├── preprocess.py
│   ├── check_data.py
│   └── mlflow_tracking.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/sarthaknatekar/SMART-CAMPUS-ENERGY-PREDICTION-SYSTEM.git
```

### 2. Navigate to the Project Directory

```bash
cd SMART-CAMPUS-ENERGY-PREDICTION-SYSTEM
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Start the FastAPI Backend

```bash
python -m uvicorn api.main:app --reload --host 127.0.0.1 --port 8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 5. Start the Streamlit Dashboard

Open another terminal and run:

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your browser.

---

## 🔄 System Architecture

```text
        Historical Energy Data
                  |
                  v
         Data Preprocessing
                  |
                  v
          Feature Engineering
                  |
          +-------+-------+
          |               |
          v               v
    Random Forest    Improved Isolation
     Regression          Forest
          |               |
          v               v
    Energy Prediction   Anomaly Detection
          |               |
          +-------+-------+
                  |
                  v
              FastAPI
                  |
                  v
          Streamlit Dashboard
                  |
                  v
          Results & Visualization
```

---

## 📊 Dataset

The project uses a publicly available historical building energy consumption dataset.

- Contains hourly energy consumption readings.
- Includes data for two buildings.
- Used for exploratory data analysis, feature engineering, model training, and evaluation.

The dataset is used as a prototype for campus energy analysis; it is not collected from actual campus smart meters.

---

## 🚀 Future Improvements

- Integration with real-time smart meter data.
- Improved anomaly detection with labelled datasets.
- Cloud deployment of the application.
- Automated model monitoring.
- Additional building support.
- Improved forecasting using advanced time-series models.

---

## 👨‍💻 Author

**Sarthak Natekar**

GitHub: [sarthaknatekar](https://github.com/sarthaknatekar)

LinkedIn: [Sarthak Natekar](https://www.linkedin.com/in/sarthak-natekar-4703902b3/)

---

⭐ If you find this project interesting, consider giving the repository a star!
