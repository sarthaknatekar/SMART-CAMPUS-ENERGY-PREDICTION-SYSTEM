
import pandas as pd
from pathlib import Path

# 1. Load raw dataset
df = pd.read_csv("data/raw/bdg2_hourly_sample.csv")

# 2. Convert timestamp
df["timestamp"] = pd.to_datetime(df["timestamp"])

# 3. Remove duplicate timestamps
df = df.drop_duplicates(subset=["timestamp"])

# 4. Convert wide format to long format
df = df.melt(
    id_vars=["timestamp"],
    var_name="building_id",
    value_name="energy_consumption"
)

# 5. Sort data
df = df.sort_values(
    ["building_id", "timestamp"]
).reset_index(drop=True)

# 6. Time-based feature engineering
df["hour"] = df["timestamp"].dt.hour
df["day"] = df["timestamp"].dt.day
df["month"] = df["timestamp"].dt.month
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# 7. Historical consumption features
df["lag_1"] = df.groupby(
    "building_id"
)["energy_consumption"].shift(1)

df["lag_24"] = df.groupby(
    "building_id"
)["energy_consumption"].shift(24)

df["rolling_mean_24"] = (
    df.groupby("building_id")["energy_consumption"]
    .transform(lambda x: x.shift(1).rolling(24).mean())
)

# 8. Remove rows without historical features
df = df.dropna().reset_index(drop=True)

# 9. Save processed dataset
Path("data/processed").mkdir(
    parents=True, exist_ok=True
)

df.to_csv(
    "data/processed/energy_processed.csv",
    index=False
)

# 10. Display results
print("PREPROCESSING COMPLETED!")
print("\nDataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

print("\nBuilding-wise records:")
print(df.groupby("building_id").size())

print("\nSaved to data/processed/energy_processed.csv")
