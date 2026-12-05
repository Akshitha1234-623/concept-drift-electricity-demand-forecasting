
import pandas as pd
import numpy as np
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_next_hour_calendar.csv"
)

# ==========================================
# 1. LOAD AND CLEAN DATA
# ==========================================

df = pd.read_csv(INPUT_FILE)

df["timestamp"] = pd.to_datetime(df["timestamp"])

df = (
    df.sort_values("timestamp")
    .drop_duplicates("timestamp")
    .set_index("timestamp")
)

# Restore complete hourly timeline
full_hours = pd.date_range(
    start=df.index.min(),
    end=df.index.max(),
    freq="h"
)

df = df.reindex(full_hours)
df.index.name = "timestamp"

# ==========================================
# 2. CREATE NEXT-HOUR TIMESTAMP
# ==========================================

df["target_timestamp"] = (
    df.index + pd.Timedelta(hours=1)
)

# ==========================================
# 3. NEXT-HOUR CALENDAR FEATURES
# ==========================================

df["target_hour"] = df["target_timestamp"].dt.hour
df["target_day"] = df["target_timestamp"].dt.day
df["target_month"] = df["target_timestamp"].dt.month

df["target_day_of_week"] = (
    df["target_timestamp"].dt.dayofweek
)

df["target_is_weekend"] = (
    df["target_day_of_week"] >= 5
).astype(int)

# ==========================================
# 4. DEMAND LAG FEATURES
# ==========================================

df["load_lag_1"] = df["grid_load_mw"].shift(1)

df["load_lag_24"] = df["grid_load_mw"].shift(24)

df["load_lag_168"] = df["grid_load_mw"].shift(168)

# ==========================================
# 5. NEXT-HOUR TARGET
# ==========================================

df["target_next_hour"] = (
    df["grid_load_mw"].shift(-1)
)

# ==========================================
# 6. REMOVE INCOMPLETE ROWS
# ==========================================

required = [
    "grid_load_mw",
    "frequency_hz",
    "temperature_c",
    "relative_humidity_pct",
    "dew_point_c",
    "precipitation_mm",
    "wind_speed_kmh",
    "wind_direction_deg",
    "target_hour",
    "target_day",
    "target_month",
    "target_day_of_week",
    "target_is_weekend",
    "load_lag_1",
    "load_lag_24",
    "load_lag_168",
    "target_next_hour"
]

df = (
    df.dropna(subset=required)
    .reset_index()
)

# ==========================================
# 7. SAVE NEW DATASET
# ==========================================

df.to_csv(OUTPUT_FILE, index=False)

# ==========================================
# 8. VALIDATION
# ==========================================

print("\nNEXT-HOUR DATASET CREATED")
print("-------------------------")

print("Shape:", df.shape)

print(
    "Missing values:",
    df[required].isna().sum().sum()
)

print(
    "Duplicate timestamps:",
    df["timestamp"].duplicated().sum()
)

# Verify target timestamp
expected_timestamp = (
    df["timestamp"] + pd.Timedelta(hours=1)
)

print(
    "Target timestamp mismatches:",
    (df["target_timestamp"] != expected_timestamp).sum()
)

# Verify next-hour target against original demand
original = pd.read_csv(INPUT_FILE)

original["timestamp"] = pd.to_datetime(
    original["timestamp"]
)

lookup = original.set_index("timestamp")["grid_load_mw"]

expected_target = (
    df["target_timestamp"].map(lookup)
)

target_match = np.isclose(
    df["target_next_hour"],
    expected_target,
    equal_nan=False
)

print(
    "Next-hour target mismatches:",
    (~target_match).sum()
)

print(
    "Chronologically sorted:",
    df["timestamp"].is_monotonic_increasing
)

print("\nSaved:", OUTPUT_FILE)

print("\nFirst five rows:")
print(
    df[
        [
            "timestamp",
            "target_timestamp",
            "target_hour",
            "target_day",
            "target_month",
            "target_next_hour"
        ]
    ].head()
)
