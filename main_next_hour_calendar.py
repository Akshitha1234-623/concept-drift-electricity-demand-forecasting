
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_next_hour_calendar.csv"
)

OLD_DATA_FILE = (
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_fixed.csv"
)

OUTPUT_DIR = BASE_DIR / "05_Results"
MODEL_DIR = BASE_DIR / "03_Models" / "next_hour_calendar"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_FILE)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"]
)

print("\nNEXT-HOUR CALENDAR MODEL TRAINING")
print("---------------------------------")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 3. FEATURES AND TARGET
# --------------------------------------------------

features = [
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
    "load_lag_168"
]

X = df[features]
y = df["target_next_hour"]


# --------------------------------------------------
# 4. CHRONOLOGICAL 80:20 SPLIT
# --------------------------------------------------

split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print(
    "Training period:",
    df["timestamp"].iloc[0],
    "to",
    df["timestamp"].iloc[split_index - 1]
)

print(
    "Testing period:",
    df["timestamp"].iloc[split_index],
    "to",
    df["timestamp"].iloc[-1]
)


# --------------------------------------------------
# 5. DEFINE MODELS
# --------------------------------------------------

models = {

    "Linear Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ]),

    "SVR": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVR(
            kernel="rbf",
            C=10,
            epsilon=0.1
        ))
    ]),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}


# --------------------------------------------------
# 6. TRAIN AND EVALUATE
# --------------------------------------------------

results = []
prediction_data = pd.DataFrame({
    "timestamp": df["timestamp"].iloc[split_index:].values,
    "target_timestamp": df["target_timestamp"].iloc[split_index:].values,
    "Actual": y_test.values
})

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    prediction_data[name] = predictions

    # Save trained model
    model_file = MODEL_DIR / (
        name.lower().replace(" ", "_") + ".joblib"
    )

    joblib.dump(model, model_file)

    print("MAE:", round(mae, 3))
    print("RMSE:", round(rmse, 3))
    print("R2:", round(r2, 5))
    print("Saved model:", model_file.name)


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

results_file = (
    OUTPUT_DIR / "baseline_results_next_hour_calendar.csv"
)

predictions_file = (
    OUTPUT_DIR / "baseline_predictions_next_hour_calendar.csv"
)

results_df.to_csv(results_file, index=False)
prediction_data.to_csv(predictions_file, index=False)


# --------------------------------------------------
# 8. COMPARE OLD AND NEW BASELINE
# --------------------------------------------------

old_results_file = OUTPUT_DIR / "baseline_results.csv"

if old_results_file.exists():

    old_results = pd.read_csv(old_results_file)

    comparison = old_results.merge(
        results_df,
        on="Model",
        suffixes=("_Old", "_New")
    )

    comparison["MAE_Change"] = (
        comparison["MAE_New"] - comparison["MAE_Old"]
    )

    comparison["MAE_Improvement_Percent"] = (
        (comparison["MAE_Old"] - comparison["MAE_New"])
        / comparison["MAE_Old"] * 100
    )

    comparison_file = (
        OUTPUT_DIR / "baseline_calendar_comparison.csv"
    )

    comparison.to_csv(comparison_file, index=False)

    print("\nOLD VS NEW BASELINE COMPARISON")
    print("--------------------------------")
    print(comparison[[
        "Model",
        "MAE_Old",
        "MAE_New",
        "MAE_Improvement_Percent"
    ]].to_string(index=False))

    print("\nComparison saved:", comparison_file)


# --------------------------------------------------
# 9. FINAL OUTPUT
# --------------------------------------------------

print("\nNEW BASELINE RESULTS")
print("--------------------")
print(results_df.to_string(index=False))

print("\nResults saved:", results_file)
print("Predictions saved:", predictions_file)
print("Models saved in:", MODEL_DIR)

print("\nTRAINING COMPLETED SUCCESSFULLY")
