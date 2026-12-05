
import json
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor
from scipy.stats import wasserstein_distance


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = (
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_next_hour_calendar.csv"
)

OUTPUT_DIR = BASE_DIR / "05_Results"
MODEL_DIR = BASE_DIR / "03_Models" / "drift_final"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_RATIO = 0.80

FEATURES = [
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

SEVERITY_LEVELS = {
    "Low": 0.05,
    "Medium": 0.10,
    "High": 0.20
}


# ==================================================
# 2. LOAD AND VALIDATE DATASET
# ==================================================

df = pd.read_csv(DATA_FILE)

df["timestamp"] = pd.to_datetime(df["timestamp"])
df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"]
)

df = df.sort_values("timestamp").reset_index(drop=True)

print("\nFINAL CONCEPT DRIFT EXPERIMENT")
print("================================")

print("Dataset shape:", df.shape)

assert df["timestamp"].is_monotonic_increasing
assert not df["timestamp"].duplicated().any()
assert not df[FEATURES + ["target_next_hour"]].isna().any().any()

X = df[FEATURES]
y = df["target_next_hour"]


# ==================================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==================================================

split_index = int(len(df) * TRAIN_RATIO)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

test_timestamps = df["timestamp"].iloc[split_index:]
target_timestamps = df["target_timestamp"].iloc[split_index:]

print("\nDATA SPLIT")
print("----------")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

print("Training start:", df["timestamp"].iloc[0])
print("Training end:", df["timestamp"].iloc[split_index - 1])

print("Testing start:", test_timestamps.iloc[0])
print("Testing end:", test_timestamps.iloc[-1])


# ==================================================
# 4. DEFINE MACHINE LEARNING MODELS
# ==================================================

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
        random_state=RANDOM_STATE,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# ==================================================
# 5. TRAIN MODELS AND FREEZE PREDICTIONS
# ==================================================

baseline_predictions = {}
baseline_metrics = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    baseline_predictions[name] = predictions

    baseline_metrics[name] = {
        "Baseline_MAE": mean_absolute_error(
            y_test, predictions
        ),
        "Baseline_RMSE": np.sqrt(
            mean_squared_error(y_test, predictions)
        ),
        "Baseline_R2": r2_score(
            y_test, predictions
        )
    }

    model_file = MODEL_DIR / (
        name.lower().replace(" ", "_") + ".joblib"
    )

    joblib.dump(model, model_file)

    print(
        "Baseline MAE:",
        round(baseline_metrics[name]["Baseline_MAE"], 3)
    )


# ==================================================
# 6. DEFINE DRIFT PATTERNS
# ==================================================

n = len(X_test)

position = np.linspace(0, 1, n)

drift_patterns = {

    "Abrupt": (
        position >= 0.5
    ).astype(float),

    "Gradual": np.clip(
        (position - 0.4) / 0.2,
        0,
        1
    ),

    "Incremental": position,

    "Recurring": (
        np.sin(2 * np.pi * 4 * position) > 0
    ).astype(float)

}


# ==================================================
# 7. PREPARE TEMPERATURE EFFECT
# ==================================================

temperature_mean = X_train["temperature_c"].mean()
temperature_std = X_train["temperature_c"].std()

if temperature_std == 0:
    raise ValueError("Training temperature standard deviation is zero.")

temperature_z = (
    X_test["temperature_c"] - temperature_mean
) / temperature_std

temperature_effect = (
    temperature_z.to_numpy() * y_train.std()
)


# ==================================================
# 8. RUN ALL DRIFT EXPERIMENTS
# ==================================================

results = []
detailed_predictions = []

for drift_name, drift_strength in drift_patterns.items():

    print(f"\nDRIFT TYPE: {drift_name}")

    for severity_name, severity_value in SEVERITY_LEVELS.items():

        drifted_y = (
            y_test.to_numpy()
            + severity_value
            * temperature_effect
            * drift_strength
        )

        if not np.isfinite(drifted_y).all():
            raise ValueError("Non-finite synthetic target values found.")

        if (drifted_y < 0).any():
            raise ValueError("Negative synthetic demand detected.")

        wasserstein = wasserstein_distance(
            y_test.to_numpy(),
            drifted_y
        )

        for model_name, predictions in baseline_predictions.items():

            mae = mean_absolute_error(
                drifted_y, predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    drifted_y, predictions
                )
            )

            r2 = r2_score(
                drifted_y, predictions
            )

            baseline_mae = baseline_metrics[
                model_name
            ]["Baseline_MAE"]

            absolute_increase = mae - baseline_mae

            relative_increase = (
                absolute_increase / baseline_mae
            ) * 100

            results.append({

                "Drift_Type": drift_name,
                "Severity": severity_name,
                "Severity_Value": severity_value,
                "Model": model_name,
                "Drift_Strength_Avg": np.mean(drift_strength),
                "MAE": mae,
                "RMSE": rmse,
                "R2": r2,
                "Baseline_MAE": baseline_mae,
                "Absolute_MAE_Increase_MW": absolute_increase,
                "Relative_MAE_Increase_Percent": relative_increase,
                "Wasserstein_Distance": wasserstein

            })

            # Save individual predictions for auditing
            scenario = pd.DataFrame({

                "timestamp": test_timestamps.to_numpy(),
                "target_timestamp": target_timestamps.to_numpy(),
                "Drift_Type": drift_name,
                "Severity": severity_name,
                "Severity_Value": severity_value,
                "Drift_Strength": drift_strength,
                "Model": model_name,
                "Actual_Demand_MW": y_test.to_numpy(),
                "Drifted_Demand_MW": drifted_y,
                "Baseline_Prediction_MW": predictions

            })

            detailed_predictions.append(scenario)

        print(f"  {severity_name} severity completed")


# ==================================================
# 9. CREATE RESULT DATAFRAMES
# ==================================================

results_df = pd.DataFrame(results)

predictions_df = pd.concat(
    detailed_predictions,
    ignore_index=True
)

baseline_rows = []

for model_name, metrics in baseline_metrics.items():

    baseline_rows.append({
        "Model": model_name,
        "MAE": metrics["Baseline_MAE"],
        "RMSE": metrics["Baseline_RMSE"],
        "R2": metrics["Baseline_R2"]
    })

baseline_df = pd.DataFrame(baseline_rows)


# ==================================================
# 10. STRONG VALIDATION
# ==================================================

expected_rows = (
    len(drift_patterns)
    * len(SEVERITY_LEVELS)
    * len(models)
)

assert len(results_df) == expected_rows

assert not results_df.duplicated(
    ["Drift_Type", "Severity", "Model"]
).any()

assert len(predictions_df) == (
    expected_rows * len(X_test)
)

assert np.isfinite(
    results_df.select_dtypes(include=np.number).to_numpy()
).all()

assert not predictions_df.isna().any().any()

assert (predictions_df["Drifted_Demand_MW"] >= 0).all()

for drift_name, strength in drift_patterns.items():
    assert np.isclose(
        np.mean(strength), 0.5, atol=0.002
    )


# ==================================================
# 11. SAVE OUTPUT FILES
# ==================================================

results_file = (
    OUTPUT_DIR / "concept_drift_results_final.csv"
)

baseline_file = (
    OUTPUT_DIR / "baseline_metrics_final.csv"
)

predictions_file = (
    OUTPUT_DIR / "concept_drift_predictions_final.csv"
)

config_file = (
    OUTPUT_DIR / "concept_drift_experiment_config.json"
)

results_df.to_csv(results_file, index=False)
baseline_df.to_csv(baseline_file, index=False)
predictions_df.to_csv(predictions_file, index=False)


# ==================================================
# 12. SAVE EXPERIMENT CONFIGURATION
# ==================================================

configuration = {

    "dataset": DATA_FILE.name,

    "dataset_rows": len(df),

    "training_rows": len(X_train),

    "testing_rows": len(X_test),

    "train_ratio": TRAIN_RATIO,

    "random_state": RANDOM_STATE,

    "features": FEATURES,

    "target": "target_next_hour",

    "models": [
        "Linear Regression",
        "SVR",
        "Random Forest",
        "XGBoost"
    ],

    "drift_patterns": [
        "Abrupt",
        "Gradual",
        "Incremental",
        "Recurring"
    ],

    "severity_levels": SEVERITY_LEVELS,

    "drift_formula": (
        "Y_drift = Y_original + severity * "
        "training_target_std * standardized_temperature "
        "* drift_strength"
    ),

    "evaluation": [
        "MAE",
        "RMSE",
        "R2",
        "Wasserstein Distance",
        "Absolute MAE Increase",
        "Relative MAE Increase"
    ],

    "adaptation": (
        "Frozen models; no retraining during drift experiments"
    )

}

with open(config_file, "w", encoding="utf-8") as file:
    json.dump(configuration, file, indent=4)


# ==================================================
# 13. FINAL VALIDATION OUTPUT
# ==================================================

print("\nFINAL EXPERIMENT VALIDATION")
print("===========================")

print("Expected experiment rows:", expected_rows)
print("Actual experiment rows:", len(results_df))

print("Detailed prediction rows:", len(predictions_df))

print(
    "Missing result values:",
    results_df.isna().sum().sum()
)

print(
    "Negative synthetic demand:",
    (predictions_df["Drifted_Demand_MW"] < 0).sum()
)

print(
    "Duplicate experiment combinations:",
    results_df.duplicated(
        ["Drift_Type", "Severity", "Model"]
    ).sum()
)

print("\nBASELINE MODEL PERFORMANCE")
print("--------------------------")

print(baseline_df.round(4).to_string(index=False))

print("\nFILES SAVED")
print("-----------")

print(results_file)
print(baseline_file)
print(predictions_file)
print(config_file)

print("\nFINAL CONCEPT DRIFT EXPERIMENT COMPLETED SUCCESSFULLY")
