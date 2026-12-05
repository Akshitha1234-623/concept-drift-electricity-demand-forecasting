
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path


# --------------------------------------------------
# 1. PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "05_Results"

INPUT_FILE = (
    RESULTS_DIR
    / "concept_drift_results_next_hour_calendar.csv"
)

OUTPUT_DIR = RESULTS_DIR / "next_hour_calendar_analysis"
OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# 2. LOAD RESULTS
# --------------------------------------------------

df = pd.read_csv(INPUT_FILE)

print("\nNEXT-HOUR CALENDAR DRIFT ANALYSIS")
print("---------------------------------")

print("Experiment rows:", len(df))
print("Missing values:", df.isna().sum().sum())


# --------------------------------------------------
# 3. CALCULATE ADDITIONAL METRICS
# --------------------------------------------------

df["Absolute_MAE_Change_Magnitude_MW"] = (
    df["Absolute_MAE_Increase_MW"].abs()
)

df["MAE_Increased"] = (
    df["Absolute_MAE_Increase_MW"] > 0
)


# --------------------------------------------------
# 4. ANALYSIS BY DRIFT TYPE
# --------------------------------------------------

drift_summary = (
    df.groupby("Drift_Type")
    .agg(
        Average_MAE=("MAE", "mean"),

        Average_Absolute_Increase_MW=(
            "Absolute_MAE_Increase_MW", "mean"
        ),

        Average_Absolute_Change_Magnitude_MW=(
            "Absolute_MAE_Change_Magnitude_MW", "mean"
        ),

        Average_Relative_Increase_Percent=(
            "Relative_MAE_Increase_Percent", "mean"
        ),

        Average_Wasserstein_Distance=(
            "Wasserstein_Distance", "mean"
        )
    )
    .reset_index()
    .sort_values(
        "Average_Relative_Increase_Percent",
        ascending=False
    )
)

drift_summary.to_csv(
    OUTPUT_DIR / "next_hour_drift_type_summary.csv",
    index=False
)


# --------------------------------------------------
# 5. ANALYSIS BY SEVERITY
# --------------------------------------------------

severity_order = ["Low", "Medium", "High"]

severity_summary = (
    df.groupby("Severity")
    .agg(
        Average_MAE=("MAE", "mean"),

        Average_Absolute_Increase_MW=(
            "Absolute_MAE_Increase_MW", "mean"
        ),

        Average_Relative_Increase_Percent=(
            "Relative_MAE_Increase_Percent", "mean"
        ),

        Average_Wasserstein_Distance=(
            "Wasserstein_Distance", "mean"
        )
    )
    .reindex(severity_order)
    .reset_index()
)

severity_summary.to_csv(
    OUTPUT_DIR / "next_hour_severity_summary.csv",
    index=False
)


# --------------------------------------------------
# 6. MODEL ROBUSTNESS ANALYSIS
# --------------------------------------------------

model_summary = (
    df.groupby("Model")
    .agg(
        Baseline_MAE=("Baseline_MAE", "first"),

        Average_Drift_MAE=("MAE", "mean"),

        Average_Absolute_Increase_MW=(
            "Absolute_MAE_Increase_MW", "mean"
        ),

        Average_Absolute_Change_Magnitude_MW=(
            "Absolute_MAE_Change_Magnitude_MW", "mean"
        ),

        Average_Relative_Increase_Percent=(
            "Relative_MAE_Increase_Percent", "mean"
        ),

        Scenarios_With_Increased_MAE=(
            "MAE_Increased", "sum"
        )
    )
    .reset_index()
    .sort_values(
        "Average_Relative_Increase_Percent"
    )
)

model_summary.to_csv(
    OUTPUT_DIR / "next_hour_model_robustness.csv",
    index=False
)


# --------------------------------------------------
# 7. SAVE DETAILED ANALYSIS
# --------------------------------------------------

df.to_csv(
    OUTPUT_DIR / "next_hour_detailed_analysis.csv",
    index=False
)


# --------------------------------------------------
# 8. PRINT SUMMARIES
# --------------------------------------------------

print("\nIMPACT BY DRIFT TYPE")
print("--------------------")

print(
    drift_summary.round(3).to_string(index=False)
)

print("\nIMPACT BY SEVERITY")
print("------------------")

print(
    severity_summary.round(3).to_string(index=False)
)

print("\nMODEL ROBUSTNESS")
print("----------------")

print(
    model_summary.round(3).to_string(index=False)
)


# --------------------------------------------------
# 9. GRAPH 1: DRIFT TYPE IMPACT
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    drift_summary["Drift_Type"],
    drift_summary["Average_Relative_Increase_Percent"]
)

plt.title("Impact of Drift Types on Forecasting Error")
plt.xlabel("Drift Type")
plt.ylabel("Average MAE Increase (%)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "next_hour_drift_type_impact.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 10. GRAPH 2: SEVERITY IMPACT
# --------------------------------------------------

plt.figure(figsize=(8, 5))

plt.bar(
    severity_summary["Severity"],
    severity_summary["Average_Relative_Increase_Percent"]
)

plt.title("Impact of Drift Severity on Forecasting Error")
plt.xlabel("Drift Severity")
plt.ylabel("Average MAE Increase (%)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "next_hour_severity_impact.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 11. GRAPH 3: MODEL ROBUSTNESS
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    model_summary["Model"],
    model_summary["Average_Relative_Increase_Percent"]
)

plt.title("Model Robustness Under Synthetic Concept Drift")
plt.xlabel("Machine Learning Model")
plt.ylabel("Average Relative MAE Increase (%)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "next_hour_model_robustness.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 12. GRAPH 4: ABSOLUTE ERROR CHANGE
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    model_summary["Model"],
    model_summary["Average_Absolute_Increase_MW"]
)

plt.title("Average Absolute MAE Increase by Model")
plt.xlabel("Machine Learning Model")
plt.ylabel("Average MAE Increase (MW)")

plt.xticks(rotation=15)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "next_hour_absolute_error_change.png",
    dpi=300
)

plt.close()


# --------------------------------------------------
# 13. FINAL SUMMARY
# --------------------------------------------------

print("\nKEY FINDINGS")
print("------------")

print(
    "Highest impact drift type:",
    drift_summary.iloc[0]["Drift_Type"]
)

print(
    "Highest impact severity:",
    severity_summary.loc[
        severity_summary[
            "Average_Relative_Increase_Percent"
        ].idxmax(),
        "Severity"
    ]
)

print(
    "Lowest relative degradation model:",
    model_summary.iloc[0]["Model"]
)

print(
    "Lowest baseline MAE model:",
    df.groupby("Model")["Baseline_MAE"]
    .first()
    .idxmin()
)

print("\nAnalysis files saved in:")
print(OUTPUT_DIR)

print("\nANALYSIS COMPLETED SUCCESSFULLY")
