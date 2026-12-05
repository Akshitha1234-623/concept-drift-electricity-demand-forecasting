
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from river.drift import ADWIN


# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR
    / "05_Results"
    / "concept_drift_predictions_final.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_MODEL = "XGBoost"
SELECTED_SEVERITY = "High"


# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading data...")

df = pd.read_csv(INPUT_FILE)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"]
)

df = df.sort_values("target_timestamp")


# ==========================================
# 3. CALCULATE ORIGINAL BASELINE MAE
# ==========================================

baseline = df[
    [
        "target_timestamp",
        "Model",
        "Actual_Demand_MW",
        "Baseline_Prediction_MW"
    ]
].drop_duplicates(
    subset=["target_timestamp", "Model"]
)

baseline["Absolute_Error"] = np.abs(
    baseline["Actual_Demand_MW"]
    - baseline["Baseline_Prediction_MW"]
)

baseline_mae = (
    baseline.groupby("Model")["Absolute_Error"]
    .mean()
    .to_dict()
)


# ==========================================
# 4. SELECT MODEL AND SEVERITY
# ==========================================

selected = df[
    (df["Model"] == SELECTED_MODEL)
    & (df["Severity"] == SELECTED_SEVERITY)
]

drift_types = [
    "Abrupt",
    "Gradual",
    "Incremental",
    "Recurring"
]

if selected.empty:
    raise ValueError("Selected model or severity not found.")


# ==========================================
# 5. CREATE FOUR-PANEL GRAPH
# ==========================================

fig, axes = plt.subplots(
    2, 2,
    figsize=(17, 10)
)

axes = axes.flatten()

print("Generating ADWIN timeline...")


for ax, drift_type in zip(axes, drift_types):

    group = selected[
        selected["Drift_Type"] == drift_type
    ].sort_values(
        "target_timestamp"
    ).reset_index(drop=True)

    if group.empty:
        ax.set_title(f"{drift_type} - No data")
        continue

    timestamps = group["target_timestamp"]

    # Prediction error under synthetic drift
    errors = np.abs(
        group["Drifted_Demand_MW"].to_numpy()
        - group["Baseline_Prediction_MW"].to_numpy()
    )

    # Normalize using original baseline MAE
    normalized_errors = (
        errors / baseline_mae[SELECTED_MODEL]
    )

    # ======================================
    # 6. RUN ADWIN
    # ======================================

    detector = ADWIN()

    alarms = []

    for index, value in enumerate(normalized_errors):

        detector.update(float(value))

        if detector.drift_detected:
            alarms.append(index)

    # ======================================
    # 7. IDENTIFY DRIFT PERIODS
    # ======================================

    active = (
        group["Drift_Strength"].to_numpy() > 1e-12
    )

    starts = np.where(
        active & ~np.r_[False, active[:-1]]
    )[0]

    ends = np.where(
        active & ~np.r_[active[1:], False]
    )[0]

    for start, end in zip(starts, ends):

        ax.axvspan(
            timestamps.iloc[start],
            timestamps.iloc[end],
            color="orange",
            alpha=0.16,
            label="Synthetic drift period"
            if start == starts[0] else None
        )

        ax.axvline(
            timestamps.iloc[start],
            color="green",
            linestyle="--",
            linewidth=1.5,
            label="Drift onset"
            if start == starts[0] else None
        )

    # ======================================
    # 8. PLOT ERROR AND DETECTION POINTS
    # ======================================

    ax.plot(
        timestamps,
        normalized_errors,
        linewidth=1,
        color="steelblue",
        label="Normalized absolute error"
    )

    for i, alarm in enumerate(alarms):

        ax.axvline(
            timestamps.iloc[alarm],
            color="red",
            linestyle=":",
            linewidth=1.5,
            label="ADWIN detection"
            if i == 0 else None
        )

    ax.set_title(f"{drift_type} Drift", fontsize=13)

    ax.set_xlabel("Time")

    ax.set_ylabel(
        "Absolute Prediction Error / Baseline MAE"
    )

    ax.grid(
        True,
        alpha=0.25
    )

    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%b %d")
    )

    ax.tick_params(
        axis="x",
        rotation=30
    )

    ax.legend(
        fontsize=8,
        loc="upper left"
    )


# ==========================================
# 9. SAVE GRAPH
# ==========================================

fig.suptitle(
    f"ADWIN Drift Detection Timeline - "
    f"{SELECTED_MODEL} ({SELECTED_SEVERITY} Severity)",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout()

output_file = (
    OUTPUT_DIR
    / "adwin_detection_timeline.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nADWIN TIMELINE GRAPH CREATED!")
print("Saved at:", output_file)
