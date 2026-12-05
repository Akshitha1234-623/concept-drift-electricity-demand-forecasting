
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    Path(__file__).resolve().parent
    / "results"
    / "adwin_scenario_summary.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD ADWIN RESULTS
# ==========================================

print("Loading ADWIN detection results...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Model",
    "Drift_Type",
    "Severity",
    "Mean_Detection_Delay_Hours"
]

if not set(required_columns).issubset(df.columns):
    raise ValueError("Required columns are missing.")

# Convert delay to numeric
df["Mean_Detection_Delay_Hours"] = pd.to_numeric(
    df["Mean_Detection_Delay_Hours"],
    errors="coerce"
)


# ==========================================
# 3. DEFINE GRAPH ORDER
# ==========================================

models = [
    "Linear Regression",
    "Random Forest",
    "SVR",
    "XGBoost"
]

drift_types = [
    "Abrupt",
    "Gradual",
    "Incremental",
    "Recurring"
]

severities = [
    "Low",
    "Medium",
    "High"
]


# ==========================================
# 4. CREATE THREE-PANEL GRAPH
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 7),
    sharey=True
)

bar_width = 0.18

x = np.arange(len(models))

for ax, severity in zip(axes, severities):

    subset = df[
        df["Severity"] == severity
    ]

    for i, drift_type in enumerate(drift_types):

        pattern_data = subset[
            subset["Drift_Type"] == drift_type
        ].set_index("Model")

        values = (
            pattern_data["Mean_Detection_Delay_Hours"]
            .reindex(models)
        )

        positions = (
            x + (i - 1.5) * bar_width
        )

        bars = ax.bar(
            positions,
            values,
            width=bar_width,
            label=drift_type
        )

        # Display values above bars
        for bar, value in zip(bars, values):

            if pd.notna(value):

                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height(),
                    f"{value:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7
                )

    ax.set_title(
        f"{severity} Severity",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xticks(x)

    ax.set_xticklabels(
        models,
        rotation=25,
        ha="right"
    )

    ax.set_xlabel("ML Model")

    ax.grid(
        axis="y",
        alpha=0.3
    )

    ax.set_axisbelow(True)


# ==========================================
# 5. LABELS AND TITLE
# ==========================================

axes[0].set_ylabel(
    "Mean Detection Delay (Hours)",
    fontsize=11
)

fig.suptitle(
    "ADWIN Detection Delay Comparison Across "
    "Models, Drift Patterns and Severity Levels",
    fontsize=16,
    fontweight="bold"
)

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    title="Drift Pattern",
    loc="lower center",
    ncol=4,
    bbox_to_anchor=(0.5, -0.02)
)

plt.tight_layout(
    rect=[0, 0.08, 1, 0.92]
)


# ==========================================
# 6. SAVE GRAPH
# ==========================================

output_file = (
    OUTPUT_DIR
    / "adwin_detection_delay_comparison.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nDETECTION DELAY GRAPH CREATED!")
print("Saved at:", output_file)

print("\nNote:")
print("Missing bars indicate that no drift event was detected.")
