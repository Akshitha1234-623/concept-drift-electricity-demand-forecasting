
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ==========================================
# 1. PATHS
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
# 2. LOAD RESULTS
# ==========================================

print("Loading ADWIN scenario results...")

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "Model",
    "Drift_Type",
    "Severity",
    "Detection_Rate_Percent"
]

if not set(required_columns).issubset(df.columns):
    raise ValueError("Required columns are missing.")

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
# 3. CREATE HEATMAPS
# ==========================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(19, 6)
)

for ax, severity in zip(axes, severities):

    subset = df[
        df["Severity"] == severity
    ]

    heatmap_data = subset.pivot(
        index="Model",
        columns="Drift_Type",
        values="Detection_Rate_Percent"
    )

    heatmap_data = heatmap_data.reindex(
        index=models,
        columns=drift_types
    )

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".1f",
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        linewidths=0.5,
        linecolor="white",
        cbar=(severity == "High"),
        cbar_kws={
            "label": "Detection Rate (%)"
        },
        ax=ax
    )

    ax.set_title(
        f"{severity} Severity",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Drift Pattern")
    ax.set_ylabel("ML Model")

    ax.tick_params(
        axis="x",
        rotation=30
    )

    ax.tick_params(
        axis="y",
        rotation=0
    )


# ==========================================
# 4. MAIN TITLE
# ==========================================

fig.suptitle(
    "ADWIN Drift Detection Rate Across Models, "
    "Drift Patterns and Severity Levels",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.92]
)


# ==========================================
# 5. SAVE GRAPH
# ==========================================

output_file = (
    OUTPUT_DIR
    / "adwin_detection_rate_heatmap.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nDETECTION RATE HEATMAP CREATED!")
print("Saved at:", output_file)
