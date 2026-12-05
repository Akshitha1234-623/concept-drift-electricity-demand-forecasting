
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# ==========================================
# 1. PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    Path(__file__).resolve().parent
    / "results"
    / "adwin_false_alarm_summary.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading false alarm results...")

df = pd.read_csv(INPUT_FILE)

models = [
    "Linear Regression",
    "Random Forest",
    "SVR",
    "XGBoost"
]

df = df.set_index("Model").reindex(models).reset_index()


# ==========================================
# 3. CREATE BAR CHART
# ==========================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5)
)

# False alarm count
bars1 = axes[0].bar(
    df["Model"],
    df["False_Alarm_Count"]
)

axes[0].set_title(
    "False Alarm Count",
    fontweight="bold"
)

axes[0].set_ylabel("Number of False Alarms")

axes[0].set_xlabel("ML Model")

axes[0].grid(axis="y", alpha=0.3)

axes[0].set_axisbelow(True)

axes[0].tick_params(
    axis="x",
    rotation=20
)

for bar in bars1:

    axes[0].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{int(bar.get_height())}",
        ha="center",
        va="bottom"
    )


# False alarm rate
bars2 = axes[1].bar(
    df["Model"],
    df["False_Alarm_Rate_Per_1000"]
)

axes[1].set_title(
    "False Alarm Rate",
    fontweight="bold"
)

axes[1].set_ylabel("False Alarms per 1000 Observations")

axes[1].set_xlabel("ML Model")

axes[1].grid(axis="y", alpha=0.3)

axes[1].set_axisbelow(True)

axes[1].tick_params(
    axis="x",
    rotation=20
)

for bar in bars2:

    axes[1].text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{bar.get_height():.3f}",
        ha="center",
        va="bottom"
    )


# ==========================================
# 4. TITLE
# ==========================================

fig.suptitle(
    "ADWIN False Alarm Comparison Across ML Models",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()


# ==========================================
# 5. SAVE GRAPH
# ==========================================

output_file = (
    OUTPUT_DIR
    / "adwin_false_alarm_comparison.png"
)

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nFALSE ALARM GRAPH CREATED!")
print("Saved at:", output_file)
