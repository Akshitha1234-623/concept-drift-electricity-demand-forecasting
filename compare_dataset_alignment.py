
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

old = pd.read_csv(
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_fixed.csv"
)

new = pd.read_csv(
    BASE_DIR / "01_Datasets"
    / "karnataka_feature_engineered_next_hour_calendar.csv"
)

old["timestamp"] = pd.to_datetime(old["timestamp"])
new["timestamp"] = pd.to_datetime(new["timestamp"])

print("OLD DATASET ROWS:", len(old))
print("NEW DATASET ROWS:", len(new))

print(
    "Same timestamps:",
    old["timestamp"].reset_index(drop=True).equals(
        new["timestamp"].reset_index(drop=True)
    )
)

print(
    "Same actual targets:",
    old["target_next_hour"].reset_index(drop=True).equals(
        new["target_next_hour"].reset_index(drop=True)
    )
)

print("\nOLD FIRST AND LAST TIMESTAMP:")
print(old["timestamp"].min(), old["timestamp"].max())

print("\nNEW FIRST AND LAST TIMESTAMP:")
print(new["timestamp"].min(), new["timestamp"].max())
