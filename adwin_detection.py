
from pathlib import Path

import numpy as np
import pandas as pd
from river.drift import ADWIN


# ==================================================
# 1. PATHS AND SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR
    / "05_Results"
    / "concept_drift_predictions_final.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "07_ADWIN_Drift_Detection"
    / "results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading concept drift predictions...")

df = pd.read_csv(INPUT_FILE)

df["target_timestamp"] = pd.to_datetime(
    df["target_timestamp"]
)

required_columns = [
    "target_timestamp",
    "Drift_Type",
    "Severity",
    "Drift_Strength",
    "Model",
    "Actual_Demand_MW",
    "Drifted_Demand_MW",
    "Baseline_Prediction_MW"
]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing required columns: {missing}"
    )

print("Dataset loaded:", df.shape)


# ==================================================
# 2. ADWIN DETECTION FUNCTION
# ==================================================

def run_adwin(error_values):

    detector = ADWIN()

    alarms = []

    for index, value in enumerate(error_values):

        detector.update(float(value))

        if detector.drift_detected:
            alarms.append(index)

    return alarms


# ==================================================
# 3. CALCULATE BASELINE MAE FOR EACH MODEL
# ==================================================

baseline_data = df[
    [
        "target_timestamp",
        "Model",
        "Actual_Demand_MW",
        "Baseline_Prediction_MW"
    ]
].drop_duplicates(
    subset=["target_timestamp", "Model"]
)

baseline_data["Baseline_Absolute_Error"] = (
    baseline_data["Actual_Demand_MW"]
    - baseline_data["Baseline_Prediction_MW"]
).abs()

baseline_mae = (
    baseline_data
    .groupby("Model")["Baseline_Absolute_Error"]
    .mean()
    .to_dict()
)

print("\nBaseline MAE calculated:")
for model, value in baseline_mae.items():
    print(f"{model}: {value:.4f}")


# ==================================================
# 4. INITIALIZE RESULT COLLECTIONS
# ==================================================

scenario_results = []
alarm_details = []
false_alarm_results = []


# ==================================================
# 5. PROCESS EACH MODEL'S BASELINE FALSE ALARMS
# ==================================================

print("\nCalculating baseline false alarms...")

for model_name, model_group in baseline_data.groupby("Model"):

    model_group = model_group.sort_values(
        "target_timestamp"
    ).reset_index(drop=True)

    mae = baseline_mae[model_name]

    if mae <= 0:
        raise ValueError(
            f"Invalid baseline MAE for {model_name}"
        )

    normalized_baseline_errors = (
        model_group["Baseline_Absolute_Error"].to_numpy()
        / mae
    )

    baseline_alarms = run_adwin(
        normalized_baseline_errors
    )

    observations = len(model_group)

    false_alarm_count = len(baseline_alarms)

    false_alarm_rate = (
        false_alarm_count / observations * 1000
        if observations else np.nan
    )

    false_alarm_results.append({

        "Model": model_name,
        "Baseline_Observations": observations,
        "False_Alarm_Count": false_alarm_count,
        "False_Alarm_Rate_Per_1000": false_alarm_rate

    })


# ==================================================
# 6. PROCESS DRIFT SCENARIOS
# ==================================================

print("\nRunning ADWIN on drift scenarios...")

group_columns = [
    "Model",
    "Drift_Type",
    "Severity"
]

for (model_name, drift_type, severity), group in (
    df.groupby(group_columns)
):

    print(
        f"Processing: {model_name} | "
        f"{drift_type} | {severity}"
    )

    group = (
        group.sort_values("target_timestamp")
        .reset_index(drop=True)
    )

    mae = baseline_mae[model_name]

    # Calculate normalized absolute prediction error
    normalized_errors = (
        (
            group["Drifted_Demand_MW"].to_numpy()
            - group["Baseline_Prediction_MW"].to_numpy()
        ).__abs__()
        / mae
    )

    # Run ADWIN
    alarms = run_adwin(normalized_errors)

    timestamps = group["target_timestamp"]

    # Identify active synthetic drift periods
    active = (
        group["Drift_Strength"].to_numpy() > 1e-12
    )

    onset_indices = np.where(
        active & ~np.r_[False, active[:-1]]
    )[0]

    end_indices = np.where(
        active & ~np.r_[active[1:], False]
    )[0]

    drift_events = list(
        zip(onset_indices, end_indices)
    )

    matched_alarms = set()

    detected_events = 0
    evaluated_events = 0

    delays_steps = []
    delays_hours = []

    event_records = []

    for event_number, (onset, end) in enumerate(
        drift_events, start=1
    ):

        detection_index = None

        # Incremental drift starts at the beginning
        # of the stream, without a stable pre-drift period.
        if drift_type == "Incremental":

            evaluation_status = "Not Evaluated"
            detection_status = "Not Evaluated"

        # First recurring event has insufficient
        # pre-drift observations.
        elif (
            drift_type == "Recurring"
            and event_number == 1
        ):

            evaluation_status = "Not Evaluated"
            detection_status = "Not Evaluated"

        else:

            evaluation_status = "Evaluated"
            evaluated_events += 1

            # Detection window ends before the next
            # drift event begins.
            if event_number < len(drift_events):

                detection_window_end = (
                    drift_events[event_number][0] - 1
                )

            else:

                detection_window_end = len(group) - 1

            matching = [
                alarm for alarm in alarms
                if onset <= alarm <= detection_window_end
                and alarm not in matched_alarms
            ]

            if matching:

                detection_index = matching[0]

                matched_alarms.add(detection_index)

                detected_events += 1

                detection_status = "Detected"

            else:

                detection_status = "Not Detected"

        # Calculate detection delay
        if detection_index is not None:

            detection_timestamp = timestamps.iloc[
                detection_index
            ]

            delay_steps = detection_index - onset

            delay_hours = (
                detection_timestamp - timestamps.iloc[onset]
            ).total_seconds() / 3600

            delays_steps.append(delay_steps)
            delays_hours.append(delay_hours)

        else:

            detection_timestamp = pd.NaT
            delay_steps = np.nan
            delay_hours = np.nan

        event_records.append({

            "Model": model_name,
            "Drift_Type": drift_type,
            "Severity": severity,
            "Drift_Event": event_number,
            "Evaluation_Status": evaluation_status,
            "Drift_Onset_Timestamp": timestamps.iloc[onset],
            "Detection_Status": detection_status,
            "Detection_Timestamp": detection_timestamp,
            "Detection_Delay_Steps": delay_steps,
            "Detection_Delay_Hours": delay_hours

        })

    alarm_details.extend(event_records)

    # Alarms not assigned to evaluated events
    unmatched_alarms = [
        alarm for alarm in alarms
        if alarm not in matched_alarms
    ]

    event_count = len(drift_events)

    scenario_results.append({

        "Model": model_name,
        "Drift_Type": drift_type,
        "Severity": severity,
        "Observations": len(group),

        "Drift_Event_Count": event_count,
        "Evaluated_Event_Count": evaluated_events,
        "Detected_Event_Count": detected_events,

        "Detection_Rate_Percent": (
            detected_events / evaluated_events * 100
            if evaluated_events else np.nan
        ),

        "Mean_Detection_Delay_Steps": (
            np.mean(delays_steps)
            if delays_steps else np.nan
        ),

        "Mean_Detection_Delay_Hours": (
            np.mean(delays_hours)
            if delays_hours else np.nan
        ),

        "Total_ADWIN_Alarms": len(alarms),
        "Unmatched_Alarms": len(unmatched_alarms)

    })


# ==================================================
# 7. SAVE RESULTS
# ==================================================

scenario_df = pd.DataFrame(scenario_results)

details_df = pd.DataFrame(alarm_details)

false_alarm_df = pd.DataFrame(false_alarm_results)

scenario_file = (
    OUTPUT_DIR / "adwin_scenario_summary.csv"
)

details_file = (
    OUTPUT_DIR / "adwin_detection_details.csv"
)

false_alarm_file = (
    OUTPUT_DIR / "adwin_false_alarm_summary.csv"
)

scenario_df.to_csv(scenario_file, index=False)

details_df.to_csv(details_file, index=False)

false_alarm_df.to_csv(false_alarm_file, index=False)


# ==================================================
# 8. FINAL SUMMARY
# ==================================================

print("\n" + "=" * 55)
print("ADWIN DETECTION ANALYSIS COMPLETED")
print("=" * 55)

print("\nScenario summary:")
print(scenario_df.to_string(index=False))

print("\nFalse alarm summary:")
print(false_alarm_df.to_string(index=False))

print("\nFiles saved successfully:")

print(scenario_file)
print(details_file)
print(false_alarm_file)

print("\nADWIN ANALYSIS COMPLETED!")
