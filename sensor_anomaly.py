
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

DATA_PATH = "data/test_FD001_descriptive.csv"

df = pd.read_csv(DATA_PATH)

# Actual sensor columns (exclude engine, cycle, operating settings and RUL)
exclude_cols = {"engine", "cycle", "op_setting_1", "op_setting_2", "op_setting_3", "RUL"}

sensor_cols = [
    col for col in df.select_dtypes(include=np.number).columns
    if col not in exclude_cols
]

if not sensor_cols:
    raise ValueError("No numeric sensor columns found.")

results = []

for sensor in sensor_cols:
    detector = IsolationForest(
        contamination=0.05,
        random_state=42
    )

    predictions = detector.fit_predict(df[[sensor]])

    temp = df[["engine", "cycle"]].copy()
    temp["sensor"] = sensor
    temp["sensor_value"] = df[sensor]
    temp["anomaly"] = np.where(predictions == -1, 1, 0)

    results.append(temp)

details = pd.concat(results, ignore_index=True)

summary = (
    details.groupby("engine")
    .agg(
        total_readings=("anomaly", "count"),
        anomaly_count=("anomaly", "sum")
    )
    .reset_index()
)

summary["anomaly_percentage"] = (
    summary["anomaly_count"] / summary["total_readings"] * 100
)

summary["anomaly_status"] = np.select(
    [
        summary["anomaly_percentage"] >= 10,
        summary["anomaly_percentage"] >= 5
    ],
    ["Critical", "Warning"],
    default="Normal"
)

summary.to_csv("sensor_anomaly_results.csv", index=False)
details.to_csv("sensor_anomaly_details.csv", index=False)

print("\nSENSOR ANOMALY DETECTION COMPLETED")
print("\nEngine-wise Results:")
print(summary.head(20).to_string(index=False))

print("\nOverall Anomaly Status:")
print(summary["anomaly_status"].value_counts())

print("\nMost Frequently Anomalous Sensors:")
print(
    details.groupby("sensor")["anomaly"]
    .sum()
    .sort_values(ascending=False)
    .head(10)
)

print("\nSaved: sensor_anomaly_results.csv")
print("Saved: sensor_anomaly_details.csv")
