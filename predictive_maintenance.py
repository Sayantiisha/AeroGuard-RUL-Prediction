
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/test_FD001_descriptive.csv")
RUL_PATH = Path("realtime_monitor_results.csv")
HEALTH_PATH = Path("engine_health_scores.csv")
ANOMALY_PATH = Path("sensor_anomaly_results.csv")

OUTPUT_PATH = Path("predictive_maintenance_results.csv")


def create_maintenance_plan():

    for path in [DATA_PATH, RUL_PATH, HEALTH_PATH, ANOMALY_PATH]:
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")

    rul_data = pd.read_csv(RUL_PATH)
    health_data = pd.read_csv(HEALTH_PATH)
    anomaly_data = pd.read_csv(ANOMALY_PATH)

    # Standardize engine ID
    health_data = health_data.rename(columns={
        "Engine ID": "engine",
        "Health Score": "health_score",
        "Health Status": "health_status"
    })

    # Latest RUL for every engine
    latest_rul = (
        rul_data.sort_values("cycle")
        .groupby("engine")
        .tail(1)
        [["engine", "cycle", "predicted_rul", "risk_status"]]
    )

    health = health_data[
        ["engine", "health_score", "health_status"]
    ].drop_duplicates("engine")

    anomalies = anomaly_data[
        ["engine", "anomaly_count", "anomaly_percentage", "anomaly_status"]
    ].drop_duplicates("engine")

    # Merge all engine information
    final = latest_rul.merge(health, on="engine", how="left")
    final = final.merge(anomalies, on="engine", how="left")

    final["health_score"] = final["health_score"].fillna(0)
    final["anomaly_count"] = final["anomaly_count"].fillna(0)
    final["anomaly_percentage"] = final["anomaly_percentage"].fillna(0)
    final["anomaly_status"] = final["anomaly_status"].fillna("Unknown")

    def maintenance_decision(row):

        rul = row["predicted_rul"]
        score = row["health_score"]
        anomaly = row["anomaly_status"]
        risk = row["risk_status"]

        if (
            rul <= 30
            or score < 40
            or anomaly == "Critical"
            or risk == "Critical"
        ):
            return pd.Series([
                "Immediate Maintenance",
                "Critical",
                "Inspect engine and investigate abnormal sensors immediately"
            ])

        elif (
            rul <= 60
            or score < 60
            or anomaly == "Warning"
            or risk == "Warning"
        ):
            return pd.Series([
                "Schedule Maintenance",
                "Warning",
                "Inspect sensors and schedule preventive maintenance"
            ])

        elif rul <= 100 or score < 75:
            return pd.Series([
                "Preventive Inspection",
                "Monitor",
                "Increase monitoring frequency and inspect engine condition"
            ])

        else:
            return pd.Series([
                "No Immediate Maintenance",
                "Normal",
                "Continue routine monitoring"
            ])

    final[
        ["maintenance_decision", "maintenance_priority", "recommendation"]
    ] = final.apply(maintenance_decision, axis=1)

    priority_order = {
        "Critical": 0,
        "Warning": 1,
        "Monitor": 2,
        "Normal": 3
    }

    final["_priority"] = final["maintenance_priority"].map(priority_order)

    final = final.sort_values(
        ["_priority", "predicted_rul"]
    ).drop(columns="_priority")

    final.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 65)
    print("AEROGUARD - PREDICTIVE MAINTENANCE")
    print("=" * 65)

    print("\nMaintenance Summary:")
    print(final["maintenance_decision"].value_counts())

    print("\nPriority Summary:")
    print(final["maintenance_priority"].value_counts())

    print("\nEngine-wise Maintenance Recommendations:")
    print(final.to_string(index=False))

    print(f"\nResults saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    create_maintenance_plan()
