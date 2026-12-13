
import pandas as pd
import numpy as np


def calculate_engine_health(df, predicted_rul=None):

    df = df.copy()

    sensor_columns = [
        "Fan inlet temperature (°R)",
        "LPC outlet temperature (°R)",
        "HPC outlet temperature (°R)",
        "LPT outlet temperature (°R)",
        "HPC outlet pressure (psia)",
        "Physical core speed (rpm)",
        "Physical fan speed (rpm)"
    ]

    available_sensors = [
        col for col in sensor_columns if col in df.columns
    ]

    if not available_sensors:
        raise ValueError("No supported sensor columns found.")

    latest = df.sort_values("cycle").iloc[-1]

    # Sensor anomaly score using rolling deviation
    anomaly_scores = []

    for sensor in available_sensors:

        values = pd.to_numeric(
            df[sensor], errors="coerce"
        ).dropna()

        if len(values) < 5:
            continue

        baseline = values.median()
        spread = values.std()

        if spread == 0 or pd.isna(spread):
            score = 0
        else:
            score = abs(values.iloc[-1] - baseline) / spread

        anomaly_scores.append(min(score / 4, 1))

    sensor_risk = (
        np.mean(anomaly_scores) * 100
        if anomaly_scores else 0
    )

    # RUL risk
    if predicted_rul is None:
        predicted_rul = latest.get("RUL", 100)

    predicted_rul = max(float(predicted_rul), 0)

    if predicted_rul > 100:
        rul_risk = 0
    elif predicted_rul > 50:
        rul_risk = 25
    elif predicted_rul > 20:
        rul_risk = 60
    else:
        rul_risk = 100

    # Cycle progression risk
    max_cycle = df["cycle"].max()
    cycle_risk = min((max_cycle / 300) * 100, 100)

    # Combined health score
    total_risk = (
        0.50 * rul_risk
        + 0.35 * sensor_risk
        + 0.15 * cycle_risk
    )

    health_score = round(
        max(0, min(100, 100 - total_risk)), 2
    )

    if health_score >= 80:
        status = "Healthy"
        recommendation = "Continue normal monitoring."

    elif health_score >= 60:
        status = "Monitor"
        recommendation = "Increase sensor monitoring frequency."

    elif health_score >= 40:
        status = "Warning"
        recommendation = "Schedule maintenance inspection."

    else:
        status = "Critical"
        recommendation = "Immediate maintenance inspection required."

    return {
        "Engine ID": int(latest["engine"]),
        "Current Cycle": int(latest["cycle"]),
        "Predicted RUL": round(predicted_rul, 2),
        "Sensor Risk": round(sensor_risk, 2),
        "RUL Risk": round(rul_risk, 2),
        "Cycle Risk": round(cycle_risk, 2),
        "Health Score": health_score,
        "Health Status": status,
        "Recommendation": recommendation
    }


if __name__ == "__main__":

    data = pd.read_csv(
        "data/test_FD001_descriptive.csv"
    )

    results = []

    model = None
    scaler = None
    features = None

    try:
        import joblib

        model = joblib.load("improved_rul_model.pkl")
        scaler = joblib.load("improved_scaler.pkl")
        features = joblib.load("improved_rul_features.pkl")

    except FileNotFoundError:
        print("Improved model files not found.")
        raise

    for engine_id in sorted(data["engine"].unique()):

        engine_data = data[
            data["engine"] == engine_id
        ].sort_values("cycle").copy()

        engine_data["temperature_difference"] = (
            engine_data["HPC outlet temperature (°R)"]
            - engine_data["LPC outlet temperature (°R)"]
        )

        grouped = engine_data.groupby("engine")

        engine_data["HPC_temperature_rolling_mean"] = (
            grouped["HPC outlet temperature (°R)"]
            .transform(lambda x: x.rolling(3, min_periods=3).mean())
        )

        engine_data["HPC_temperature_rolling_std"] = (
            grouped["HPC outlet temperature (°R)"]
            .transform(lambda x: x.rolling(3, min_periods=3).std())
        )

        engine_data["HPC_temperature_rolling_5"] = (
            grouped["HPC outlet temperature (°R)"]
            .transform(lambda x: x.rolling(5, min_periods=5).mean())
        )

        engine_data["LPC_temperature_rolling_mean"] = (
            grouped["LPC outlet temperature (°R)"]
            .transform(lambda x: x.rolling(5, min_periods=5).mean())
        )

        engine_data["HPC_temperature_trend"] = (
            grouped["HPC outlet temperature (°R)"]
            .transform(lambda x: x.diff())
        )

        engine_data["cycle_temperature_interaction"] = (
            engine_data["cycle"]
            * engine_data["temperature_difference"]
        )

        engine_data = engine_data.dropna(
            subset=features
        )

        if engine_data.empty:
            continue

        latest_features = engine_data[features].iloc[[-1]]

        predicted_rul = max(
            0,
            model.predict(scaler.transform(latest_features))[0]
        )

        result = calculate_engine_health(
            engine_data,
            predicted_rul
        )

        results.append(result)

    output = pd.DataFrame(results)

    output.to_csv(
        "engine_health_scores.csv",
        index=False
    )

    print("\nENGINE HEALTH SCORE RESULTS")
    print(output.head(10).to_string(index=False))

    print("\nSTATUS SUMMARY")
    print(output["Health Status"].value_counts())

    print("\nSaved: engine_health_scores.csv")
