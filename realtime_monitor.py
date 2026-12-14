
import time
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/test_FD001_descriptive.csv")
MODEL_PATH = Path("improved_rul_model.pkl")
SCALER_PATH = Path("improved_scaler.pkl")
FEATURES_PATH = Path("improved_rul_features.pkl")

OUTPUT_PATH = Path("realtime_monitor_results.csv")


def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    features = joblib.load(FEATURES_PATH)
    return model, scaler, features


def engineer_features(engine_data):
    data = engine_data.copy()
    data = data.sort_values("cycle").reset_index(drop=True)

    data["temperature_difference"] = (
        data["HPC outlet temperature (°R)"]
        - data["LPC outlet temperature (°R)"]
    )

    data["HPC_temperature_rolling_mean"] = (
        data["HPC outlet temperature (°R)"]
        .rolling(window=3, min_periods=1)
        .mean()
    )

    data["HPC_temperature_rolling_std"] = (
        data["HPC outlet temperature (°R)"]
        .rolling(window=3, min_periods=1)
        .std()
        .fillna(0)
    )

    data["HPC_temperature_rolling_5"] = (
        data["HPC outlet temperature (°R)"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    data["LPC_temperature_rolling_mean"] = (
        data["LPC outlet temperature (°R)"]
        .rolling(window=5, min_periods=1)
        .mean()
    )

    data["HPC_temperature_trend"] = (
        data["HPC outlet temperature (°R)"].diff().fillna(0)
    )

    # data["cycle_temperature_interaction"] = (
    #     data["cycle"]
    #     * data["HPC outlet temperature (°R)"]
    # )
    data["cycle_temperature_interaction"] = (
    data["cycle"] * data["temperature_difference"]
    )

    return data


def predict_rul(model, scaler, features, row):
    X = row[features]
    X_scaled = scaler.transform(X)
    prediction = model.predict(X_scaled)[0]
    return max(0, float(prediction))


def classify_risk(rul):
    if rul <= 30:
        return "Critical", "Immediate inspection required"
    elif rul <= 60:
        return "Warning", "Schedule maintenance soon"
    else:
        return "Normal", "Continue routine monitoring"


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    model, scaler, features = load_artifacts()

    df = pd.read_csv(DATA_PATH)

    if "engine" not in df.columns or "cycle" not in df.columns:
        raise ValueError("Dataset must contain engine and cycle columns.")

    engine_ids = sorted(df["engine"].unique())

    print("\n" + "=" * 65)
    print("       AEROGUARD - REAL-TIME ENGINE MONITORING")
    print("=" * 65)

    print(f"Total engines: {len(engine_ids)}")
    print("Simulation started...\n")

    records = []

    # Simulate sensor readings cycle by cycle
    for engine_id in engine_ids:

        engine_data = df[df["engine"] == engine_id].copy()
        engine_data = engineer_features(engine_data)

        print(f"\nMonitoring Engine {int(engine_id)}")
        print("-" * 65)

        for _, row in engine_data.iterrows():

            rul = predict_rul(
                model,
                scaler,
                features,
                row.to_frame().T
            )

            risk, recommendation = classify_risk(rul)

            record = {
                "engine": int(engine_id),
                "cycle": int(row["cycle"]),
                "predicted_rul": round(rul, 2),
                "risk_status": risk,
                "maintenance_alert": recommendation
            }

            records.append(record)

            print(
                f"Engine: {int(engine_id):03d} | "
                f"Cycle: {int(row['cycle']):03d} | "
                f"Predicted RUL: {rul:.2f} | "
                f"Risk: {risk}"
            )

            # Short delay to simulate incoming readings
            time.sleep(0.02)

    results = pd.DataFrame(records)
    results.to_csv(OUTPUT_PATH, index=False)

    print("\n" + "=" * 65)
    print("REAL-TIME MONITORING COMPLETED")
    print("=" * 65)

    print("\nRisk Summary:")
    print(results["risk_status"].value_counts())

    print("\nLatest Engine Status:")
    latest = (
        results.sort_values("cycle")
        .groupby("engine")
        .tail(1)
        .sort_values("engine")
    )

    print(latest.to_string(index=False))

    print(f"\nResults saved to: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
