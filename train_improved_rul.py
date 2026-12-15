

import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==================================================
# CONFIGURATION
# ==================================================

RUL_CAP = 125

FEATURES = [
    "cycle",
    "Fan inlet temperature (°R)",
    "LPC outlet temperature (°R)",
    "HPC outlet temperature (°R)",
    "temperature_difference",
    "HPC_temperature_rolling_mean",
    "HPC_temperature_rolling_std",
    "HPC_temperature_rolling_5",
    "LPC_temperature_rolling_mean",
    "HPC_temperature_trend",
    "cycle_temperature_interaction"
]


# ==================================================
# FEATURE ENGINEERING
# ==================================================

def prepare_features(df):
    df = df.copy()
    df = df.sort_values(["engine", "cycle"]).copy()

    grouped = df.groupby("engine")

    df["temperature_difference"] = (
        df["HPC outlet temperature (°R)"]
        - df["LPC outlet temperature (°R)"]
    )

    df["HPC_temperature_rolling_mean"] = (
        grouped["HPC outlet temperature (°R)"]
        .transform(lambda x: x.rolling(3, min_periods=3).mean())
    )

    df["HPC_temperature_rolling_std"] = (
        grouped["HPC outlet temperature (°R)"]
        .transform(lambda x: x.rolling(3, min_periods=3).std())
    )

    df["HPC_temperature_rolling_5"] = (
        grouped["HPC outlet temperature (°R)"]
        .transform(lambda x: x.rolling(5, min_periods=5).mean())
    )

    df["LPC_temperature_rolling_mean"] = (
        grouped["LPC outlet temperature (°R)"]
        .transform(lambda x: x.rolling(5, min_periods=5).mean())
    )

    df["HPC_temperature_trend"] = (
        grouped["HPC outlet temperature (°R)"]
        .transform(lambda x: x.diff())
    )

    df["cycle_temperature_interaction"] = (
        df["cycle"] * df["temperature_difference"]
    )

    return df.dropna(subset=FEATURES).copy()


# ==================================================
# LOAD DATA
# ==================================================

print("\nLoading FD001 datasets...")

train = prepare_features(
    pd.read_csv("data/train_FD001_descriptive.csv")
)

test = prepare_features(
    pd.read_csv("data/test_FD001_descriptive.csv")
)

X_train = train[FEATURES]
X_test = test[FEATURES]

y_train_original = train["RUL"]
y_test_original = test["RUL"]

y_train_capped = y_train_original.clip(upper=RUL_CAP)

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Features:", len(FEATURES))


# ==================================================
# MODEL TRAINING
# ==================================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

targets = {
    "Original RUL": y_train_original,
    "Capped RUL 125": y_train_capped
}

results = []
trained_models = {}
predictions_dict = {}

for name, target in targets.items():

    print(f"\nTraining {name}...")

    model = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=3,
        loss="huber",
        random_state=42
    )

    model.fit(X_train_scaled, target)

    predictions = np.maximum(
        0,
        model.predict(X_test_scaled)
    )

    trained_models[name] = model
    predictions_dict[name] = predictions

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(
            y_test_original, predictions
        ),
        "RMSE": np.sqrt(
            mean_squared_error(y_test_original, predictions)
        ),
        "R2": r2_score(y_test_original, predictions)
    })


# ==================================================
# BASELINE COMPARISON
# ==================================================

old_model = joblib.load("gradient_boosting_model.pkl")
old_scaler = joblib.load("scaler.pkl")

old_features = [
    "cycle",
    "Fan inlet temperature (°R)",
    "LPC outlet temperature (°R)",
    "HPC outlet temperature (°R)",
    "temperature_difference",
    "HPC_temperature_rolling_mean"
]

old_predictions = np.maximum(
    0,
    old_model.predict(
        old_scaler.transform(test[old_features])
    )
)

results.append({
    "Model": "Existing Baseline",
    "MAE": mean_absolute_error(y_test_original, old_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_test_original, old_predictions)),
    "R2": r2_score(y_test_original, old_predictions)
})

comparison = pd.DataFrame(results).sort_values("MAE")

comparison.to_csv(
    "rul_target_comparison.csv",
    index=False
)

print("\n========== MODEL COMPARISON ==========")
print(comparison.to_string(index=False))


# ==================================================
# SELECT BEST MODEL
# ==================================================

best_row = comparison.iloc[0]
best_name = best_row["Model"]

if best_name == "Existing Baseline":
    print("\nExisting model performs best.")
    print("Keeping existing model as the benchmark.")
else:
    best_model = trained_models[best_name]

    joblib.dump(best_model, "improved_rul_model.pkl")
    joblib.dump(scaler, "improved_scaler.pkl")
    joblib.dump(FEATURES, "improved_rul_features.pkl")

    print("\nBEST MODEL:", best_name)
    print("Saved improved model and scaler.")


# ==================================================
# ENGINE 1 RUL TREND
# ==================================================

if best_name == "Existing Baseline":
    trend_model = old_model
    trend_scaler = old_scaler
    trend_features = old_features
else:
    trend_model = trained_models[best_name]
    trend_scaler = scaler
    trend_features = FEATURES

engine_data = test[test["engine"] == 1].copy()
engine_data = engine_data.sort_values("cycle")

engine_data["Predicted_RUL"] = np.maximum(
    0,
    trend_model.predict(
        trend_scaler.transform(engine_data[trend_features])
    )
)

engine_data[
    ["engine", "cycle", "RUL", "Predicted_RUL"]
].to_csv("rul_trend_engine_1.csv", index=False)


# ==================================================
# FINAL OUTPUT
# ==================================================

print("\n========== COMPLETED ==========")
print("rul_target_comparison.csv")
print("rul_trend_engine_1.csv")

if best_name != "Existing Baseline":
    print("improved_rul_model.pkl")
    print("improved_scaler.pkl")
    print("improved_rul_features.pkl")

print("\nTraining experiment completed successfully.")
