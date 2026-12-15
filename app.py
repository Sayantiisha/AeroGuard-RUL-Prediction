

import os
import glob
import datetime as dt

from click import style
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.ensemble import IsolationForest

try:
    import joblib
except Exception:  # pragma: no cover
    joblib = None


TEXT_DARK = "#10182c"


def styled_layout(**overrides):
    """Base Plotly layout with dark, always-visible text/axes; pass any
    Plotly layout kwargs (height, legend, xaxis_title, ...) to override
    or extend the defaults without duplicate-keyword errors."""

    layout = {
        "plot_bgcolor": "white",
        "paper_bgcolor": "white",

        # All plot text default black
        "font": dict(
            color="#000000",
            family="Arial"
        ),

        "xaxis": dict(
            color="#000000",
            tickfont=dict(color="#000000"),
            title_font=dict(color="#000000"),
            gridcolor="#e5e9f2"
        ),

        "yaxis": dict(
            color="#000000",
            tickfont=dict(color="#000000"),
            title_font=dict(color="#000000"),
            gridcolor="#e5e9f2"
        ),

        "legend": dict(
            font=dict(color="#000000")
        ),
    }

    layout.update(overrides)
    return layout



def apply_global_chart_style(fig):
    fig.update_layout(
        font=dict(color="#000000", family="Arial"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(font=dict(color="#000000"))
    )

    fig.update_xaxes(
        title_font=dict(color="#000000"),
        tickfont=dict(color="#000000"),
        color="#000000"
    )

    fig.update_yaxes(
        title_font=dict(color="#000000"),
        tickfont=dict(color="#000000"),
        color="#000000"
    )

    return fig

# --------------------------------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="AeroGuard | Aircraft Engine Intelligence",
    page_icon="🛩️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "improved_rul_model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "improved_scaler.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "improved_rul_features.pkl")
DATA_DIR = os.path.join(BASE_DIR, "data")


COLS = (
    ["unit", "cycle", "op1", "op2", "op3"]
    + [f"sensor_{i}" for i in range(1, 22)]
)

SENSOR_LABELS = {
    "sensor_1": "Fan Inlet Temp", "sensor_2": "LPC Temperature",
    "sensor_3": "HPC Temperature", "sensor_4": "LPT Temperature",
    "sensor_5": "Fan Inlet Pressure", "sensor_6": "Bypass-Duct Pressure",
    "sensor_7": "HPC Pressure", "sensor_8": "Physical Fan Speed",
    "sensor_9": "Physical Core Speed", "sensor_10": "Engine Pressure Ratio",
    "sensor_11": "Static HPC Pressure", "sensor_12": "Fuel Flow Ratio",
    "sensor_13": "Corr. Fan Speed", "sensor_14": "Corr. Core Speed",
    "sensor_15": "Bypass Ratio", "sensor_16": "Burner Fuel-Air Ratio",
    "sensor_17": "Bleed Enthalpy", "sensor_18": "Demanded Fan Speed",
    "sensor_19": "Demanded Corr. Fan Speed", "sensor_20": "HPT Coolant Bleed",
    "sensor_21": "LPT Coolant Bleed",
}

CATEGORY_MAP = {
    "Temperature": ["sensor_2", "sensor_3", "sensor_4"],
    "Pressure": ["sensor_7", "sensor_11"],
    "Rotational Speed": ["sensor_9", "sensor_13", "sensor_14"],
    "Vibration": ["sensor_1", "sensor_5"],
    "Fuel": ["sensor_12"],
    "Oil": ["sensor_6", "sensor_20", "sensor_21"],
    "Electrical": ["sensor_15", "sensor_17"],
    "Other": ["sensor_8", "sensor_10", "sensor_16", "sensor_18", "sensor_19"],
}
CATEGORY_COLORS = {
    "Temperature": "#2563eb", "Pressure": "#16a34a", "Rotational Speed": "#f59e0b",
    "Vibration": "#7c3aed", "Fuel": "#ef4444", "Oil": "#0d9488",
    "Electrical": "#eab308", "Other": "#64748b",
}

# --------------------------------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
    MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    header[data-testid="stHeader"] {
        background: transparent;
        visibility: visible;
    }

    header[data-testid="stHeader"] button {
        visibility: visible;
        display: flex;
        color: #10182c !important;
    }

    span[data-testid="stIconMaterial"] {
    color: #ff0000 !important;
    }

.stApp { background-color: #f4f6fb; }
    section[data-testid="stSidebar"] { background-color: #0b1730; }
    section[data-testid="stSidebar"] * { color: #e7ecf7 !important; }
    section[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] > div {
        background-color: #16233f; color: #e7ecf7;
    }
    .hero-banner {
        background: linear-gradient(120deg, #0d2c66 0%, #123a86 55%, #1b4fb8 100%);
        border-radius: 16px; padding: 28px 32px; color: white; margin-bottom: 22px;
    }
    .hero-title { font-size: 28px; font-weight: 800; margin: 0; }
    .hero-sub { opacity: 0.85; margin-top: 4px; font-size: 14px; }
    /* Every card below sets its own text color explicitly (with !important)
       so nothing goes white-on-white or white-on-light when the app is
       viewed under a dark browser/OS theme after deployment. */
    .kpi-card, .panel-card {
        background: white !important; color: #10182c !important;
        border-radius: 14px; padding: 18px 20px;
        box-shadow: 0 1px 3px rgba(20,30,60,0.08); border: 1px solid #eef1f8;
        margin-bottom: 18px;
    }
    .kpi-card table, .panel-card table { color: #10182c !important; width: 100%; }
    .kpi-card td, .panel-card td, .kpi-card th, .panel-card th { color: #10182c !important; }
    .kpi-label { color: #6b7484 !important; font-size: 13px; font-weight: 600; }
    .kpi-value { font-size: 26px; font-weight: 800; color: #10182c !important; margin: 2px 0; }
    .kpi-sub { color: #8a93a3 !important; font-size: 12px; }
    .kpi-up { color: #16a34a !important; font-weight: 700; font-size: 12px; }
    .kpi-down { color: #dc2626 !important; font-weight: 700; font-size: 12px; }
    .panel-title { font-size: 16px; font-weight: 800; color: #10182c !important; }
    .panel-sub { color: #8a93a3 !important; font-size: 12.5px; margin-bottom: 10px; }
    .status-pill {
        display:inline-block; padding:3px 10px; border-radius:20px;
        background:#e8f9ee !important; color:#159654 !important; font-size:12px; font-weight:700;
    }
    .cat-box {
        border-radius: 10px; padding: 14px; color: white !important; font-weight: 700;
        margin-bottom: 10px;
    }
    .alert-box {
        background:#fff4e0 !important; color:#7a4a00 !important; border:1px solid #ffe0a3;
        border-radius:12px; padding:14px 16px; margin-bottom: 14px;
    }
    .alert-box b { color:#7a4a00 !important; }
    .info-box {
        background:#eaf3ff !important; color:#0b3d8a !important; border:1px solid #cfe4ff;
        border-radius:12px; padding:14px 16px;
    }
    .info-box b { color:#0b3d8a !important; }
    .ai-box {
        background:#0b1730 !important; color:#e7ecf7 !important; border-radius:14px;
        padding:20px 22px; margin-top:6px;
    }
    .ai-box b { color:#7dd3fc; }
    .ai-box li { margin-bottom: 6px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# DATA LOADING 
# --------------------------------------------------------------------------
def _synth_unit(unit_id: int, n_cycles: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cycles = np.arange(1, n_cycles + 1)
    drift = cycles / n_cycles
    scale = rng.uniform(0.88, 1.18)          # each engine gets a slightly different baseline
    noise_level = rng.uniform(0.7, 1.4)

    data = {"unit": unit_id, "cycle": cycles, "op1": 0.0, "op2": 0.0, "op3": 100.0}
    base_values = {
        "sensor_1": (520, 8), "sensor_2": (1180, 40), "sensor_3": (1240, 90),
        "sensor_4": (1400, 60), "sensor_5": (14.6, 0.2), "sensor_6": (21.6, 0.5),
        "sensor_7": (9.0, 0.6), "sensor_8": (2388, 15), "sensor_9": (2200, 300),
        "sensor_10": (1.3, 0.05), "sensor_11": (46, 3), "sensor_12": (520, 20),
        "sensor_13": (2380, 40), "sensor_14": (8100, 120), "sensor_15": (0.03, 0.02),
        "sensor_16": (0.03, 0.005), "sensor_17": (390, 20), "sensor_18": (2388, 5),
        "sensor_19": (100, 2), "sensor_20": (38, 3), "sensor_21": (23, 2),
    }
    for i in range(1, 22):
        key = f"sensor_{i}"
        base, spread = base_values.get(key, (100, 10))
        noise = rng.normal(0, spread * 0.15 * noise_level, n_cycles)
        data[key] = base * scale + drift * spread * 2 * scale + noise
    return pd.DataFrame(data)


@st.cache_data(show_spinner=False)
def generate_demo_data(fd_choice: str, n_units: int = 8) -> pd.DataFrame:
    base_seed = abs(hash(fd_choice)) % (2**31)
    rng = np.random.default_rng(base_seed)
    frames = []
    for unit in range(1, n_units + 1):
        n_cycles = int(rng.integers(110, 210))
        unit_seed = base_seed + unit * 97
        frames.append(_synth_unit(unit, n_cycles, unit_seed))
    return pd.concat(frames, ignore_index=True)



@st.cache_data(show_spinner=False)
def load_dataset(fd_choice: str) -> pd.DataFrame:
    patterns = [
        f"test_{fd_choice}.txt", f"test_{fd_choice}.csv",
        f"*{fd_choice}*descriptive*", f"*{fd_choice}*.txt",
        f"*{fd_choice}*.csv",
    ]

    found = None
    if os.path.isdir(DATA_DIR):
        for pat in patterns:
            matches = glob.glob(os.path.join(DATA_DIR, pat))
            if matches:
                found = matches[0]
                break

    if found:
        try:
            if found.endswith(".csv"):
                df = pd.read_csv(found)
                df.columns = [str(c).strip() for c in df.columns]

                # Keep original descriptive columns for the improved model.
                if "engine" in df.columns and "unit" not in df.columns:
                    df = df.rename(columns={"engine": "unit"})

                if "unit" not in df.columns:
                    df = df.rename(columns={df.columns[0]: "unit"})

                # Add generic aliases for the existing dashboard.
                if "cycle" not in df.columns and len(df.columns) > 1:
                    df = df.rename(columns={df.columns[1]: "cycle"})

                for i in range(1, 4):
                    source = f"op_setting_{i}"
                    target = f"op{i}"
                    if source in df.columns and target not in df.columns:
                        df[target] = df[source]

                # Positional sensor aliases; original descriptive names remain.
                original_sensor_cols = list(df.columns[5:26])
                for i, source in enumerate(original_sensor_cols, start=1):
                    target = f"sensor_{i}"
                    if target not in df.columns:
                        df[target] = df[source]

                return df

            # Standard NASA whitespace-separated TXT format.
            df = pd.read_csv(
                found, sep=r"\s+", header=None, engine="python"
            )
            df = df.dropna(axis=1, how="all")
            df = df.iloc[:, :26]
            df.columns = COLS
            return df

        except Exception as e:
            st.warning(f"Dataset loading issue: {e}")

    st.warning("Dataset file not found. Demo data is being used.")
    return generate_demo_data(fd_choice)



@st.cache_resource(show_spinner=False)
def load_model_and_scaler():
    model, scaler, features = None, None, None

    if joblib is not None:
        try:
            model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            features = joblib.load(FEATURES_PATH)
        except Exception as e:
            st.error(f"Improved model loading failed: {e}")

    return model, scaler, features


def prepare_improved_features(frame):
    df = frame.copy()

    # Model training used the column name "engine".
    if "engine" not in df.columns:
        if "unit" in df.columns:
            df["engine"] = df["unit"]
        else:
            raise ValueError("Engine ID column is missing.")

    required_raw = [
        "cycle",
        "Fan inlet temperature (°R)",
        "LPC outlet temperature (°R)",
        "HPC outlet temperature (°R)",
    ]

    missing = [c for c in required_raw if c not in df.columns]

    if missing:
        raise ValueError(
            "Required descriptive sensor columns missing: "
            + ", ".join(missing)
        )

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

    return df


def predict_rul_batch(model, scaler, frame, features):
    try:
        df = prepare_improved_features(frame)
    except Exception as e:
        st.error(f"Feature engineering failed: {e}")
        cycles = frame["cycle"].to_numpy(dtype=float)
        return np.maximum(5.0, 220 - cycles * 0.9), False

    predictions = np.full(len(df), np.nan, dtype=float)

    if model is None or scaler is None or features is None:
        cycles = df["cycle"].to_numpy(dtype=float)
        return np.maximum(5.0, 220 - cycles * 0.9), False

    valid = df[features].notna().all(axis=1)

    if valid.any():
        X = df.loc[valid, features].astype(float)
        X_scaled = scaler.transform(X)
        predictions[valid.to_numpy()] = np.maximum(
            0, model.predict(X_scaled)
        )

    return predictions, True


def predict_rul_row(model, scaler, row: pd.Series, features):
    preds, used = predict_rul_batch(
        model, scaler, pd.DataFrame([row]), features
    )
    return float(preds[0]), used


def ai_recommendation(rul_pred, health_label, hpc_change, risk_label, cycle_now):
    if rul_pred < 30:
        headline = "⚠️ Immediate inspection recommended"
        tips = [
            f"Predicted RUL has dropped to ~{rul_pred:,.0f} cycles — schedule a borescope "
            f"inspection within the next {max(3, int(rul_pred * 0.25))} cycles.",
            "Compare current HPC/LPC temperature trend against past failure signatures for this engine family.",
            "Flag spare-parts and downtime planning given the high-risk status.",
        ]
    elif rul_pred < 80:
        headline = "🟡 Plan maintenance in the near term"
        tips = [
            f"RUL is moderate (~{rul_pred:,.0f} cycles) — slot this engine into the next scheduled maintenance window.",
            "Keep a closer watch on temperature and pressure drift over the next 10–15 cycles.",
            "No grounding needed yet, but move this engine up the priority review list.",
        ]
    else:
        headline = "✅ Engine operating normally"
        tips = [
            f"RUL looks healthy (~{rul_pred:,.0f} cycles) — continue the standard monitoring cadence.",
            "Keep tracking sensor drift and re-check this recommendation after the next batch of cycles.",
            "No maintenance action required at this time.",
        ]
    if hpc_change > 1.5:
        tips.append(
            f"HPC temperature rose {hpc_change:.1f}% since the last cycle — worth a closer look even though overall risk is '{risk_label}'."
        )
    return headline, tips


def render_ai_recommendation_panel(rul_pred, health_label, hpc_change, risk_label, cycle_now):
    headline, tips = ai_recommendation(rul_pred, health_label, hpc_change, risk_label, cycle_now)
    bullets = "".join(f"<li>{t}</li>" for t in tips)
    st.markdown(
        f"""<div class="ai-box">
        <div style="font-size:17px;font-weight:800;">🤖 AI Assistant Recommendation</div>
        <div style="margin:6px 0 12px 0;opacity:.85;font-size:13px;">
            Based on current cycle ({cycle_now}), RUL prediction and sensor trend.
        </div>
        <div style="font-size:15px;font-weight:700;margin-bottom:8px;">{headline}</div>
        <div style="font-weight:700;margin-bottom:4px;">What to do next:</div>
        <ul style="font-size:13.5px;">{bullets}</ul>
        </div>""",
        unsafe_allow_html=True,
    )


## anomaly detection function

def detect_sensor_anomalies(engine_data):
    results = []

    sensor_cols = [
        col for col in engine_data.columns
        if col.startswith("sensor_")
    ]

    for sensor in sensor_cols:
        values = pd.to_numeric(
            engine_data[sensor], errors="coerce"
        ).dropna()

        if len(values) < 10 or values.nunique() < 2:
            continue

        try:
            detector = IsolationForest(
                contamination=0.05,
                random_state=42,
                n_estimators=100
            )

            predictions = detector.fit_predict(
                values.to_numpy().reshape(-1, 1)
            )

            anomaly_count = int((predictions == -1).sum())
            latest_value = float(values.iloc[-1])
            latest_anomaly = int(predictions[-1] == -1)

            results.append({
                "Sensor": sensor,
                "Sensor Name": SENSOR_LABELS.get(sensor, sensor),
                "Latest Value": latest_value,
                "Anomaly Count": anomaly_count,
                "Latest Status": (
                    "Anomaly" if latest_anomaly else "Normal"
                )
            })

        except Exception:
            continue

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df, "Normal", 0

    abnormal_count = int(
        (result_df["Latest Status"] == "Anomaly").sum()
    )

    if abnormal_count >= 3:
        overall_status = "Critical"
    elif abnormal_count >= 1:
        overall_status = "Warning"
    else:
        overall_status = "Normal"

    return result_df, overall_status, abnormal_count



def compute_category_shares(engine_df: pd.DataFrame):
    """Category % is computed live from this engine's actual data,
    so it changes whenever the selection changes."""
    scores = {}
    for cat, sensors in CATEGORY_MAP.items():
        cols = [c for c in sensors if c in engine_df.columns]
        if not cols:
            scores[cat] = 1.0
            continue
        cvs = []
        for c in cols:
            series = engine_df[c]
            mean_abs = max(abs(series.mean()), 1e-6)
            cvs.append(series.std() / mean_abs)
        scores[cat] = max(float(np.mean(cvs)), 1e-4)
    total = sum(scores.values())
    return {cat: round(v / total * 100, 1) for cat, v in scores.items()}


# --------------------------------------------------------------------------
# SIDEBAR
# --------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        "<div style='display:flex;align-items:center;gap:10px;padding:6px 0 18px 0;'>"
        "<span style='font-size:26px;'>🛩️</span>"
        "<div><div style='font-size:20px;font-weight:800;'>AeroGuard</div>"
        "<div style='font-size:11px;opacity:.7;'>Aircraft Engine Intelligence</div></div>"
        "</div>",
        unsafe_allow_html=True,
    )

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📈 Engine Monitoring",
            "⏱️ Real-Time Monitoring",
            "🗄️ Sensor Data",
            "🔍 Anomaly Detection",
            "🔧 Maintenance"
        ],
        label_visibility="collapsed",
        key="nav_page",
    )

    st.markdown("---")
    st.markdown("**Engine Selection**")
    fd_choice = st.selectbox(
        "Dataset", ["FD001", "FD002", "FD003", "FD004"], label_visibility="collapsed", key="fd_choice"
    )

    df = load_dataset(fd_choice)
    unit_ids = sorted(df["unit"].unique().tolist()) if "unit" in df else [1]
    engine_id = st.selectbox(
        "Engine #", unit_ids, format_func=lambda u: f"Engine #{int(u):02d}", key="engine_id"
    )

    st.markdown("---")
    st.markdown("**System Status**")
    st.markdown("🟢 **System Online**")
    st.caption(f"Last updated: {dt.datetime.now().strftime('%H:%M:%S')}")

# --------------------------------------------------------------------------
# SHARED COMPUTATIONS (based on selected engine/dataset, used across all pages)
# --------------------------------------------------------------------------
engine_df = df[df["unit"] == engine_id].reset_index(drop=True) if "unit" in df else df
if engine_df.empty:
    engine_df = df
latest = engine_df.iloc[-1]
prev = engine_df.iloc[-2] if len(engine_df) > 1 else latest


engine_df = engine_df.sort_values("cycle").reset_index(drop=True)
latest = engine_df.iloc[-1]
prev = engine_df.iloc[-2] if len(engine_df) > 1 else latest

model, scaler, features = load_model_and_scaler()

rul_series, model_used = predict_rul_batch(
    model, scaler, engine_df, features
)

valid_rul = rul_series[~np.isnan(rul_series)]

if len(valid_rul) > 0:
    rul_pred = float(valid_rul[-1])
else:
    rul_pred = max(5.0, 220 - float(latest["cycle"]) * 0.9)
    model_used = False

# ==========================================
# ENGINE HEALTH SCORE INTEGRATION
# ==========================================

HEALTH_PATH = os.path.join(BASE_DIR, "engine_health_scores.csv")

health_score = 100.0
health_status = "Healthy"
health_recommendation = "Normal Monitoring"

try:
    health_df = pd.read_csv(HEALTH_PATH)

    health_row = health_df[
        health_df["Engine ID"] == int(engine_id)
    ]

    if not health_row.empty:
        health_score = float(health_row.iloc[0]["Health Score"])
        health_status = str(health_row.iloc[0]["Health Status"])
        health_recommendation = str(
            health_row.iloc[0]["Recommendation"]
        )

except Exception as e:
    st.warning(f"Health score unavailable: {e}")


hpc_col = "sensor_3" if "sensor_3" in engine_df else engine_df.columns[5]
lpc_col = "sensor_2" if "sensor_2" in engine_df else engine_df.columns[6]
press_col = "sensor_7" if "sensor_7" in engine_df else engine_df.columns[7]
rpm_col = "sensor_9" if "sensor_9" in engine_df else engine_df.columns[8]

hpc_temp = float(latest[hpc_col])
lpc_temp = float(latest[lpc_col])
pressure = float(latest[press_col])
rpm = float(latest[rpm_col])
cycle_now = int(latest["cycle"]) if "cycle" in latest else len(engine_df)

hpc_change = (hpc_temp - float(prev[hpc_col])) / max(abs(float(prev[hpc_col])), 1e-6) * 100
cycle_change = (cycle_now - int(prev["cycle"])) / max(cycle_now, 1) * 100 if "cycle" in prev else 0.0

if rul_pred < 30:
    health_label, health_color, risk_label = "Critical", "#dc2626", "High Risk"
elif rul_pred < 80:
    health_label, health_color, risk_label = "Fair", "#d97706", "Moderate"
else:
    health_label, health_color, risk_label = "Healthy", "#16a34a", "Low Risk"

category_shares = compute_category_shares(engine_df)

# --------------------------------------------------------------------------
# HERO BANNER (shown at the top of every page)
# --------------------------------------------------------------------------
page_titles = {
    "🏠 Dashboard": ("Aircraft Engine Monitoring Center", "Real-time sensor monitoring and predictive maintenance dashboard"),
    "📈 Engine Monitoring": ("Engine Monitoring", "Deep-dive sensor trends for the selected engine"),
    "⏱️ Real-Time Monitoring": ("Real-Time Engine Monitoring", "Monitor current engine readings, health status and predicted RUL."),
    "🗄️ Sensor Data": ("Sensor Data", "Raw sensor readings and descriptive statistics"),
    "🔧 Maintenance": ("Maintenance Center", "Health status, RUL trend and AI-driven recommendations"),
    "🔍 Anomaly Detection": ("Sensor Anomaly Detection", "Isolation Forest-based abnormal sensor identification"),
}
title_text, sub_text = page_titles[page]
st.markdown(
    f"""
    <div class="hero-banner">
        <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
                <p class="hero-title">{title_text}</p>
                <p class="hero-sub">{sub_text}</p>
            </div>
            <div style="text-align:right;font-size:13px;opacity:.9;">
                🟢 System Online &nbsp;|&nbsp; {dt.datetime.now().strftime('%b %d, %Y')} &nbsp;{dt.datetime.now().strftime('%H:%M')}
                <br/>👤 Engine Operator &nbsp;·&nbsp; Engine #{int(engine_id):02d} &nbsp;·&nbsp; {fd_choice}
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================================================
# PAGE 1 — DASHBOARD
# ==========================================================================
if page == "🏠 Dashboard":
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">⚙️ Engine Cycle</div>
            <div class="kpi-value">{cycle_now}</div>
            <div class="kpi-sub">Current operating cycle</div>
            </div>""", unsafe_allow_html=True)
    with k2:
        arrow, cls = ("↑", "kpi-up") if hpc_change >= 0 else ("↓", "kpi-down")
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">🌡️ HPC Temperature</div>
            <div class="kpi-value">{hpc_temp:,.1f} °C</div>
            <div class="kpi-sub">Outlet temperature &nbsp;<span class="{cls}">{arrow} {abs(hpc_change):.1f}%</span></div>
            </div>""", unsafe_allow_html=True)
    with k3:
        src = "Gradient Boosting model" if model_used else "Estimated (model not loaded)"
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">📊 RUL Prediction</div>
            <div class="kpi-value">{rul_pred:,.0f} cycles</div>
            <div class="kpi-sub">{src}</div>
            </div>""", unsafe_allow_html=True)
    with k4:
        st.markdown(
            f"""<div class="kpi-card">
            <div class="kpi-label">❤️ Engine Health</div>
            <div class="kpi-value" style="color:{health_color};">{health_label}</div>
            <div class="kpi-sub">Based on current RUL prediction</div>
            </div>""", unsafe_allow_html=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">📈 Sensor Trends</div>
            <div class="panel-sub">Historical sensor behavior for the selected engine.</div>
            </div>""", unsafe_allow_html=True)
        # Real sensors have very different units/scales (temp in the 1000s,
        # pressure in the 100s-1000s, RPM in the 1000s-10000s) — plotting raw
        # values on one axis lets the biggest one (usually pressure) flatten
        # everything else near zero. So we plot each sensor normalized to its
        # own 0-1 range here and show the real value on hover.
        trend_specs = [
            (hpc_col, "HPC Temperature", "#2563eb", "°C"),
            (lpc_col, "LPC Temperature", "#16a34a", "°C"),
            (press_col, "Pressure", "#f59e0b", "psia"),
            (rpm_col, "RPM", "#7c3aed", "rpm"),
        ]
        fig = go.Figure()
        flat_sensors = []
        for col, label, color, unit_ in trend_specs:
            raw = engine_df[col]
            span = raw.max() - raw.min()
            if span < max(abs(raw.mean()), 1e-6) * 0.002:
                flat_sensors.append(label)
            norm = (raw - raw.min()) / span if span > 1e-9 else raw * 0 + 0.5
            fig.add_trace(go.Scatter(
                x=engine_df["cycle"], y=norm, name=label,
                line=dict(color=color, width=2), customdata=raw,
                hovertemplate=f"{label}: %{{customdata:,.2f}} {unit_}<br>Cycle: %{{x}}<extra></extra>",
            ))

        
        fig.update_layout(**styled_layout(
            height=380, margin=dict(l=10, r=10, t=10, b=10),
            legend=dict(font=dict(color=TEXT_DARK), orientation="h",
                        yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Engine Cycle", yaxis_title="Normalized value (hover for real reading)"))

        apply_global_chart_style(fig)
        st.plotly_chart(fig, use_container_width=True, key="dash_trend_chart")
        if flat_sensors:
            st.caption(
                f"Note: {', '.join(flat_sensors)} barely change for this engine in the "
                f"{fd_choice} dataset — that's a real characteristic of this sensor here, "
                f"not a rendering issue. Try the Engine Monitoring page to inspect any single sensor closely."
            )

    with c2:
        st.markdown(
            f"""<div class="panel-card">
            <div class="panel-title">🖼️ Engine Overview</div>
            <div style="text-align:center;font-size:70px;margin:8px 0;">🛩️</div>
            <table style="width:100%;font-size:14px;">
                <tr><td>⚙️ Engine Cycle</td><td style="text-align:right;font-weight:700;">{cycle_now}</td></tr>
                <tr><td>🔄 Rotational Speed</td><td style="text-align:right;font-weight:700;">{rpm:,.0f} RPM</td></tr>
                <tr><td>📟 Pressure</td><td style="text-align:right;font-weight:700;">{pressure:,.2f} psia</td></tr>
                <tr><td>🌡️ HPC Temperature</td><td style="text-align:right;font-weight:700;">{hpc_temp:,.1f} °C</td></tr>
                <tr><td>🌡️ LPC Temperature</td><td style="text-align:right;font-weight:700;">{lpc_temp:,.1f} °C</td></tr>
            </table>
            </div>""", unsafe_allow_html=True)



    # =========================================================
    # CURRENT SENSOR STATUS — FULL WIDTH
    # =========================================================
    st.markdown(
        """
        <div class="panel-card">
            <div class="panel-title">🩺 Current Sensor Status</div>
            <div class="panel-sub">Live values from engine sensors.</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    s1, s2, s3, s4 = st.columns(4)

    sensor_items = [
        (s1, "HPC Temperature", hpc_temp, "°C"),
        (s2, "LPC Temperature", lpc_temp, "°C"),
        (s3, "Temp. Difference", hpc_temp - lpc_temp, "°C"),
        (s4, "Pressure", pressure, "psia"),
    ]

    for col, label, val, unit_ in sensor_items:
        with col:
            st.markdown(
                f"""
                <div class="panel-card" style="text-align:center;">
                    <div style="font-size:13px;color:#6b7484;font-weight:600;">
                        {label}
                    </div>
                    <div style="font-size:22px;font-weight:800;margin:6px 0;">
                        {val:,.1f} {unit_}
                    </div>
                    <span class="status-pill">Normal</span>
                </div>
                """,
                unsafe_allow_html=True
            )

    # =========================================================
    # ENGINE HEALTH STATUS — FULL WIDTH
    # =========================================================
    st.markdown(
        """
        <div class="panel-card">
            <div class="panel-title">❤️ Engine Health Status</div>
            <div class="panel-sub">Remaining useful life indicator.</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=rul_pred,
            number={
                "suffix": " cyc",
                "font": {"size": 26, "color": TEXT_DARK}
            },
            gauge={
                "axis": {
                    "range": [0, max(200, rul_pred * 1.2)],
                    "tickcolor": TEXT_DARK
                },
                "bar": {"color": health_color},
                "bgcolor": "#eef1f8"
            },
            domain={"x": [0, 1], "y": [0, 1]}
        )
    )

    gauge.update_layout(
        height=280,
        margin=dict(l=20, r=20, t=20, b=20),
        paper_bgcolor="white",
        font=dict(color=TEXT_DARK)
    )

    st.plotly_chart(
        gauge,
        use_container_width=True,
        key="dash_gauge_chart"
    )

    # =========================================================
    # HEALTH INFORMATION — FULL WIDTH
    # =========================================================
   
    health_html = f"""<style>
.health-info-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    width: 100%;
    margin: 15px 0;
}}
.health-info-card {{
    background: linear-gradient(145deg, #172033, #111827);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 16px 12px;
    min-width: 0;
    min-height: 115px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    box-sizing: border-box;
}}
.health-info-label {{
    color: #94a3b8;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.5px;
    margin-bottom: 12px;
    line-height: 1.4;
}}
.health-info-value {{
    color: #f8fafc;
    font-size: 17px;
    font-weight: 700;
    line-height: 1.4;
    overflow-wrap: anywhere;
}}
.health-info-value.recommendation {{
    color: #fbbf24;
    font-size: 13px;
}}



@media (max-width: 900px) {{
    .health-info-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }}
}}
@media (max-width: 500px) {{
    .health-info-grid {{
        grid-template-columns: 1fr;
    }}
}}
</style>
<div class="health-info-grid">
<div class="health-info-card">
<div class="health-info-label">HEALTH LEVEL</div>
<div class="health-info-value" style="color:{health_color};">{health_label}</div>
</div>
<div class="health-info-card">
<div class="health-info-label">RISK STATUS</div>
<div class="health-info-value" style="color:{health_color};">{risk_label}</div>
</div>
<div class="health-info-card">
<div class="health-info-label">ENGINE HEALTH SCORE</div>
<div class="health-info-value" style="color:{health_color};">{health_score:.1f} / 100</div>
</div>
<div class="health-info-card">
<div class="health-info-label">HEALTH STATUS</div>
<div class="health-info-value">{health_status}</div>
</div>
<div class="health-info-card">
<div class="health-info-label">MAINTENANCE RECOMMENDATION</div>
<div class="health-info-value recommendation">{health_recommendation}</div>
</div>
</div>"""

    st.markdown(health_html, unsafe_allow_html=True)



    c5, c6, c7 = st.columns(3)
    with c5:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">🧩 Category-wise Sensor Distribution</div>
            <div class="panel-sub">Computed live from this engine's sensor variability.</div>
            """, unsafe_allow_html=True)
        cc = st.columns(2)
        for i, (name, pct) in enumerate(category_shares.items()):
            with cc[i % 2]:
                st.markdown(
                    f"""<div class="cat-box" style="background:{CATEGORY_COLORS[name]};">
                    {name}<br/><span style="font-size:20px;">{pct}%</span>
                    </div>""", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with c6:
        st.markdown(
            """<div class="panel-card">
            <div class="panel-title">🎯 Parameter Performance</div>
            <div class="panel-sub">Current vs normal range for key parameters.</div>
            """, unsafe_allow_html=True)
        radar_labels = ["Temperature", "Pressure", "Speed", "Efficiency", "Vibration"]
        current_vals = [min(100, hpc_temp / 15), min(100, pressure * 10), min(100, rpm / 25),
                         max(10, 100 - (rul_pred / 2)), min(100, category_shares.get("Vibration", 20) * 3)]
        normal_vals = [70, 65, 75, 80, 30]
        radar = go.Figure()
        radar.add_trace(go.Scatterpolar(r=normal_vals + [normal_vals[0]], theta=radar_labels + [radar_labels[0]],
                                         name="Normal Range", line=dict(color="#c7d2fe")))
        radar.add_trace(go.Scatterpolar(r=current_vals + [current_vals[0]], theta=radar_labels + [radar_labels[0]],
                                         name="Current", line=dict(color="#2563eb")))
        radar.update_layout(height=300, margin=dict(l=20, r=20, t=10, b=10),
                             paper_bgcolor="white", font=dict(color=TEXT_DARK),
                             polar=dict(bgcolor="white",
                                        radialaxis=dict(visible=True, range=[0, 100], color=TEXT_DARK,
                                                         gridcolor="#e5e9f2"),
                                        angularaxis=dict(color=TEXT_DARK)),
                             showlegend=True, legend=dict(font=dict(color=TEXT_DARK), orientation="h", y=-0.1))
        st.plotly_chart(radar, use_container_width=True, key="dash_radar_chart")
        st.markdown("</div>", unsafe_allow_html=True)

    with c7:
        st.markdown('<div class="panel-title">🔧 Maintenance Intelligence</div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-sub">Recommendations based on engine condition.</div>', unsafe_allow_html=True)
        if rul_pred < 30:
            st.markdown(
                f"""<div class="alert-box"><b>⚠️ Maintenance Alert</b><br/>
                Predicted RUL is only <b>{rul_pred:,.0f} cycles</b>. Schedule an inspection soon.
                </div>""", unsafe_allow_html=True)
        else:
            st.markdown(
                f"""<div class="alert-box"><b>✅ No Urgent Action Needed</b><br/>
                Predicted RUL is <b>{rul_pred:,.0f} cycles</b>. Parameters are within expected bounds.
                </div>""", unsafe_allow_html=True)
        st.markdown(
            """<div class="info-box"><b>💡 Why it matters?</b><br/>
            Predictive maintenance helps reduce downtime, lower costs and improve engine life.
            </div>""", unsafe_allow_html=True)

    st.markdown("### ")
    render_ai_recommendation_panel(rul_pred, health_label, hpc_change, risk_label, cycle_now)

# ==========================================================================
# PAGE 2 — ENGINE MONITORING
# ==========================================================================
elif page == "📈 Engine Monitoring":
    sensor_options = [c for c in engine_df.columns if c.startswith("sensor_")]
    chosen_sensor = st.selectbox(
        "Choose a sensor to inspect",
        sensor_options,
        format_func=lambda c: f"{c} — {SENSOR_LABELS.get(c, c)}",
    )
    series = engine_df[chosen_sensor]

    m1, m2, m3, m4 = st.columns(4)
    for col, label, val in [
        (m1, "Current", series.iloc[-1]), (m2, "Mean", series.mean()),
        (m3, "Min", series.min()), (m4, "Max", series.max()),
    ]:
        with col:
            st.markdown(
                f"""<div class="kpi-card"><div class="kpi-label">{label}</div>
                <div class="kpi-value">{val:,.2f}</div></div>""", unsafe_allow_html=True)

    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">📈 {SENSOR_LABELS.get(chosen_sensor, chosen_sensor)} — full trend</div>
        <div class="panel-sub">Engine #{int(engine_id):02d} · {fd_choice} · {len(engine_df)} cycles recorded</div>
        </div>""", unsafe_allow_html=True)
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(x=engine_df["cycle"], y=series, mode="lines",
                               line=dict(color="#2563eb", width=2), fill="tozeroy",
                               fillcolor="rgba(37,99,235,0.08)"))
    fig1.update_layout(**styled_layout(
        height=340, margin=dict(l=10, r=10, t=10, b=10),
        xaxis_title="Engine Cycle", yaxis_title=SENSOR_LABELS.get(chosen_sensor, chosen_sensor)))
    apply_global_chart_style(fig1)
    st.plotly_chart(fig1, use_container_width=True, key="mon_single_sensor_chart")


    st.markdown(
        """<div class="panel-card">
        <div class="panel-title">🔬 Multi-sensor comparison</div>
        <div class="panel-sub">Pick a few sensors to overlay (normalized 0–1 so scales line up).</div>
        </div>""", unsafe_allow_html=True)
    default_multi = [hpc_col, lpc_col, press_col, rpm_col]
    multi_sensors = st.multiselect(
        "Sensors to compare", sensor_options,
        default=[s for s in default_multi if s in sensor_options],
        format_func=lambda c: f"{c} — {SENSOR_LABELS.get(c, c)}",
    )
    if multi_sensors:
        fig2 = go.Figure()
        for s in multi_sensors:
            vals = engine_df[s]
            norm = (vals - vals.min()) / max(vals.max() - vals.min(), 1e-9)
            fig2.add_trace(go.Scatter(x=engine_df["cycle"], y=norm, name=SENSOR_LABELS.get(s, s)))
        fig2.update_layout(**styled_layout(
            height=340, margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Engine Cycle", yaxis_title="Normalized value",
            legend=dict(font=dict(color=TEXT_DARK), orientation="h",
                        yanchor="bottom", y=1.02, xanchor="right", x=1)))
        apply_global_chart_style(fig2)
        st.plotly_chart(fig2, use_container_width=True, key="mon_multi_sensor_chart")
    else:
        st.info("Select at least one sensor above to compare.")

# ==========================================================================
# PAGE 3 — SENSOR DATA
# ==========================================================================
elif page == "🗄️ Sensor Data":
    st.markdown(
        f"""<div class="panel-card">
        <div class="panel-title">🗄️ Raw Sensor Data</div>
        <div class="panel-sub">Engine #{int(engine_id):02d} · {fd_choice} · {len(engine_df)} rows</div>
        </div>""", unsafe_allow_html=True)

    show_cols = st.multiselect(
        "Columns to show", list(engine_df.columns), default=list(engine_df.columns)[:10]
    )
    st.dataframe(engine_df[show_cols] if show_cols else engine_df, use_container_width=True, height=380)

    csv_bytes = engine_df.to_csv(index=False).encode("utf-8")

    st.markdown("""
        <style>
        div[data-testid="stDownloadButton"] button:hover {
            background-color: #16a34a !important;
            color: #ffffff !important;
            border-color: #16a34a !important;
            -webkit-text-fill-color: #ffffff !important;
        }

        div[data-testid="stDownloadButton"] button:hover p,
        div[data-testid="stDownloadButton"] button:hover span {
            color: #ffffff !important;
            -webkit-text-fill-color: #ffffff !important;
        }
        </style>
    """, unsafe_allow_html=True)

    st.download_button(
        "⬇️ Download this engine's data as CSV",
        data=csv_bytes,
        file_name=f"{fd_choice}_engine_{int(engine_id):02d}.csv",
        mime="text/csv",
    )

    st.markdown('<div class="panel-title" style="margin-top:18px;">📊 Descriptive statistics</div>', unsafe_allow_html=True)
    st.dataframe(engine_df.describe().T, use_container_width=True)






# ==========================================================================
# PAGE — REAL-TIME ENGINE MONITORING
# ==========================================================================
elif page == "⏱️ Real-Time Monitoring":
    
    # CYCLE-BY-CYCLE SIMULATION
    engine_data = engine_df.reset_index(drop=True).copy()
    total_cycles = len(engine_data)

    cycle_key = f"realtime_cycle_{fd_choice}_{int(engine_id)}"

    if cycle_key not in st.session_state:
        st.session_state[cycle_key] = total_cycles - 1

    st.markdown("### Live Cycle Simulation")


    # ==========================================================================
# ENGINE CYCLE NAVIGATION
# ==========================================================================

    prev_col, slider_col, next_col = st.columns([1, 5, 1])

    # Button hover, slider labels and progress text styling
    st.markdown("""
        <style>
        /* Previous and Next button hover */
        div.stButton > button:hover {
            background-color: #16a34a !important;
            color: #ffffff !important;
            border-color: #16a34a !important;
        }

        /* Slider label */
        div[data-testid="stSlider"] label {
            color: black !important;
        }

        /* Slider minimum and maximum values */
        div[data-testid="stSlider"] [data-testid="stTickBar"] {
            color: #000000 !important;
        }

        div[data-testid="stSlider"] [data-testid="stTickBar"] * {
            color: #000000 !important;
        }

        /* Slider value text */
        div[data-testid="stSlider"] [data-testid="stThumbValue"] {
            color: #000000 !important;
        }

        /* Simulation progress text */
        div[data-testid="stProgress"] p {
            color: #000000 !important;
        }

        div[data-testid="stProgress"] label {
            color: #000000 !important;
        }
        </style>
    """, unsafe_allow_html=True)


    with prev_col:
        if st.button("◀ Previous", key="realtime_prev"):
            st.session_state[cycle_key] = max(
                0, st.session_state[cycle_key] - 1
            )

    with next_col:
        if st.button("Next ▶", key="realtime_next"):
            st.session_state[cycle_key] = min(
                total_cycles - 1,
                st.session_state[cycle_key] + 1
            )

    with slider_col:
        selected_index = st.slider(
            "Select Engine Cycle",
            min_value=0,
            max_value=total_cycles - 1,
            key=cycle_key
        )

    latest_row = engine_data.iloc[selected_index]
    current_cycle = int(latest_row["cycle"])

    rul_values = np.asarray(rul_series).reshape(-1)

    if len(rul_values) == total_cycles:
        current_rul = max(0.0, float(rul_values[selected_index]))
    else:
        current_rul = max(0.0, float(rul_pred))

    if current_rul <= 30:
        risk_label = "Critical"
        health_label = "Critical"
        maintenance_alert = "Immediate inspection required"

    elif current_rul <= 60:
        risk_label = "Warning"
        health_label = "Warning"
        maintenance_alert = "Schedule preventive maintenance"

    else:
        risk_label = "Normal"
        health_label = "Healthy"
        maintenance_alert = "Continue routine monitoring"

    sensor_options = [
        c for c in engine_data.columns
        if c.startswith("sensor_")
    ]

    st.progress(
        (selected_index + 1) / total_cycles,
        text=f"Simulation Progress: {selected_index + 1}/{total_cycles} cycles"
    )


    alert_colors = {
        "Critical": "#dc2626",
        "Warning": "#d97706",
        "Normal": "#16a34a"
    }

    alert_color = alert_colors[risk_label]


        

    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-left:6px solid {alert_color};
            border-radius:10px;
            padding:15px;
            margin-bottom:18px;
        ">
            <div style="
                color:{alert_color};
                font-size:17px;
                font-weight:800;
            ">
                {risk_label} — {maintenance_alert}
            </div>
            <div style="
                color:#475569;
                font-size:13px;
                margin-top:6px;
            ">
                Engine #{int(engine_id):02d}
                | Current Cycle: {current_cycle}
                | Remaining Useful Life: {current_rul:.1f} cycles
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown(
        """
        <style>
        h3 {
            color: #000000 !important;
            }
        </style>
        """,
        unsafe_allow_html=True
            )

    # HEADER
    st.markdown(
        """
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-radius:14px;
            padding:20px;
            margin-bottom:18px;
        ">
            <div style="
                color:#111827;
                font-size:22px;
                font-weight:800;
            ">⏱️ Real-Time Engine Monitoring</div>
            <div style="
                color:#475569;
                font-size:13px;
                margin-top:7px;
            ">
                Latest available engine readings, health condition
                and remaining useful life.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # STATUS COLOR
    monitoring_colors = {
        "Healthy": "#16a34a",
        "Warning": "#d97706",
        "Critical": "#dc2626",
        "Normal": "#16a34a"
    }

    monitoring_color = monitoring_colors.get(
        health_label, "#2563eb"
    )

    # KPI CARDS
    r1, r2, r3, r4 = st.columns(4)

    with r1:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:16px;
            ">
                <div style="color:#64748b;font-size:12px;">
                    ENGINE ID
                </div>
                <div style="
                    color:#111827;
                    font-size:25px;
                    font-weight:800;
                    margin-top:8px;
                ">#{int(engine_id):02d}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r2:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:16px;
            ">
                <div style="color:#64748b;font-size:12px;">
                    CURRENT CYCLE
                </div>
                <div style="
                    color:#2563eb;
                    font-size:25px;
                    font-weight:800;
                    margin-top:8px;
                ">{current_cycle}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r3:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:16px;
            ">
                <div style="color:#64748b;font-size:12px;">
                    PREDICTED RUL
                </div>
                <div style="
                    color:#dc2626;
                    font-size:25px;
                    font-weight:800;
                    margin-top:8px;
                ">{current_rul:,.0f} cycles</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with r4:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:16px;
            ">
                <div style="color:#64748b;font-size:12px;">
                    HEALTH CONDITION
                </div>
                <div style="
                    color:{monitoring_color};
                    font-size:22px;
                    font-weight:800;
                    margin-top:8px;
                ">{health_label}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown(
        "<div style='height:18px;'></div>",
        unsafe_allow_html=True
    )

    # ENGINE STATUS PANEL
    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-left:6px solid {monitoring_color};
            border-radius:12px;
            padding:18px;
            margin-bottom:18px;
        ">
            <div style="
                color:{monitoring_color};
                font-size:19px;
                font-weight:800;
            ">
                ● {risk_label}
            </div>
            <div style="
                color:#475569;
                font-size:13px;
                margin-top:7px;
            ">
                Engine #{int(engine_id):02d}
                | Dataset: {fd_choice}
                | Latest Cycle: {current_cycle}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # LATEST SENSOR READINGS
    st.markdown(
        "### 📡 Latest Sensor Readings"
    )

    if sensor_options:

        latest_sensor_data = []

        for sensor in sensor_options:
            value = pd.to_numeric(
                pd.Series([latest_row[sensor]]),
                errors="coerce"
            ).iloc[0]

            if pd.notna(value):
                latest_sensor_data.append({
                    "Sensor ID": sensor,
                    "Sensor Name": SENSOR_LABELS.get(sensor, sensor),
                    "Latest Reading": round(float(value), 3)
                })

        latest_sensor_df = pd.DataFrame(latest_sensor_data)

        st.dataframe(
            latest_sensor_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No sensor columns found for this engine.")

    # RECENT SENSOR TRENDS
    st.markdown(
        "### 📈 Recent Sensor Trends"
    )

    if sensor_options:

        st.markdown("""
        <style>
        div[data-testid="stMultiSelect"] label {
            color: #000000 !important;
        }
        </style>
        """, unsafe_allow_html=True)

        selected_monitor_sensors = st.multiselect(
            "Select sensors to monitor",
            sensor_options,
            default=sensor_options[:4],
            format_func=lambda s: (
                f"{s} — {SENSOR_LABELS.get(s, s)}"
            ),
            key="realtime_sensor_select"
        )

        if selected_monitor_sensors:

            recent_df = engine_df.tail(30)

            fig_monitor = go.Figure()

            for sensor in selected_monitor_sensors:
                fig_monitor.add_trace(
                    go.Scatter(
                        x=recent_df["cycle"],
                        y=recent_df[sensor],
                        mode="lines+markers",
                        name=SENSOR_LABELS.get(sensor, sensor),
                        line=dict(width=2)
                    )
                )

            fig_monitor.update_layout(
                height=420,
                paper_bgcolor="#FFFFFF",
                plot_bgcolor="#FFFFFF",
                font=dict(
                    color="#000000",
                    family="Arial",
                    size=12
                ),
                title_font=dict(color="#000000"),
                xaxis=dict(
                    title="Engine Cycle",
                    title_font=dict(color="#000000"),
                    tickfont=dict(color="#000000"),
                    color="#000000",
                    gridcolor="#e2e8f0",
                    zerolinecolor="#cbd5e1"
                ),
                yaxis=dict(
                    title="Sensor Reading",
                    title_font=dict(color="#000000"),
                    tickfont=dict(color="#000000"),
                    color="#000000",
                    gridcolor="#e2e8f0",
                    zerolinecolor="#cbd5e1"
                ),
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="right",
                    x=1,
                    font=dict(color="#000000")
                ),
                margin=dict(l=15, r=15, t=45, b=15)
            )



            st.plotly_chart(
                fig_monitor,
                use_container_width=True,
                key="realtime_monitor_chart"
            )

        else:
            st.info("Select at least one sensor to view its trend.")

    # MONITORING INFORMATION
    st.markdown(
        f"""
        <div style="
            background:#f8fafc;
            border:1px solid #e2e8f0;
            border-radius:10px;
            padding:15px;
            margin-top:15px;
        ">
            <div style="
                color:#334155;
                font-size:14px;
                font-weight:700;
            ">ℹ️ Monitoring Information</div>
            <div style="
                color:#475569;
                font-size:12px;
                line-height:1.8;
                margin-top:7px;
            ">
                Latest available dataset reading: Cycle {current_cycle}.<br/>
                Trend window: Last 30 recorded cycles.<br/>
                RUL and health values are based on the currently loaded
                prediction and engine data.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==========================================================================
# PAGE — SENSOR ANOMALY DETECTION
# ==========================================================================
elif page == "🔍 Anomaly Detection":

    anomaly_df, overall_status, abnormal_count = detect_sensor_anomalies(
        engine_df
    )

    status_colors = {
        "Normal": "#16a34a",
        "Warning": "#d97706",
        "Critical": "#dc2626"
    }

    status_color = status_colors.get(overall_status, "#64748b")

    # PAGE HEADER
    st.markdown(
        """
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-radius:14px;
            padding:20px;
            margin-bottom:18px;
            color:#111827;
        ">
            <div style="
                font-size:22px;
                font-weight:800;
                color:#111827;
            ">🔍 Sensor Anomaly Analysis</div>
            <div style="
                font-size:13px;
                color:#475569;
                margin-top:7px;
            ">
                Detect unusual sensor readings and identify abnormal
                engine conditions.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    # KPI METRICS
    a1, a2, a3 = st.columns(3)

    with a1:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:18px;
                min-height:105px;
            ">
                <div style="color:#475569;font-size:13px;font-weight:600;">
                    Overall Anomaly Status
                </div>
                <div style="
                    color:{status_color};
                    font-size:25px;
                    font-weight:800;
                    margin-top:10px;
                ">{overall_status}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with a2:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:18px;
                min-height:105px;
            ">
                <div style="color:#475569;font-size:13px;font-weight:600;">
                    Abnormal Sensors
                </div>
                <div style="
                    color:#dc2626;
                    font-size:25px;
                    font-weight:800;
                    margin-top:10px;
                ">{abnormal_count}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with a3:
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:18px;
                min-height:105px;
            ">
                <div style="color:#475569;font-size:13px;font-weight:600;">
                    Sensors Analysed
                </div>
                <div style="
                    color:#2563eb;
                    font-size:25px;
                    font-weight:800;
                    margin-top:10px;
                ">{len(anomaly_df)}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)

    # ENGINE STATUS
    st.markdown(
        f"""
        <div style="
            background:#ffffff;
            border:1px solid #e2e8f0;
            border-left:6px solid {status_color};
            border-radius:12px;
            padding:18px 20px;
            margin-bottom:18px;
        ">
            <div style="
                color:{status_color};
                font-size:19px;
                font-weight:800;
            ">
                {overall_status} — Engine #{int(engine_id):02d}
            </div>
            <div style="
                color:#475569;
                font-size:13px;
                margin-top:8px;
            ">
                Dataset: {fd_choice}
                &nbsp; | &nbsp;
                Current Cycle: {cycle_now}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if anomaly_df.empty:

        st.warning(
            "Not enough valid sensor data to perform anomaly detection."
        )

    else:

        # RESULTS TABLE HEADER
        st.markdown(
            """
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-radius:12px;
                padding:16px 20px;
                margin-bottom:12px;
            ">
                <div style="
                    color:#111827;
                    font-size:18px;
                    font-weight:800;
                ">📊 Sensor Anomaly Results</div>
                <div style="
                    color:#475569;
                    font-size:13px;
                    margin-top:5px;
                ">
                    Latest sensor condition and historical anomaly count.
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        display_df = anomaly_df.copy()

        display_df["Status"] = display_df["Latest Status"].map(
            lambda x: "🔴 Anomaly" if x == "Anomaly" else "🟢 Normal"
        )

        st.dataframe(
            display_df[
                [
                    "Sensor",
                    "Sensor Name",
                    "Latest Value",
                    "Anomaly Count",
                    "Status"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        # ABNORMAL SENSOR ALERTS
        abnormal_df = anomaly_df[
            anomaly_df["Latest Status"] == "Anomaly"
        ]

        st.markdown(
            """
            <div style="
                color:#111827;
                font-size:19px;
                font-weight:800;
                margin-top:22px;
                margin-bottom:12px;
            ">🚨 Abnormal Sensors</div>
            """,
            unsafe_allow_html=True
        )

        if not abnormal_df.empty:

            for _, row in abnormal_df.iterrows():

                st.markdown(
                    f"""
                    <div style="
                        background:#fff7ed;
                        border:1px solid #fed7aa;
                        border-left:5px solid #ea580c;
                        border-radius:10px;
                        padding:15px 18px;
                        margin-bottom:12px;
                        color:#7c2d12;
                        line-height:1.8;
                    ">
                        <div style="
                            color:#9a3412;
                            font-size:16px;
                            font-weight:800;
                        ">
                            ⚠️ {row['Sensor Name']}
                        </div>
                        <div style="color:#7c2d12;font-size:13px;">
                            Sensor ID: {row['Sensor']}
                        </div>
                        <div style="color:#7c2d12;font-size:13px;">
                            Latest Reading: {row['Latest Value']:.3f}
                        </div>
                        <div style="color:#7c2d12;font-size:13px;">
                            Historical Anomalies: {row['Anomaly Count']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        else:

            st.markdown(
                """
                <div style="
                    background:#f0fdf4;
                    border:1px solid #bbf7d0;
                    border-left:5px solid #16a34a;
                    border-radius:10px;
                    padding:15px 18px;
                    color:#166534;
                    font-weight:600;
                ">
                    ✅ No abnormal sensor readings detected in the latest cycle.
                </div>
                """,
                unsafe_allow_html=True
            )

        # HISTORICAL ANOMALY CHART
        st.markdown(
            """
            <div style="
                color:#111827;
                font-size:19px;
                font-weight:800;
                margin-top:24px;
                margin-bottom:10px;
                color:#166534;
            ">📈 Historical Anomaly Count by Sensor</div>
            """,
            unsafe_allow_html=True
        )

        chart_df = anomaly_df.sort_values(
            "Anomaly Count",
            ascending=True
        )

        fig_anomaly = go.Figure()

        fig_anomaly.add_trace(
            go.Bar(
                x=chart_df["Anomaly Count"],
                y=chart_df["Sensor Name"],
                orientation="h",
                marker=dict(
                    color=[
                        "#dc2626" if x == "Anomaly" else "#16a34a"
                        for x in chart_df["Latest Status"]
                    ]
                ),
                text=chart_df["Anomaly Count"],
                textposition="auto",
                textfont=dict(
                    color="#FFFFFF",
                    size=12
                )
            )
        )

        fig_anomaly.update_layout(
            height=550,
            paper_bgcolor="#353535",
            plot_bgcolor="#4e4e4e",
            font=dict(
                color="#1f2937",
                family="Arial",
                size=12
            ),
            xaxis=dict(
                title="Historical Anomaly Count",
                color="#FFFFFF",
                gridcolor="#e2e8f0",
                zerolinecolor="#cbd5e1"
            ),
            yaxis=dict(
                title="Sensor",
                color="#FFFFFF",
                gridcolor="#ffffff"
            ),
            margin=dict(
                l=10,
                r=20,
                t=20,
                b=20
            ),
            showlegend=False
        )

        st.plotly_chart(
            fig_anomaly,
            use_container_width=True,
            key="sensor_anomaly_chart"
        )

        st.markdown(
            """
            <div style="
                background:#f8fafc;
                border:1px solid #e2e8f0;
                border-radius:8px;
                padding:12px 15px;
                color:#475569;
                font-size:12px;
                margin-top:10px;
            ">
                <b style="color:#334155;">Detection Method:</b>
                Isolation Forest
                &nbsp; | &nbsp;
                <b style="color:#334155;">Contamination:</b> 5%
                <br/>
                Analysis is based on the selected engine's historical readings.
            </div>
            """,
            unsafe_allow_html=True
        )


# ==========================================================================
# PAGE 4 — MAINTENANCE
# ==========================================================================
elif page == "🔧 Maintenance":

    # --------------------------------------------------
    # LOAD PREDICTIVE MAINTENANCE RESULTS
    # --------------------------------------------------
    MAINTENANCE_PATH = os.path.join(
        BASE_DIR,
        "predictive_maintenance_results.csv"
    )

    maintenance_row = None

    try:
        if os.path.exists(MAINTENANCE_PATH):

            maintenance_df = pd.read_csv(MAINTENANCE_PATH)

            maintenance_row = maintenance_df[
                maintenance_df["engine"] == int(engine_id)
            ]

            if not maintenance_row.empty:
                maintenance_row = maintenance_row.iloc[0]

    except Exception as e:
        st.error(f"Predictive maintenance data error: {e}")

    # --------------------------------------------------
    # EXISTING KPI CARDS
    # --------------------------------------------------
    m1, m2, m3 = st.columns(3)

    with m1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted RUL</div>
                <div class="kpi-value">{rul_pred:,.1f} cycles</div>
                <div class="kpi-sub">
                    {'Improved model prediction' if model_used else 'Heuristic estimate'}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Engine Health</div>
                <div class="kpi-value" style="color:{health_color};">
                    {health_label}
                </div>
                <div class="kpi-sub">Current engine condition</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with m3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Risk Status</div>
                <div class="kpi-value" style="color:{health_color};">
                    {risk_label}
                </div>
                <div class="kpi-sub">Engine failure risk</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # RUL TREND CHART
    # --------------------------------------------------
    rul_series, _ = predict_rul_batch(
        model, scaler, engine_df, features
    )

    st.markdown(
        """
        <div class="panel-card">
            <div class="panel-title">RUL Trend Across Cycles</div>
            <div class="panel-sub">
                Predicted remaining useful life across engine cycles.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    fig3 = go.Figure()

    valid_mask = ~np.isnan(rul_series)

    fig3.add_trace(
        go.Scatter(
            x=engine_df.loc[valid_mask, "cycle"],
            y=rul_series[valid_mask],
            mode="lines",
            line=dict(color="#dc2626", width=2),
            fill="tozeroy",
            fillcolor="rgba(220,38,38,0.08)",
            name="Predicted RUL"
        )
    )

    fig3.add_hline(
        y=30,
        line_dash="dash",
        line_color="#f59e0b",
        annotation_text="Critical threshold"
    )

    fig3.update_layout(
        **styled_layout(
            height=320,
            margin=dict(l=10, r=10, t=20, b=10),
            xaxis_title="Engine Cycle",
            yaxis_title="Predicted RUL"
        )
    )
    apply_global_chart_style(fig3)
    st.plotly_chart(
        fig3,
        use_container_width=True,
        key="maint_rul_trend_chart"
    )

    # --------------------------------------------------
    # PREDICTIVE MAINTENANCE RESULTS
    # --------------------------------------------------
    
    st.markdown("---")
    st.markdown(
        """
        <div class="panel-card">
            <div class="panel-title">Predictive Maintenance Analysis</div>
            <div class="panel-sub">
                Maintenance decision based on RUL, health score,
                risk and sensor anomaly analysis.
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    if maintenance_row is not None:

        decision = str(maintenance_row["maintenance_decision"])
        priority = str(maintenance_row["maintenance_priority"])
        recommendation = str(maintenance_row["recommendation"])

        anomaly_status = str(maintenance_row["anomaly_status"])
        anomaly_count = int(maintenance_row["anomaly_count"])
        anomaly_percentage = float(
            maintenance_row["anomaly_percentage"]
        )

        maintenance_colors = {
            "Critical": "#dc2626",
            "Warning": "#d97706",
            "Monitor": "#2563eb",
            "Normal": "#16a34a"
        }

        priority_color = maintenance_colors.get(
            priority, "#64748b"
        )

        p1, p2, p3 = st.columns(3)

        with p1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Maintenance Decision</div>
                    <div class="kpi-value" style="font-size:20px;">
                        {decision}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with p2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Maintenance Priority</div>
                    <div class="kpi-value" style="color:{priority_color};">
                        {priority}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with p3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Health Score</div>
                    <div class="kpi-value">
                        {float(maintenance_row['health_score']):.2f}/100
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # --------------------------------------------------
    # SENSOR ANOMALY INFORMATION
    # --------------------------------------------------

        st.markdown("""
            <style>
            /* Anomaly Summary heading */
            .anomaly-summary-heading {
                color: #000000 !important;
                font-size: 22px;
                font-weight: 700;
                margin-bottom: 15px;
            }

            /* Metric labels */
            div[data-testid="stMetricLabel"] p {
                color: #000000 !important;
                font-weight: 600 !important;
            }

            /* Metric values */
            div[data-testid="stMetricValue"] {
                color: #000000 !important;
                font-weight: 700 !important;
            }

            /* Metric delta text */
            div[data-testid="stMetricDelta"] {
                color: #000000 !important;
            }

            /* Mobile responsive spacing */
            @media (max-width: 640px) {
                .anomaly-summary-heading {
                    font-size: 19px;
                }

                div[data-testid="stMetricValue"] {
                    font-size: 22px !important;
                }

                div[data-testid="stMetricLabel"] p {
                    font-size: 12px !important;
                    color: #000000 !important;
                }
            }
            </style>
        """, unsafe_allow_html=True)

        st.markdown(
            '<div class="anomaly-summary-heading">Sensor Anomaly Summary</div>',
            unsafe_allow_html=True
        )

        st.markdown("""
            <style>
            div[data-testid="stMetric"] label,
            div[data-testid="stMetric"] [data-testid="stMetricLabel"],
            div[data-testid="stMetric"] [data-testid="stMetricLabel"] *,
            div[data-testid="stMetric"] label p {
                color: #000000 !important;
                -webkit-text-fill-color: #000000 !important;
                opacity: 1 !important;
            }
            </style>
        """, unsafe_allow_html=True)

        a1, a2, a3 = st.columns(3)

        a1.metric("Anomaly Status", anomaly_status)
        a2.metric("Abnormal Readings", f"{anomaly_count:,}")
        a3.metric(
            "Anomaly Percentage",
            f"{anomaly_percentage:.2f}%"
        )


        # RECOMMENDATION
        st.markdown(
            f"""
            <div style="
                background:#ffffff;
                border:1px solid #e2e8f0;
                border-left:5px solid {priority_color};
                border-radius:10px;
                padding:18px;
                margin-top:15px;
                color:#1e293b;
            ">
                <div style="
                    font-size:17px;
                    font-weight:700;
                    margin-bottom:8px;
                    color:#0f172a;
                ">
                    Maintenance Recommendation
                </div>
                <div style="font-size:14px;line-height:1.7;">
                    {recommendation}
                </div>
                <div style="
                    margin-top:12px;
                    font-size:12px;
                    color:#64748b;
                ">
                    Engine ID: {int(engine_id)}
                    &nbsp; | &nbsp;
                    Cycle: {int(maintenance_row['cycle'])}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:
        st.warning(
            f"No predictive maintenance result found for "
            f"Engine #{int(engine_id):02d}. "
            "Run predictive_maintenance.py to generate updated results."
        )

    # --------------------------------------------------
    # EXISTING MAINTENANCE ALERT
    # --------------------------------------------------
    if rul_pred < 30:

        st.error(
            f"Maintenance Alert: Engine #{int(engine_id):02d} "
            f"has only {rul_pred:.1f} cycles of predicted RUL. "
            "Inspection is recommended."
        )

    else:

        st.success(
            f"Predicted RUL: {rul_pred:.1f} cycles. "
            "Continue monitoring the engine condition."
        )

    # --------------------------------------------------
    # EXISTING AI RECOMMENDATION PANEL
    # --------------------------------------------------
    render_ai_recommendation_panel(
        rul_pred,
        health_label,
        hpc_change,
        risk_label,
        cycle_now
    )



st.markdown("""
    <style>
    div[data-testid="stCaptionContainer"] p {
        color: #1e293b !important;
        -webkit-text-fill-color: #1e293b !important;
        opacity: 1 !important;
    }
    </style>
""", unsafe_allow_html=True)


st.caption(
    f"AeroGuard · Safer Skies, Smarter Engines · Dataset: {fd_choice} · "
    f"Model: {'loaded' if model is not None else 'not found — showing heuristic RUL'}"
)


