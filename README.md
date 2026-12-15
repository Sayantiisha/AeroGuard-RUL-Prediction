# 🛩️ AeroGuard – Aircraft Engine Intelligence

### Real-Time Aircraft Engine Health Monitoring, Remaining Useful Life Prediction & Predictive Maintenance

AeroGuard is a machine learning-based aircraft engine health monitoring and predictive maintenance application built using NASA C-MAPSS turbofan engine degradation data. It analyzes engine sensor readings, predicts Remaining Useful Life (RUL), detects abnormal sensor behavior, evaluates engine health, and provides maintenance recommendations through an interactive Streamlit dashboard.

---

## 🚀 Key Features

### 1. Remaining Useful Life (RUL) Prediction
- Predicts the estimated remaining useful life of aircraft engines.
- Uses a trained Gradient Boosting Regressor.
- Applies feature engineering to improve prediction performance.

### 2. Engine Health Monitoring
- Calculates engine health scores.
- Displays engine health conditions.
- Provides engine-specific monitoring insights.

### 3. Engine Failure Risk Detection
- Classifies engine conditions into:
  - Normal
  - Warning
  - Critical
- Generates maintenance alerts based on predicted RUL.

### 4. Sensor Anomaly Detection
- Identifies abnormal sensor readings.
- Detects unusual engine operating patterns.
- Displays anomaly status and affected sensor information.

### 5. Predictive Maintenance
- Generates maintenance recommendations.
- Identifies maintenance priorities.
- Helps support proactive maintenance planning.

### 6. Real-Time Engine Monitoring
- Simulates cycle-by-cycle engine monitoring.
- Displays updated RUL predictions.
- Tracks engine risk status and maintenance alerts.
- Visualizes recent sensor readings and trends.

### 7. Interactive Dashboard
- Engine selection and monitoring.
- RUL prediction visualization.
- Engine health and risk indicators.
- Sensor data analysis.
- Maintenance insights.

---

## 🧠 Machine Learning Approach

AeroGuard uses a Gradient Boosting Regressor for Remaining Useful Life prediction.

### Feature Engineering

The model uses engineered features such as:

- Engine cycle
- Fan inlet temperature
- LPC outlet temperature
- HPC outlet temperature
- Temperature difference
- HPC temperature rolling mean
- HPC temperature rolling standard deviation
- Rolling temperature averages
- HPC temperature trend
- Cycle-temperature interaction

### Model Evaluation Metrics

Model performance is evaluated using:

| Metric | Description |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Model Persistence | Joblib |
| Visualization | Plotly |
| Dashboard | Streamlit |
| Development | Jupyter Notebook, VS Code |
| Version Control | Git, GitHub |


<!-- 
## 📂 Project Structure

Project Structure

AeroGuard-RUL-Prediction/
│
├── app.py
├── train_improved_rul.py
├── engine_health.py
├── predictive_maintenance.py
├── realtime_monitor.py
├── sensor_anomaly.py
│
├── data/
│   ├── train_FD001_descriptive.csv
│   ├── train_FD002_descriptive.csv
│   ├── train_FD003_descriptive.csv
│   ├── train_FD004_descriptive.csv
│   ├── test_FD001_descriptive.csv
│   ├── test_FD002_descriptive.csv
│   ├── test_FD003_descriptive.csv
│   └── test_FD004_descriptive.csv
│
├── gradient_boosting_model.pkl
├── scaler.pkl
├── improved_rul_model.pkl
├── improved_scaler.pkl
├── improved_rul_features.pkl
│
├── engine_health_scores.csv
├── predictive_maintenance_results.csv
├── realtime_monitor_results.csv
├── sensor_anomaly_results.csv
├── sensor_anomaly_details.csv
│
├── model_comparison.csv
├── independent_test_comparison.csv
├── feature_engineering_model_comparison.csv
├── rul_target_comparison.csv
├── rul_trend_engine_1.csv
│
├── real-time-aircraft-engine-failure-prediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
--- -->

## 📂 Project Structure

```text
AeroGuard-RUL-Prediction/
│
├── app.py
├── train_improved_rul.py
├── engine_health.py
├── predictive_maintenance.py
├── realtime_monitor.py
├── sensor_anomaly.py
│
├── data/
│   ├── train_FD001_descriptive.csv
│   ├── train_FD002_descriptive.csv
│   ├── train_FD003_descriptive.csv
│   ├── train_FD004_descriptive.csv
│   ├── test_FD001_descriptive.csv
│   ├── test_FD002_descriptive.csv
│   ├── test_FD003_descriptive.csv
│   └── test_FD004_descriptive.csv
│
├── gradient_boosting_model.pkl
├── scaler.pkl
├── improved_rul_model.pkl
├── improved_scaler.pkl
├── improved_rul_features.pkl
│
├── engine_health_scores.csv
├── predictive_maintenance_results.csv
├── realtime_monitor_results.csv
├── sensor_anomaly_results.csv
├── sensor_anomaly_details.csv
│
├── model_comparison.csv
├── independent_test_comparison.csv
├── feature_engineering_model_comparison.csv
├── rul_target_comparison.csv
├── rul_trend_engine_1.csv
│
├── real-time-aircraft-engine-failure-prediction.ipynb
├── requirements.txt
├── README.md
└── .gitignore
```


## 📊 Dataset

This project uses the **NASA C-MAPSS (Commercial Modular Aero-Propulsion System Simulation)** turbofan engine degradation dataset.

The dataset contains simulated aircraft engine sensor measurements under different operating conditions and degradation scenarios.

### Supported Dataset Subsets

- FD001
- FD002
- FD003
- FD004

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/Sayantiisha/AeroGuard-RUL-Prediction.git
cd AeroGuard-RUL-Prediction
```

### 2. Create a Virtual Environment

```bash
python -m venv aeroguard
```

### 3. Activate the Environment

Windows PowerShell:

```powershell
.\aeroguard\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Run the Application

Start the Streamlit application:

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the AeroGuard dashboard.

---

## 🎯 Project Objectives

The main objectives of AeroGuard are:

- Estimate the Remaining Useful Life of aircraft engines.
- Monitor engine health using sensor data.
- Identify abnormal sensor behavior.
- Detect potential engine failure risks.
- Generate predictive maintenance recommendations.
- Demonstrate machine learning applications in predictive maintenance.

---

## 🔮 Future Enhancements

- Integration with live IoT sensor data streams.
- Advanced deep learning-based RUL prediction.
- Automated model retraining and monitoring.
- Enhanced anomaly detection techniques.
- Cloud-based monitoring and deployment improvements.

---

## ⚠️ Disclaimer

AeroGuard is an educational and portfolio project developed for machine learning and predictive maintenance demonstration purposes.

Its predictions and maintenance recommendations are not certified for real-world aircraft operations or aviation safety decisions.

---

## 👩‍💻 Author

**Sayanti Das**

- GitHub: https://github.com/Sayantiisha

---

⭐ If you find this project interesting, feel free to explore the repository and its implementation.

**AeroGuard – Safer Skies, Smarter Engines.**