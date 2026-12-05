# ⚡ Smart Grid Intelligence: Predicting Electricity Demand & Detecting Anomalies

An end-to-end ML system for electricity utilities built on the **UCI Individual Household Electric Power
Consumption** dataset (2,075,259 one-minute readings, Dec 2006 to Nov 2010). It has two tasks:

| Task | Type | Target | Use |
|---|---|---|---|
| Anomaly detection | Binary classification | `is_anomaly` (0 normal / 1 anomaly) | theft, equipment faults, meter malfunctions |
| Load forecasting | Regression | `Global_active_power` at *t + 1 h* | generation scheduling, rolled out to 48 h |

Both tasks share **one preprocessing + feature pipeline** and **one MLflow parent run**. The models are
served through a **4-page Streamlit dashboard**.

---

## 1. Architecture / data flow

```mermaid
flowchart LR
    A[Input data<br/>UCI 1-min readings] --> B[Preprocessing<br/>'?' handling · hourly resample]
    B --> C[Feature engineering<br/>utils/features.py]
    C --> D1[Classification pipeline<br/>hourly readings + features]
    C --> D2[Regression pipeline<br/>temporal · lag · rolling features]
    D1 --> E1[Classification model] --> F1[Anomaly prediction<br/>yes/no + confidence]
    D2 --> E2[Regression model] --> F2[Next-hour demand forecast]
    E1 & E2 --> G[MLflow layer<br/>experiments · params · metrics · artifacts · registry]
    F1 & F2 --> H[Streamlit layer<br/>live status · alerts · forecast charts · trends]
    G --> H
```

| Stage | Code | Output |
|---|---|---|
| Input data | `data/download_data.py` | `data/raw/household_power_consumption.txt` |
| Preprocessing | `DataPreprocessor` | hourly frame, `missing_ratio`, outage handling |
| Labelling | `AnomalyLabeler` | `power_zscore`, `anomaly_type`, `anomaly_category`, `is_anomaly` |
| Feature engineering | `TemporalFeatures`, `LagFeatures`, `RollingFeatures`, `InteractionFeatures` | `data/household_power_clean.csv` |
| Classification pipeline | `models/train_anomaly.py` | `models/artifacts/anomaly_model.joblib` |
| Regression pipeline | `models/train_forecast.py` | `models/artifacts/forecast_model.joblib` |
| MLflow tracking | `models/unified_pipeline.py`, `utils/tracking.py` | `mlflow.db` + `mlruns/` |
| Streamlit dashboard | `app/streamlit_app.py`, `utils/inference.py` | interactive app |

## 2. Repository structure

```
smart_grid_uci/
├── data/
│   ├── download_data.py          # fetches UCI dataset, cleans, resamples, labels, engineers features
│   └── household_power_clean.csv # processed hourly data (generated)
├── utils/
│   ├── features.py               # feature engineering classes + FeaturePipeline (fit/transform/save/load)
│   ├── estimators.py             # IsolationForest wrapper, naive baseline, ensemble, SMOTE helper
│   ├── evaluation.py             # metrics, threshold tuning, confusion matrix / ROC / residual plots
│   ├── tracking.py               # MLflow wrapper: nested runs, artifacts, model registry
│   ├── inference.py              # serving helpers for the app and batch scoring
│   └── config.py                 # paths and constants
├── models/
│   ├── train_anomaly.py          # classification training
│   ├── train_forecast.py         # regression training
│   ├── unified_pipeline.py       # combined MLflow runs (parent + children)
│   └── artifacts/                # saved models, feature_pipeline.json, reports/ (generated)
├── app/
│   └── streamlit_app.py          # dashboard application
├── notebooks/
│   └── 01_eda_smart_grid.ipynb   # EDA: 8 key analyses + 20 questions
├── mlruns/                       # MLflow run artifacts (generated)
├── requirements.txt
└── README.md
```

## 3. Setup and run

```bash
# 1. environment
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. data: download (~20 MB zip), clean, resample, label, engineer features
python data/download_data.py
#    already have the file?  python data/download_data.py --raw path/to/household_power_consumption.txt

# 3. train everything under one MLflow parent run (~5-10 min on a laptop)
python models/unified_pipeline.py                # add --with-sarima for the SARIMA baseline
#    or each task on its own:
python models/train_anomaly.py
python models/train_forecast.py --horizon 1

# 4. inspect experiments
mlflow ui --backend-store-uri sqlite:///mlflow.db     # http://127.0.0.1:5000

# 5. dashboard
streamlit run app/streamlit_app.py

# 6. EDA
jupyter notebook notebooks/01_eda_smart_grid.ipynb
```

Offline smoke test without downloading anything: `python data/download_data.py --synthetic 240`
writes UCI-format synthetic data so the pipeline can be checked end to end, and then
`python models/unified_pipeline.py --fast` runs a quick training pass. **Synthetic data is for testing
only. Report results from the real UCI data.**

## 4. Preprocessing

* `?` values are read as NaN, and the file is reindexed to a complete 1-minute grid so gaps are explicit.
* **Hourly aggregation:** power, voltage and intensity are averaged over the available minutes. Sub-meters
  (Wh) are summed and scaled up for missing minutes. `missing_ratio` records the share of missing minutes.
* **Gaps:** gaps of up to 3 h are time-interpolated. Longer gaps (complete meter silence) are recorded as **0 kW**,
  which is what a utility sees during an outage, bypass or meter failure. They become `zero_reading`
  anomalies and are **excluded from forecasting** targets and metrics, because they are not demand.

## 5. Anomaly labels (Section 9.2 rules)

| Rule | Condition | `anomaly_type` | Dashboard category |
|---|---|---|---|
| Zero reading | power ≤ 0.01 kW during usage hours (06-23 h), or a zero run ≥ 3 h | `zero_reading` | Malfunction |
| Extreme peak | power > 99.9th percentile **or** > historical max × 1.5 | `extreme_peak` | Fault |
| Statistical outlier | \|z\| > 3 | `statistical_outlier` | Fault (z > 0) / Theft (z < 0) |

The z-score is computed against the **same hour of day over the previous 28 days**, using past data only.
A plain rolling z-score over all hours is dominated by the daily cycle (a normal 8 pm peak looks like an
outlier against a 24 h window), and in testing it flagged almost nothing. Priority when several rules
match: zero > peak > outlier.

## 6. Feature engineering (80 features)

| Group | Features |
|---|---|
| Raw (hourly) | 7 measurements + `missing_ratio` |
| Temporal | `hour`, `day_of_week`, `month`, `day_of_year`, `season`, `hour_sin/cos`, `dow_sin/cos`, `month_sin/cos` |
| Flags | `is_weekend`, `is_night`, `is_morning_peak`, `is_evening_peak`, `is_peak` |
| Lags | power 1, 2, 3, 6, 12, 24, 48, 168 h · each sub-meter 1 and 24 h · reactive/voltage 1 h · `power_diff_1/24` |
| Rolling | mean/std/max/min over 3, 6, 12, 24, 48 h · same-hour 7-day mean/std/deviation · voltage std, reactive mean |
| Interaction | `reactive_active_ratio`, `submeter_ratio`, `unmetered_ratio`, `Unmetered`, `Sub_metering_total`, `voltage_power_interaction`, `apparent_power`, `power_factor`, per-sub-meter shares, `hours_since_anomaly` |

**Leakage controls**

* `power_zscore` defines the label, so it is removed from the classifier inputs.
* Rolling features use data up to and including hour *t*. The forecasting target is *t + 1*.
* `hours_since_anomaly` only looks at earlier hours.
* All splits are chronological (70 / 15 / 15), never shuffled.

## 7. Models

**Classification:** each model handles class imbalance in a different way.

| Model | Imbalance handling |
|---|---|
| Logistic Regression (+ scaling) | `class_weight='balanced'` |
| Random Forest | `class_weight='balanced_subsample'` |
| Gradient Boosting | balanced `sample_weight` |
| XGBoost | `scale_pos_weight = neg/pos` |
| Isolation Forest | unsupervised, `contamination` = training anomaly rate |
| Extra Trees | SMOTE oversampling |

The decision threshold of every model is tuned for F1 on the **validation** split. The champion is picked
on validation F1, and the test split is reported untouched.

**Regression:** Naive persistence baseline · Ridge · Random Forest · Gradient Boosting ·
HistGradientBoosting · XGBoost · LightGBM · SARIMA(1,0,1)(1,1,1,24) (optional) · Ensemble (mean of the best 3).
The champion is the model with the lowest validation RMSE. The dashboard's 1-48 h forecast rolls the next-hour
model forward recursively and recomputes lag and rolling features at each step. Exogenous readings use the
value from the same hour one week earlier.

## 8. MLflow

* **Parent run** `unified_smart_grid_pipeline` logs the dataset profile, feature counts, horizon and
  `feature_pipeline.json`.
* **Child runs** `clf_*` / `reg_*` (one per model) log the params `model_type`, `n_features`,
  `forecast_horizon`, the imbalance strategy and the threshold. They also log every validation and test
  metric, latency, and these artifacts: confusion matrix, ROC curve, residual plot, forecast plot,
  feature-importance CSV, and the serialized model.
* **Model Registry:** `smart_grid_anomaly_detector` and `smart_grid_load_forecaster`. The champion version gets
  the alias **`champion`**, so you can load it with `mlflow.sklearn.load_model("models:/smart_grid_load_forecaster@champion")`.

## 9. Streamlit dashboard

| Page | Contents |
|---|---|
| Real-Time Overview | load gauge, 24 h metrics, 24 h trend + 24 h forecast overlay, active-anomaly alert, inference latency (replay any hour) |
| Anomaly Detection | timeline with anomaly highlighting, Theft / Fault / Malfunction filter, confidence filter, detail table with confidence scores, CSV export, classifier evaluation |
| Load Forecasting | horizon slider (1-48 h), historical vs predicted (+ actuals when available), RMSE/MAE/R²/MAPE, model comparison, feature importance |
| Batch Analysis | upload a raw UCI file or a datetime CSV, run bulk predictions, download results, sample template |

## 10. Results (fill in after running on the UCI data)

| Classification | Target | Achieved |
|---|---|---|
| Accuracy | > 80 % | |
| Precision | > 0.70 | |
| Recall | > 0.80 | |
| F1 | > 0.75 | |
| ROC-AUC | > 0.85 | |

| Regression | Target | Achieved |
|---|---|---|
| RMSE | < 1.0 kW | |
| MAE | < 0.8 kW | |
| R² | > 0.85 | |
| MAPE | < 10 % | |

Values come from `models/artifacts/training_summary.json` or the MLflow UI. Note that next-hour household load
is noisy. If R² or MAPE fall short of target, report the honest figure alongside the naive baseline. Beating
persistence is the meaningful comparison.

## 11. Deliverables checklist

| Deliverable | Location |
|---|---|
| Cleaned dataset | `data/household_power_clean.csv` (created by step 2) |
| EDA notebook | `notebooks/01_eda_smart_grid.ipynb` |
| Training scripts | `models/train_anomaly.py`, `models/train_forecast.py`, `models/unified_pipeline.py` |
| MLflow experiments | `mlflow.db` + `mlruns/` (created by step 3) |
| Registered models | `smart_grid_anomaly_detector@champion`, `smart_grid_load_forecaster@champion` |
| Streamlit application | `app/streamlit_app.py` |
| Feature engineering module | `utils/features.py` |
| Documentation | this README |
