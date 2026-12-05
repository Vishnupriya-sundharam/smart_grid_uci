"""Central paths and constants shared by every stage of the pipeline."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
CLEAN_DATA_PATH = DATA_DIR / "household_power_clean.csv"

ARTIFACT_DIR = ROOT / "models" / "artifacts"
PIPELINE_PATH = ARTIFACT_DIR / "feature_pipeline.json"
ANOMALY_MODEL_PATH = ARTIFACT_DIR / "anomaly_model.joblib"
FORECAST_MODEL_PATH = ARTIFACT_DIR / "forecast_model.joblib"
SUMMARY_PATH = ARTIFACT_DIR / "training_summary.json"
REPORTS_DIR = ARTIFACT_DIR / "reports"

MLRUNS_DIR = ROOT / "mlruns"
# Preferred backend is SQLite (mlflow.db) with artifacts under mlruns/. utils/tracking.py
# falls back to the plain mlruns/ file store when SQLAlchemy cannot load (e.g. its DLLs
# are blocked by Windows Application Control). Set MLFLOW_TRACKING_URI to override both.
MLFLOW_SQLITE_URI = f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "smart_grid_intelligence")

ANOMALY_REGISTERED_NAME = "smart_grid_anomaly_detector"
FORECAST_REGISTERED_NAME = "smart_grid_load_forecaster"
CHAMPION_ALIAS = "champion"

UCI_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/"
    "household_power_consumption.zip"
)

RANDOM_STATE = 42