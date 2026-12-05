"""Serving helpers used by the Streamlit app and batch scoring."""
from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from utils.config import ANOMALY_MODEL_PATH, FORECAST_MODEL_PATH, PIPELINE_PATH
from utils.features import (
    HOURLY_BASE_COLUMNS,
    POWER,
    RAW_COLUMNS,
    DataPreprocessor,
    FeaturePipeline,
    recursive_forecast,
)


def load_artifacts(
    anomaly_path: Path = ANOMALY_MODEL_PATH,
    forecast_path: Path = FORECAST_MODEL_PATH,
    pipeline_path: Path = PIPELINE_PATH,
) -> dict:
    return {
        "anomaly": joblib.load(anomaly_path) if Path(anomaly_path).exists() else None,
        "forecast": joblib.load(forecast_path) if Path(forecast_path).exists() else None,
        "pipeline": FeaturePipeline.load(pipeline_path) if Path(pipeline_path).exists() else None,
    }


def prepare_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Accept raw UCI minute data, minute data with a datetime column, or hourly data."""
    pre = DataPreprocessor()
    if {"Date", "Time"}.issubset(df.columns):
        return pre.to_hourly(DataPreprocessor.parse_raw(df))
    if "datetime" not in df.columns:
        raise ValueError("CSV needs either Date+Time columns (raw UCI format) or a 'datetime' column.")
    missing = [c for c in RAW_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing columns: {missing}")
    d = df.copy()
    d["datetime"] = pd.to_datetime(d["datetime"])
    d = d.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
    for c in RAW_COLUMNS:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    step = d.index.to_series().diff().median()
    if step is not pd.NaT and step < pd.Timedelta(hours=1):
        return pre.to_hourly(d[RAW_COLUMNS].asfreq("min"))
    cols = [c for c in HOURLY_BASE_COLUMNS if c in d.columns]
    return pre.fill_hourly(d[cols].asfreq("h"))


def categorize(features: pd.DataFrame, flags: np.ndarray, zero_threshold: float = 0.01) -> np.ndarray:
    """Map a predicted anomaly to Theft / Fault / Malfunction for the dashboard."""
    p = features[POWER].to_numpy()
    z = features["power_zscore"].to_numpy() if "power_zscore" in features else np.zeros(len(p))
    cat = np.where(p <= zero_threshold, "Malfunction", np.where(z >= 0, "Fault", "Theft"))
    return np.where(flags == 1, cat, "Normal")


def score_anomalies(features: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    cols = bundle["feature_cols"]
    scores = bundle["model"].predict_proba(features[cols])[:, 1]
    flags = (scores >= bundle["threshold"]).astype(int)
    out = pd.DataFrame(index=features.index)
    out["anomaly_score"] = scores
    out["anomaly_pred"] = flags
    out["predicted_category"] = categorize(features, flags)
    return out


def predict_load(features: pd.DataFrame, bundle: dict) -> pd.Series:
    h = bundle.get("horizon", 1)
    pred = np.clip(bundle["model"].predict(features[bundle["feature_cols"]]), 0, None)
    return pd.Series(pred, index=features.index, name=f"forecast_t_plus_{h}h")


def forecast_ahead(hourly: pd.DataFrame, artifacts: dict, horizon: int) -> pd.DataFrame:
    b = artifacts["forecast"]
    if b.get("horizon", 1) != 1:
        raise ValueError("Recursive 1-48 h forecasts need the next-hour model: "
                         "retrain with `python models/train_forecast.py --horizon 1`.")
    return recursive_forecast(hourly, b["model"], b["feature_cols"], artifacts["pipeline"], horizon=horizon)


def batch_predict(raw: pd.DataFrame, artifacts: dict) -> tuple[pd.DataFrame, float]:
    """Full pipeline on an uploaded CSV. Returns results and per-row latency in ms."""
    t0 = time.perf_counter()
    hourly = prepare_hourly(raw)
    feats = artifacts["pipeline"].transform(hourly, add_target=False)
    out = hourly[[POWER, "Voltage", "Global_reactive_power"]].copy()
    out["rule_anomaly_type"] = feats["anomaly_type"]
    if artifacts.get("anomaly"):
        out = out.join(score_anomalies(feats, artifacts["anomaly"]))
    if artifacts.get("forecast"):
        out = out.join(predict_load(feats, artifacts["forecast"]))
    latency_ms = (time.perf_counter() - t0) * 1000 / max(len(out), 1)
    return out.reset_index(), latency_ms
