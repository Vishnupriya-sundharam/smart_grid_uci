"""
Load forecasting - regression (target: Global_active_power `horizon` hours ahead, default 1).

Compared approaches (Section 9.1):
    Naive_Persistence        baseline - previous hour's value
    Ridge                    lags + cyclical encodings + rolling stats (+ StandardScaler)
    RandomForest
    GradientBoosting
    HistGradientBoosting
    XGBoost / LightGBM       if installed
    SARIMA(1,0,1)(1,1,1,24)  optional (--with-sarima, needs statsmodels, horizon 1 only)
    Ensemble_Top3            mean of the three best ML models on validation RMSE

Hours whose current or target reading is a meter outage (zero_reading) are excluded
from training and scoring, since they are not demand. Metrics: RMSE, MAE, R2, MAPE.
The champion (lowest validation RMSE) is saved to models/artifacts/forecast_model.joblib
and registered in MLflow with the alias 'champion'. The dashboard rolls the 1-hour
model forward recursively for its 1-48 hour horizon.

Usage
    python models/train_forecast.py [--horizon 1] [--with-sarima] [--fast]
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sklearn.ensemble import (  # noqa: E402
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import RidgeCV  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from utils.config import (  # noqa: E402
    CHAMPION_ALIAS,
    CLEAN_DATA_PATH,
    FORECAST_MODEL_PATH,
    FORECAST_REGISTERED_NAME,
    RANDOM_STATE,
    REPORTS_DIR,
)
from utils.estimators import EnsembleRegressor, NaiveForecaster  # noqa: E402
from utils.evaluation import feature_importance, plot_forecast, plot_residuals, regression_metrics  # noqa: E402
from utils.features import POWER, chronological_split, forecast_feature_columns, load_clean_dataset  # noqa: E402
from utils.tracking import ExperimentTracker  # noqa: E402

try:
    from xgboost import XGBRegressor

    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False
try:
    from lightgbm import LGBMRegressor

    HAS_LGBM = True
except ImportError:  # pragma: no cover
    HAS_LGBM = False


def build_regressors(fast: bool = False) -> dict:
    n = 100 if fast else 300
    impute = ("imputer", SimpleImputer(strategy="median"))
    models = {
        "Naive_Persistence": NaiveForecaster(column=POWER),
        "Ridge": Pipeline([impute, ("scaler", StandardScaler()),
                           ("model", RidgeCV(alphas=np.logspace(-3, 3, 13)))]),
        "RandomForest": Pipeline([impute, ("model", RandomForestRegressor(
            n_estimators=n, min_samples_leaf=3, max_features=0.5, n_jobs=-1, random_state=RANDOM_STATE))]),
        "GradientBoosting": Pipeline([impute, ("model", GradientBoostingRegressor(
            n_estimators=n, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=RANDOM_STATE))]),
        "HistGradientBoosting": Pipeline([impute, ("model", HistGradientBoostingRegressor(
            max_iter=n * 2, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0,
            random_state=RANDOM_STATE))]),
    }
    if HAS_XGB:
        models["XGBoost"] = Pipeline([impute, ("model", XGBRegressor(
            n_estimators=n * 2, max_depth=6, learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
            tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1))])
    else:
        print("[forecast] xgboost not installed - skipping XGBoost")
    if HAS_LGBM:
        models["LightGBM"] = Pipeline([impute, ("model", LGBMRegressor(
            n_estimators=n * 2, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1))])
    else:
        print("[forecast] lightgbm not installed - skipping LightGBM")
    return models


def sarima_one_step(df: pd.DataFrame, train_end, window: int = 24 * 90) -> pd.Series:
    """One-step-ahead SARIMA forecasts aligned to the `target at t+1` convention."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    series = df[POWER].asfreq("h").interpolate()
    fit_series = series.loc[:train_end].iloc[-window:]
    res = SARIMAX(fit_series, order=(1, 0, 1), seasonal_order=(1, 1, 1, 24),
                  enforce_stationarity=False, enforce_invertibility=False).fit(disp=False, maxiter=50)
    full = res.apply(series.loc[fit_series.index[0]:])
    return full.predict().shift(-1)  # prediction of y[t+1] made at time t


def _log_regression_run(tracker, name, y_va, p_va, y_te, p_te, idx_te, params, out_dir, model=None,
                        feature_cols=None, input_example=None, extra_metrics=None):
    val_m, test_m = regression_metrics(y_va, p_va), regression_metrics(y_te, p_te)
    tracker.log_params(params)
    tracker.log_metrics({**{f"val_{k}": v for k, v in val_m.items()},
                         **{f"test_{k}": v for k, v in test_m.items()}, **(extra_metrics or {})})
    tracker.log_artifact(plot_residuals(y_te, p_te, f"{name} residuals (test)", out_dir / f"{name}_residuals.png"), "plots")
    tracker.log_artifact(plot_forecast(idx_te, y_te, p_te, f"{name}: last week of test", out_dir / f"{name}_forecast.png"), "plots")
    uri = None
    if model is not None:
        fi = feature_importance(model, feature_cols) if feature_cols else None
        if fi is not None:
            path = out_dir / f"{name}_feature_importance.csv"
            fi.to_csv(path, index=False)
            tracker.log_artifact(path, "feature_importance")
        uri = tracker.log_model(model, "model", input_example=input_example)
    return val_m, test_m, uri


def run_forecast_training(df: pd.DataFrame, tracker: ExperimentTracker, horizon: int = 1,
                          with_sarima: bool = False, fast: bool = False) -> dict:
    df = df.copy()
    df["target"] = df[POWER].shift(-horizon)
    feature_cols = forecast_feature_columns(df.drop(columns=["target"]))
    valid = (df["anomaly_type"] != "zero_reading") & (df["target"] > 0.01) & (df[POWER] > 0.01)
    data = df[valid].dropna(subset=feature_cols + ["target"])
    train, val, test = chronological_split(data)
    X_tr, y_tr = train[feature_cols], train["target"]
    X_va, y_va = val[feature_cols], val["target"]
    X_te, y_te = test[feature_cols], test["target"]
    print(f"[forecast] horizon={horizon}h features={len(feature_cols)} train={len(train)} val={len(val)} test={len(test)}")

    out_dir = REPORTS_DIR / "forecast"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, fitted = [], {}
    base_params = {"task": "load_forecasting", "n_features": len(feature_cols),
                   "forecast_horizon": horizon, "n_train": len(train)}

    for name, model in build_regressors(fast).items():
        with tracker.start_run(run_name=f"reg_{name}", nested=True, tags={"task": "regression", "model": name}):
            t0 = time.perf_counter()
            model.fit(X_tr, y_tr)
            train_sec = time.perf_counter() - t0
            p_va = np.clip(model.predict(X_va), 0, None)
            t1 = time.perf_counter()
            p_te = np.clip(model.predict(X_te), 0, None)
            latency = (time.perf_counter() - t1) * 1000 / len(X_te)
            val_m, test_m, uri = _log_regression_run(
                tracker, name, y_va, p_va, y_te, p_te, test.index, {**base_params, "model_type": name}, out_dir,
                model=model, feature_cols=feature_cols, input_example=X_va.head(3),
                extra_metrics={"train_seconds": train_sec, "latency_ms_per_row": latency})
        fitted[name] = {"model": model, "uri": uri, "val": val_m, "test": test_m, "p_te": p_te}
        results.append({"model": name, **{f"val_{k}": v for k, v in val_m.items()},
                        **{f"test_{k}": v for k, v in test_m.items()}, "latency_ms_per_row": latency})
        print(f"[forecast] {name:<22} val RMSE={val_m['rmse']:.3f} | test RMSE={test_m['rmse']:.3f} "
              f"MAE={test_m['mae']:.3f} R2={test_m['r2']:.3f} MAPE={test_m['mape']:.1f}%")

    # ensemble of the three best learned models
    ranked = sorted((n for n in fitted if n != "Naive_Persistence"), key=lambda n: fitted[n]["val"]["rmse"])
    top = ranked[:3]
    ens = EnsembleRegressor(estimators=[fitted[n]["model"] for n in top], names=top)
    with tracker.start_run(run_name="reg_Ensemble_Top3", nested=True, tags={"task": "regression", "model": "Ensemble"}):
        p_va, p_te = np.clip(ens.predict(X_va), 0, None), np.clip(ens.predict(X_te), 0, None)
        val_m, test_m, uri = _log_regression_run(
            tracker, "Ensemble_Top3", y_va, p_va, y_te, p_te, test.index,
            {**base_params, "model_type": "Ensemble_Top3", "members": ",".join(top)}, out_dir,
            model=ens, input_example=X_va.head(3))
    fitted["Ensemble_Top3"] = {"model": ens, "uri": uri, "val": val_m, "test": test_m, "p_te": p_te}
    results.append({"model": "Ensemble_Top3", **{f"val_{k}": v for k, v in val_m.items()},
                    **{f"test_{k}": v for k, v in test_m.items()}})
    print(f"[forecast] {'Ensemble_Top3':<22} val RMSE={val_m['rmse']:.3f} | test RMSE={test_m['rmse']:.3f} "
          f"MAE={test_m['mae']:.3f} R2={test_m['r2']:.3f}")

    if with_sarima and horizon == 1:
        try:
            preds = sarima_one_step(df, train.index.max())
            with tracker.start_run(run_name="reg_SARIMA", nested=True, tags={"task": "regression", "model": "SARIMA"}):
                p_va = preds.reindex(val.index).bfill().to_numpy()
                p_te = preds.reindex(test.index).bfill().to_numpy()
                val_m, test_m, _ = _log_regression_run(
                    tracker, "SARIMA", y_va, p_va, y_te, p_te, test.index,
                    {**base_params, "model_type": "SARIMA(1,0,1)(1,1,1,24)"}, out_dir)
            results.append({"model": "SARIMA", **{f"val_{k}": v for k, v in val_m.items()},
                            **{f"test_{k}": v for k, v in test_m.items()}})
            print(f"[forecast] {'SARIMA':<22} val RMSE={val_m['rmse']:.3f} | test RMSE={test_m['rmse']:.3f}")
        except Exception as exc:
            print(f"[forecast] SARIMA skipped: {exc}")

    comparison = pd.DataFrame(results).sort_values("val_rmse")
    comp_path = out_dir / "regression_model_comparison.csv"
    comparison.to_csv(comp_path, index=False)
    tracker.log_artifact(comp_path, "comparison")

    best_name = next(n for n in comparison["model"] if n in fitted)  # SARIMA is reported, not served
    best = fitted[best_name]
    bundle = {
        "model": best["model"],
        "model_name": best_name,
        "feature_cols": feature_cols,
        "horizon": horizon,
        "val_metrics": best["val"],
        "test_metrics": best["test"],
        "test_predictions": pd.DataFrame({"actual": y_te, "predicted": best["p_te"]}, index=test.index),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_period": [str(train.index.min()), str(train.index.max())],
        "test_period": [str(test.index.min()), str(test.index.max())],
    }
    FORECAST_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, FORECAST_MODEL_PATH)
    version = tracker.register_model(best["uri"], FORECAST_REGISTERED_NAME, CHAMPION_ALIAS,
                                     tags={"horizon_h": horizon, "test_mae": round(best["test"]["mae"], 4)})
    tracker.log_metrics({f"best_reg_test_{k}": v for k, v in best["test"].items()})
    tracker.set_tags({"best_regressor": best_name})
    print(f"[forecast] champion = {best_name} (val RMSE {best['val']['rmse']:.3f}) -> {FORECAST_MODEL_PATH}")
    return {"best_model": best_name, "registered_version": version, "test_metrics": best["test"],
            "comparison": comparison.to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=CLEAN_DATA_PATH)
    parser.add_argument("--horizon", type=int, default=1, help="hours ahead to predict (1 = next hour)")
    parser.add_argument("--with-sarima", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    df = load_clean_dataset(args.data)
    tracker = ExperimentTracker()
    with tracker.start_run(run_name="load_forecasting_training", tags={"stage": "regression"}):
        run_forecast_training(df, tracker, args.horizon, args.with_sarima, args.fast)


if __name__ == "__main__":
    main()
