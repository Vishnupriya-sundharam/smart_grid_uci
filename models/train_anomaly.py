"""
Anomaly detection - classification (target: is_anomaly, 0 = normal, 1 = anomaly).

Compares at least five models, each with a class-imbalance strategy:

    LogisticRegression      class_weight='balanced'  (+ StandardScaler)
    RandomForest            class_weight='balanced_subsample'
    GradientBoosting        balanced sample weights
    XGBoost                 scale_pos_weight = n_negative / n_positive   (if installed)
    IsolationForest         unsupervised, contamination = training anomaly rate
    ExtraTrees_SMOTE        SMOTE oversampling (random oversampling if imblearn missing)

Data is split chronologically (70 / 15 / 15). The decision threshold of every model
is tuned for F1 on the validation split, the champion is selected on validation F1,
and the test split is reported untouched. Every model is an MLflow child run; the
champion is saved to models/artifacts/anomaly_model.joblib and registered in the
MLflow Model Registry with the alias 'champion'.

Usage
    python models/train_anomaly.py [--data data/household_power_clean.csv] [--fast]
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

from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.utils.class_weight import compute_sample_weight  # noqa: E402

from utils.config import (  # noqa: E402
    ANOMALY_MODEL_PATH,
    ANOMALY_REGISTERED_NAME,
    CHAMPION_ALIAS,
    CLEAN_DATA_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
)
from utils.estimators import IsolationForestDetector, resample_minority  # noqa: E402
from utils.evaluation import (  # noqa: E402
    best_f1_threshold,
    classification_metrics,
    feature_importance,
    plot_confusion_matrix,
    plot_roc_curve,
)
from utils.features import anomaly_feature_columns, chronological_split, load_clean_dataset  # noqa: E402
from utils.tracking import ExperimentTracker  # noqa: E402

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:  # pragma: no cover
    HAS_XGB = False


def build_classifiers(pos_rate: float, fast: bool = False) -> dict:
    n_trees = 100 if fast else 300
    impute = ("imputer", SimpleImputer(strategy="median"))
    models = {
        "LogisticRegression": {
            "estimator": Pipeline([
                impute,
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=3000, C=0.5)),
            ]),
            "strategy": "class_weight_balanced",
        },
        "RandomForest": {
            "estimator": Pipeline([
                impute,
                ("model", RandomForestClassifier(
                    n_estimators=n_trees, min_samples_leaf=2, class_weight="balanced_subsample",
                    n_jobs=-1, random_state=RANDOM_STATE)),
            ]),
            "strategy": "class_weight_balanced_subsample",
        },
        "GradientBoosting": {
            "estimator": Pipeline([
                impute,
                ("model", GradientBoostingClassifier(
                    n_estimators=n_trees // 2 if fast else 250, max_depth=3, learning_rate=0.05,
                    subsample=0.8, random_state=RANDOM_STATE)),
            ]),
            "strategy": "sample_weight",
        },
        "IsolationForest": {
            "estimator": IsolationForestDetector(
                contamination=float(np.clip(pos_rate, 0.005, 0.2)), n_estimators=n_trees,
                random_state=RANDOM_STATE),
            "strategy": "unsupervised_contamination",
        },
        "ExtraTrees_SMOTE": {
            "estimator": Pipeline([
                impute,
                ("model", ExtraTreesClassifier(
                    n_estimators=n_trees, min_samples_leaf=2, n_jobs=-1, random_state=RANDOM_STATE)),
            ]),
            "strategy": "oversample",
        },
    }
    if HAS_XGB:
        models["XGBoost"] = {
            "estimator": Pipeline([
                impute,
                ("model", XGBClassifier(
                    n_estimators=n_trees, max_depth=5, learning_rate=0.05, subsample=0.8,
                    colsample_bytree=0.8, scale_pos_weight=(1 - pos_rate) / max(pos_rate, 1e-6),
                    eval_metric="aucpr", tree_method="hist", random_state=RANDOM_STATE, n_jobs=-1)),
            ]),
            "strategy": "scale_pos_weight",
        }
    else:
        print("[anomaly] xgboost not installed - skipping XGBoost (pip install xgboost)")
    return models


def fit_model(spec: dict, X: pd.DataFrame, y: pd.Series):
    est, strategy = spec["estimator"], spec["strategy"]
    note = strategy
    if strategy == "sample_weight":
        est.fit(X, y, model__sample_weight=compute_sample_weight("balanced", y))
    elif strategy == "oversample":
        Xr, yr, method = resample_minority(X, y, RANDOM_STATE)
        est.fit(Xr, yr)
        note = method
    else:
        est.fit(X, y)
    return est, note


def run_anomaly_training(df: pd.DataFrame, tracker: ExperimentTracker, fast: bool = False) -> dict:
    feature_cols = anomaly_feature_columns(df)
    data = df.dropna(subset=feature_cols + ["is_anomaly"])
    train, val, test = chronological_split(data)
    X_tr, y_tr = train[feature_cols], train["is_anomaly"].astype(int)
    X_va, y_va = val[feature_cols], val["is_anomaly"].astype(int)
    X_te, y_te = test[feature_cols], test["is_anomaly"].astype(int)
    pos_rate = float(y_tr.mean())
    print(f"[anomaly] features={len(feature_cols)} train={len(train)} val={len(val)} test={len(test)} "
          f"anomaly rate train/val/test = {y_tr.mean():.2%}/{y_va.mean():.2%}/{y_te.mean():.2%}")

    out_dir = REPORTS_DIR / "anomaly"
    out_dir.mkdir(parents=True, exist_ok=True)
    results, fitted = [], {}

    for name, spec in build_classifiers(pos_rate, fast).items():
        with tracker.start_run(run_name=f"clf_{name}", nested=True, tags={"task": "classification", "model": name}):
            t0 = time.perf_counter()
            model, imbalance = fit_model(spec, X_tr, y_tr)
            train_sec = time.perf_counter() - t0

            val_scores = model.predict_proba(X_va)[:, 1]
            threshold = best_f1_threshold(y_va, val_scores)
            val_m = classification_metrics(y_va, val_scores, threshold)

            t1 = time.perf_counter()
            test_scores = model.predict_proba(X_te)[:, 1]
            latency_ms = (time.perf_counter() - t1) * 1000 / len(X_te)
            test_m = classification_metrics(y_te, test_scores, threshold)
            y_pred = (test_scores >= threshold).astype(int)

            tracker.log_params({
                "model_type": name,
                "task": "anomaly_detection",
                "n_features": len(feature_cols),
                "forecast_horizon": 0,
                "imbalance_strategy": imbalance,
                "decision_threshold": round(threshold, 5),
                "n_train": len(train),
                "train_anomaly_rate": round(pos_rate, 5),
            })
            tracker.log_metrics({**{f"val_{k}": v for k, v in val_m.items()},
                                 **{f"test_{k}": v for k, v in test_m.items()},
                                 "train_seconds": train_sec, "latency_ms_per_row": latency_ms})

            cm_path = plot_confusion_matrix(y_te, y_pred, f"{name} - test", out_dir / f"{name}_confusion_matrix.png")
            tracker.log_artifact(cm_path, "plots")
            if y_te.nunique() > 1:
                tracker.log_artifact(plot_roc_curve(y_te, test_scores, f"{name} ROC", out_dir / f"{name}_roc.png"), "plots")
            fi = feature_importance(model, feature_cols)
            if fi is not None:
                fi_path = out_dir / f"{name}_feature_importance.csv"
                fi.to_csv(fi_path, index=False)
                tracker.log_artifact(fi_path, "feature_importance")
            model_uri = tracker.log_model(model, "model", input_example=X_va.head(3))

        fitted[name] = {"model": model, "threshold": threshold, "uri": model_uri,
                        "val": val_m, "test": test_m, "imbalance": imbalance}
        results.append({"model": name, "imbalance": imbalance, "threshold": threshold,
                        **{f"val_{k}": v for k, v in val_m.items()},
                        **{f"test_{k}": v for k, v in test_m.items()},
                        "latency_ms_per_row": latency_ms})
        print(f"[anomaly] {name:<20} val F1={val_m['f1']:.3f} | test F1={test_m['f1']:.3f} "
              f"P={test_m['precision']:.3f} R={test_m['recall']:.3f} AUC={test_m['roc_auc']:.3f}")

    comparison = pd.DataFrame(results).sort_values("val_f1", ascending=False)
    comp_path = out_dir / "classification_model_comparison.csv"
    comparison.to_csv(comp_path, index=False)
    tracker.log_artifact(comp_path, "comparison")

    best_name = comparison.iloc[0]["model"]
    best = fitted[best_name]
    bundle = {
        "model": best["model"],
        "model_name": best_name,
        "feature_cols": feature_cols,
        "threshold": best["threshold"],
        "imbalance_strategy": best["imbalance"],
        "val_metrics": best["val"],
        "test_metrics": best["test"],
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "train_period": [str(train.index.min()), str(train.index.max())],
        "test_period": [str(test.index.min()), str(test.index.max())],
    }
    ANOMALY_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, ANOMALY_MODEL_PATH)
    version = tracker.register_model(best["uri"], ANOMALY_REGISTERED_NAME, CHAMPION_ALIAS,
                                     tags={"threshold": round(best["threshold"], 5), "test_f1": round(best["test"]["f1"], 4)})
    tracker.log_metrics({f"best_clf_test_{k}": v for k, v in best["test"].items()})
    tracker.set_tags({"best_classifier": best_name})
    print(f"[anomaly] champion = {best_name} (val F1 {best['val']['f1']:.3f}) -> {ANOMALY_MODEL_PATH}")
    return {"best_model": best_name, "registered_version": version, "test_metrics": best["test"],
            "comparison": comparison.to_dict(orient="records")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=CLEAN_DATA_PATH)
    parser.add_argument("--fast", action="store_true", help="fewer trees for a quick run")
    args = parser.parse_args()

    df = load_clean_dataset(args.data)
    tracker = ExperimentTracker()
    with tracker.start_run(run_name="anomaly_detection_training", tags={"stage": "classification"}):
        run_anomaly_training(df, tracker, fast=args.fast)


if __name__ == "__main__":
    main()
