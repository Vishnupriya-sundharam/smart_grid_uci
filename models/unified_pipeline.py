"""
Unified Smart Grid pipeline - one MLflow parent run, one child run per model.

    parent run  unified_smart_grid_pipeline
      |- dataset profile (rows, period, anomaly rate, feature count)
      |- clf_LogisticRegression, clf_RandomForest, ... (classification children)
      |- reg_Naive_Persistence, reg_Ridge, ...       (regression children)
      '- best_* summary metrics + training_summary.json

Usage
    python models/unified_pipeline.py                       # train everything
    python models/unified_pipeline.py --horizon 1 --with-sarima
    python models/unified_pipeline.py --fast                # quick smoke run
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.train_anomaly import run_anomaly_training  # noqa: E402
from models.train_forecast import run_forecast_training  # noqa: E402
from utils.config import CLEAN_DATA_PATH, PIPELINE_PATH, SUMMARY_PATH  # noqa: E402
from utils.features import anomaly_feature_columns, forecast_feature_columns, load_clean_dataset  # noqa: E402
from utils.tracking import ExperimentTracker  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=CLEAN_DATA_PATH)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--with-sarima", action="store_true")
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()

    if not args.data.exists():
        sys.exit(f"{args.data} not found - run `python data/download_data.py` first.")
    df = load_clean_dataset(args.data)
    tracker = ExperimentTracker()
    t0 = time.perf_counter()

    with tracker.start_run(run_name="unified_smart_grid_pipeline", tags={"stage": "unified"}) as parent_id:
        tracker.log_params({
            "data_path": args.data.name,
            "n_rows": len(df),
            "period_start": str(df.index.min()),
            "period_end": str(df.index.max()),
            "n_features_classification": len(anomaly_feature_columns(df)),
            "n_features_regression": len(forecast_feature_columns(df)),
            "forecast_horizon": args.horizon,
            "fast_mode": args.fast,
        })
        tracker.log_metrics({"dataset_anomaly_rate": df["is_anomaly"].mean()})
        if PIPELINE_PATH.exists():
            tracker.log_artifact(PIPELINE_PATH, "feature_pipeline")

        clf = run_anomaly_training(df, tracker, fast=args.fast)
        reg = run_forecast_training(df, tracker, horizon=args.horizon, with_sarima=args.with_sarima, fast=args.fast)

        elapsed = time.perf_counter() - t0
        tracker.log_metrics({"pipeline_seconds": elapsed})
        summary = {
            "parent_run_id": parent_id,
            "rows": len(df),
            "period": [str(df.index.min()), str(df.index.max())],
            "classification": clf,
            "regression": reg,
            "elapsed_seconds": round(elapsed, 1),
        }
        SUMMARY_PATH.write_text(json.dumps(summary, indent=2, default=str))
        tracker.log_artifact(SUMMARY_PATH, "summary")

    c, r = clf["test_metrics"], reg["test_metrics"]
    print("\n================ UNIFIED PIPELINE SUMMARY ================")
    print(f"Anomaly champion : {clf['best_model']:<20} F1={c['f1']:.3f} P={c['precision']:.3f} "
          f"R={c['recall']:.3f} AUC={c['roc_auc']:.3f} Acc={c['accuracy']:.3f}")
    print(f"Forecast champion: {reg['best_model']:<20} RMSE={r['rmse']:.3f} MAE={r['mae']:.3f} "
          f"R2={r['r2']:.3f} MAPE={r['mape']:.1f}%")
    print(f"Elapsed {elapsed:.0f}s | summary -> {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
