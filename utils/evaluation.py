"""Metrics and diagnostic plots for both tasks (Section 5.3)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


# ---------------------------------------------------------------- classification
def best_f1_threshold(y_true, scores) -> float:
    """Decision threshold that maximises F1 (tuned on the validation split only)."""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    f1 = 2 * prec * rec / (prec + rec + 1e-12)
    if len(thr) == 0:
        return 0.5
    return float(thr[int(np.nanargmax(f1[:-1]))])


def classification_metrics(y_true, scores, threshold: float) -> dict:
    y_pred = (np.asarray(scores) >= threshold).astype(int)
    has_both = len(np.unique(y_true)) > 1
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores) if has_both else float("nan"),
        "pr_auc": average_precision_score(y_true, scores) if has_both else float("nan"),
    }


def plot_confusion_matrix(y_true, y_pred, title: str, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Normal", "Anomaly"]).plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_roc_curve(y_true, scores, title: str, path: Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, scores)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, scores):.3f}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- regression
def regression_metrics(y_true, y_pred, mape_floor: float = 0.1) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > mape_floor  # avoid division by near-zero loads
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "mape": float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100),
    }


def plot_residuals(y_true, y_pred, title: str, path: Path) -> Path:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(y_pred, resid, s=4, alpha=0.4)
    axes[0].axhline(0, color="red", lw=1)
    axes[0].set_xlabel("Predicted (kW)")
    axes[0].set_ylabel("Residual (kW)")
    axes[0].set_title("Residuals vs predicted")
    axes[1].hist(resid, bins=60, color="steelblue")
    axes[1].set_title("Residual distribution")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_forecast(index, y_true, y_pred, title: str, path: Path, last_n: int = 168) -> Path:
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(index[-last_n:], np.asarray(y_true)[-last_n:], label="Actual", lw=1.5)
    ax.plot(index[-last_n:], np.asarray(y_pred)[-last_n:], label="Predicted", lw=1.5, alpha=0.85)
    ax.set_ylabel("Global active power (kW)")
    ax.set_title(title)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


# ---------------------------------------------------------------- shared
def feature_importance(model, feature_names) -> pd.DataFrame | None:
    """Pull importances from the final step of a pipeline (trees or linear coefficients)."""
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(np.ravel(est.coef_))
    else:
        return None
    if len(values) != len(feature_names):
        return None
    return (
        pd.DataFrame({"feature": feature_names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
