"""Custom estimators and imbalance helpers.

They live in an importable module (not in the training scripts) so that models
saved with joblib / MLflow can be loaded again by the Streamlit app.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:  # optional dependency
    from imblearn.over_sampling import SMOTE

    HAS_IMBLEARN = True
except ImportError:  # pragma: no cover
    HAS_IMBLEARN = False


class IsolationForestDetector(BaseEstimator, ClassifierMixin):
    """Unsupervised Isolation Forest exposed with a classifier interface.

    It is trained on the feature matrix only (labels are ignored) and its anomaly
    score is rescaled to [0, 1] so that it can share threshold tuning, ROC-AUC
    and the dashboard confidence score with the supervised models.
    """

    def __init__(self, contamination: float = 0.02, n_estimators: int = 300, random_state: int = 42):
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state

    def fit(self, X, y=None):
        self.pipe_ = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "iforest",
                    IsolationForest(
                        n_estimators=self.n_estimators,
                        contamination=self.contamination,
                        random_state=self.random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        )
        self.pipe_.fit(X)
        raw = -self.pipe_.decision_function(X)
        self.lo_, self.hi_ = float(np.percentile(raw, 1)), float(np.percentile(raw, 99.9))
        self.classes_ = np.array([0, 1])
        return self

    def score_samples_(self, X):
        raw = -self.pipe_.decision_function(X)
        return np.clip((raw - self.lo_) / (self.hi_ - self.lo_ + 1e-9), 0, 1)

    def predict_proba(self, X):
        s = self.score_samples_(X)
        return np.column_stack([1 - s, s])

    def predict(self, X):
        return (self.pipe_.predict(X) == -1).astype(int)


class NaiveForecaster(BaseEstimator, RegressorMixin):
    """Baseline: next-hour demand = current-hour demand (persistence forecast)."""

    def __init__(self, column: str = "Global_active_power"):
        self.column = column

    def fit(self, X, y=None):
        return self

    def predict(self, X):
        return np.asarray(pd.DataFrame(X)[self.column], dtype=float)


class EnsembleRegressor(BaseEstimator, RegressorMixin):
    """Simple average of already fitted regressors."""

    def __init__(self, estimators=None, names=None):
        self.estimators = estimators or []
        self.names = names or []

    def fit(self, X, y):
        self.estimators = [clone(e).fit(X, y) for e in self.estimators]
        return self

    def predict(self, X):
        return np.mean([e.predict(X) for e in self.estimators], axis=0)


def resample_minority(X: pd.DataFrame, y: pd.Series, random_state: int = 42):
    """SMOTE when imbalanced-learn is installed, otherwise random oversampling."""
    if HAS_IMBLEARN:
        k = int(min(5, max(1, y.sum() - 1)))
        Xr, yr = SMOTE(random_state=random_state, k_neighbors=k).fit_resample(X, y)
        return Xr, yr, "SMOTE"
    rng = np.random.default_rng(random_state)
    pos = np.flatnonzero(y.to_numpy() == 1)
    neg = np.flatnonzero(y.to_numpy() == 0)
    extra = rng.choice(pos, size=max(len(neg) - len(pos), 0), replace=True)
    idx = np.concatenate([neg, pos, extra])
    rng.shuffle(idx)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), "RandomOverSampler"
