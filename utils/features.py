"""
Reusable feature-engineering pipeline for Smart Grid Intelligence.

Data flow (matches Section 8 of the project brief):

    raw 1-minute UCI file
        -> DataPreprocessor      ("?" handling, minute -> hourly resampling)
        -> AnomalyLabeler        (z-score / zero-reading / extreme-peak rules -> is_anomaly)
        -> TemporalFeatures      (calendar fields, cyclical sin/cos, peak/night flags)
        -> LagFeatures           (power lags 1..168 h, sub-meter lags)
        -> RollingFeatures       (mean/std/max/min over 3..48 h)
        -> InteractionFeatures   (ratios, unmetered load, stress, hours_since_anomaly)

`FeaturePipeline` chains the last five steps with a fit/transform API so the
exact same transformation is used for training, the dashboard and batch scoring.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Column definitions
# --------------------------------------------------------------------------------------
POWER = "Global_active_power"
REACTIVE = "Global_reactive_power"
VOLTAGE = "Voltage"
INTENSITY = "Global_intensity"
SUBMETERS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
RAW_COLUMNS = [POWER, REACTIVE, VOLTAGE, INTENSITY, *SUBMETERS]
HOURLY_BASE_COLUMNS = [*RAW_COLUMNS, "missing_ratio"]

SUBMETER_NAMES = {
    "Sub_metering_1": "kitchen",
    "Sub_metering_2": "laundry",
    "Sub_metering_3": "water_heater_ac",
}

LABEL_COLUMNS = ["is_anomaly", "anomaly_type", "anomaly_category"]
FORECAST_TARGET = "target_next_hour"

# Dashboard categories requested in Section 7.2 (Theft / Fault / Malfunction)
ANOMALY_CATEGORY_MAP = {
    "zero_reading": "Malfunction",   # meter reports 0 kW -> malfunction or bypass
    "extreme_peak": "Fault",         # sudden surge -> equipment fault
    "outlier_high": "Fault",
    "outlier_low": "Theft",          # unexplained drop in metered load
    "normal": "Normal",
}

EPS = 1e-6


# --------------------------------------------------------------------------------------
# 1. Preprocessing: raw minute file -> clean hourly frame
# --------------------------------------------------------------------------------------
class DataPreprocessor:
    """Loads the raw UCI file, handles '?' missing values and resamples to 1 hour.

    Hourly aggregation rules
    - Global_active/reactive_power, Voltage, Global_intensity: mean of available minutes (kW, V, A)
    - Sub_metering_1..3: energy in Wh summed over the hour, scaled up for missing minutes
    - missing_ratio: share of minutes that were missing in the raw file
    - Hours with *no* readings at all are treated as the meter reporting 0 (outage /
      bypass / malfunction) when ``outage_as_zero`` is True, otherwise interpolated.
    """

    def __init__(self, outage_as_zero: bool = True, max_interp_hours: int = 3):
        self.outage_as_zero = outage_as_zero
        self.max_interp_hours = max_interp_hours

    @staticmethod
    def load_raw(path: str | Path) -> pd.DataFrame:
        df = pd.read_csv(path, sep=";", na_values=["?", ""], low_memory=False)
        return DataPreprocessor.parse_raw(df)

    @staticmethod
    def parse_raw(df: pd.DataFrame) -> pd.DataFrame:
        """Turn a raw UCI-format frame (Date, Time, ...) into a minute-indexed numeric frame."""
        df = df.copy()
        df["datetime"] = pd.to_datetime(
            df["Date"].astype(str) + " " + df["Time"].astype(str),
            format="%d/%m/%Y %H:%M:%S",
            errors="coerce",
        )
        df = df.dropna(subset=["datetime"]).drop(columns=["Date", "Time"])
        for col in RAW_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.sort_values("datetime").drop_duplicates("datetime").set_index("datetime")
        # full regular minute grid so gaps become explicit NaNs
        return df[RAW_COLUMNS].asfreq("min")

    def to_hourly(self, minute_df: pd.DataFrame) -> pd.DataFrame:
        missing = minute_df[POWER].isna().resample("h").mean()
        mean_cols = [POWER, REACTIVE, VOLTAGE, INTENSITY]
        hourly = minute_df[mean_cols].resample("h").mean()
        counts = minute_df[SUBMETERS].notna().resample("h").sum()
        sums = minute_df[SUBMETERS].resample("h").sum(min_count=1)
        # scale partial hours up to a full 60-minute energy figure
        hourly[SUBMETERS] = sums * (60.0 / counts.replace(0, np.nan))
        hourly["missing_ratio"] = missing
        return self.fill_hourly(hourly)

    def fill_hourly(self, hourly: pd.DataFrame) -> pd.DataFrame:
        hourly = hourly.copy()
        if "missing_ratio" not in hourly:
            hourly["missing_ratio"] = hourly[POWER].isna().astype(float)
        outage = hourly[POWER].isna()
        # short gaps: time interpolation; long gaps: outage handling
        hourly[RAW_COLUMNS] = hourly[RAW_COLUMNS].interpolate(
            method="time", limit=self.max_interp_hours, limit_area="inside"
        )
        still_missing = hourly[POWER].isna()
        if self.outage_as_zero:
            hourly.loc[still_missing, RAW_COLUMNS] = 0.0
        else:
            hourly[RAW_COLUMNS] = hourly[RAW_COLUMNS].ffill().bfill()
        hourly.loc[outage & ~still_missing, "missing_ratio"] = 1.0
        hourly["missing_ratio"] = hourly["missing_ratio"].fillna(1.0)
        hourly.index.name = "datetime"
        return hourly[HOURLY_BASE_COLUMNS]

    def run(self, raw_path: str | Path) -> pd.DataFrame:
        return self.to_hourly(self.load_raw(raw_path))


# --------------------------------------------------------------------------------------
# 2. Anomaly labelling (Section 9.2 decision rules)
# --------------------------------------------------------------------------------------
@dataclass
class AnomalyLabeler:
    z_window_days: int = 28        # same-hour rolling baseline (4 weeks)
    z_threshold: float = 3.0
    peak_quantile: float = 0.999
    peak_max_multiplier: float = 1.5
    zero_threshold: float = 0.01   # kW
    usage_hours: tuple = (6, 23)   # expected-usage window [start, end)
    zero_run_hours: int = 3        # long zero runs are flagged even outside usage hours
    peak_threshold_: float | None = None
    historical_max_: float | None = None

    def fit(self, hourly: pd.DataFrame) -> "AnomalyLabeler":
        p = hourly[POWER]
        p = p[p > self.zero_threshold]
        self.peak_threshold_ = float(p.quantile(self.peak_quantile))
        self.historical_max_ = float(p.max())
        return self

    def zscore(self, hourly: pd.DataFrame) -> pd.Series:
        """Deviation from the rolling mean of the *same hour of day* over the previous
        `z_window_days` days. A same-hour baseline removes the daily cycle, which
        would otherwise inflate the standard deviation and hide real outliers."""
        p = hourly[POWER]
        base = p.where(p > self.zero_threshold)          # zeros do not distort the baseline
        by_hour = base.groupby(hourly.index.hour)
        min_p = max(3, self.z_window_days // 4)
        mean = by_hour.transform(lambda s: s.shift(1).rolling(self.z_window_days, min_periods=min_p).mean())
        std = by_hour.transform(lambda s: s.shift(1).rolling(self.z_window_days, min_periods=min_p).std())
        z = (p - mean) / (std + EPS)
        return z.fillna(0.0)

    def transform(self, hourly: pd.DataFrame) -> pd.DataFrame:
        if self.peak_threshold_ is None:
            raise RuntimeError("AnomalyLabeler must be fitted before transform().")
        df = hourly.copy()
        p = df[POWER]
        hour = df.index.hour
        z = self.zscore(df)
        df["power_zscore"] = z

        is_zero = p <= self.zero_threshold
        run_id = (is_zero != is_zero.shift()).cumsum()
        run_len = is_zero.groupby(run_id).transform("sum")
        in_usage = (hour >= self.usage_hours[0]) & (hour < self.usage_hours[1])
        zero_reading = is_zero & (in_usage | (run_len >= self.zero_run_hours))

        extreme_peak = (p > self.peak_threshold_) | (
            p > self.historical_max_ * self.peak_max_multiplier
        )
        outlier = z.abs() > self.z_threshold

        a_type = np.select(
            [zero_reading, extreme_peak, outlier & (z > 0), outlier & (z < 0)],
            ["zero_reading", "extreme_peak", "outlier_high", "outlier_low"],
            default="normal",
        )
        df["anomaly_type"] = pd.Series(a_type, index=df.index).replace(
            {"outlier_high": "statistical_outlier", "outlier_low": "statistical_outlier"}
        )
        df["anomaly_category"] = pd.Series(a_type, index=df.index).map(ANOMALY_CATEGORY_MAP)
        df["is_anomaly"] = (df["anomaly_type"] != "normal").astype(int)
        return df


# --------------------------------------------------------------------------------------
# 3. Feature transformers
# --------------------------------------------------------------------------------------
class TemporalFeatures:
    """Calendar fields, cyclical encodings and time-of-day flags (Section 4.1)."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        idx = df.index
        df["hour"] = idx.hour
        df["day_of_week"] = idx.dayofweek
        df["month"] = idx.month
        df["day_of_year"] = idx.dayofyear
        df["season"] = (idx.month % 12 // 3).astype(int)  # 0=winter 1=spring 2=summer 3=autumn
        df["is_weekend"] = (idx.dayofweek >= 5).astype(int)
        df["is_night"] = ((idx.hour >= 23) | (idx.hour < 6)).astype(int)
        df["is_morning_peak"] = ((idx.hour >= 7) & (idx.hour < 10)).astype(int)
        df["is_evening_peak"] = ((idx.hour >= 18) & (idx.hour < 22)).astype(int)
        df["is_peak"] = (df["is_morning_peak"] | df["is_evening_peak"]).astype(int)
        for name, values, period in [
            ("hour", idx.hour, 24),
            ("dow", idx.dayofweek, 7),
            ("month", idx.month - 1, 12),
        ]:
            df[f"{name}_sin"] = np.sin(2 * np.pi * values / period)
            df[f"{name}_cos"] = np.cos(2 * np.pi * values / period)
        return df


@dataclass
class LagFeatures:
    """Historical lags of power and sub-meters (Section 4.2)."""

    power_lags: tuple = (1, 2, 3, 6, 12, 24, 48, 168)
    submeter_lags: tuple = (1, 24)
    other_lags: tuple = (1,)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        new = {}
        for lag in self.power_lags:
            new[f"power_lag_{lag}"] = df[POWER].shift(lag)
        for col in SUBMETERS:
            for lag in self.submeter_lags:
                new[f"{SUBMETER_NAMES[col]}_lag_{lag}"] = df[col].shift(lag)
        for lag in self.other_lags:
            new[f"reactive_lag_{lag}"] = df[REACTIVE].shift(lag)
            new[f"voltage_lag_{lag}"] = df[VOLTAGE].shift(lag)
        new["power_diff_1"] = df[POWER] - df[POWER].shift(1)
        new["power_diff_24"] = df[POWER] - df[POWER].shift(24)
        return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


@dataclass
class RollingFeatures:
    """Rolling mean/std/max/min of power over several windows (Section 4.3)."""

    windows: tuple = (3, 6, 12, 24, 48)
    stats: tuple = ("mean", "std", "max", "min")

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        new = {}
        for w in self.windows:
            roll = df[POWER].rolling(w, min_periods=max(2, w // 2))
            for stat in self.stats:
                new[f"power_roll_{stat}_{w}"] = getattr(roll, stat)()
        # typical load for this hour of day over the previous week
        by_hour = df[POWER].groupby(df.index.hour)
        sh_mean = by_hour.transform(lambda s: s.shift(1).rolling(7, min_periods=3).mean())
        sh_std = by_hour.transform(lambda s: s.shift(1).rolling(7, min_periods=3).std())
        new["power_same_hour_mean_7d"] = sh_mean
        new["power_same_hour_std_7d"] = sh_std
        new["power_vs_same_hour_7d"] = (df[POWER] - sh_mean) / (sh_std + 0.05)
        new["voltage_roll_std_24"] = df[VOLTAGE].rolling(24, min_periods=12).std()
        new["reactive_roll_mean_24"] = df[REACTIVE].rolling(24, min_periods=12).mean()
        return pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)


class InteractionFeatures:
    """Electrical interaction and derived consumption features (Section 4.4 / 10.2)."""

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        energy_wh = df[POWER] * 1000.0  # hourly mean kW -> Wh in that hour
        df["Sub_metering_total"] = df[SUBMETERS].sum(axis=1)
        df["Unmetered"] = (energy_wh - df["Sub_metering_total"]).clip(lower=0)
        df["reactive_active_ratio"] = df[REACTIVE] / (df[POWER] + EPS)
        df["submeter_ratio"] = (df["Sub_metering_total"] / (energy_wh + EPS)).clip(0, 1.5)
        df["unmetered_ratio"] = (df["Unmetered"] / (energy_wh + EPS)).clip(0, 1.0)
        df["voltage_power_interaction"] = df[VOLTAGE] * df[POWER]
        df["apparent_power"] = np.sqrt(df[POWER] ** 2 + df[REACTIVE] ** 2)
        df["power_factor"] = df[POWER] / (df["apparent_power"] + EPS)
        for col in SUBMETERS:
            df[f"{SUBMETER_NAMES[col]}_share"] = df[col] / (energy_wh + EPS)
        df["hours_since_anomaly"] = hours_since_event(df["is_anomaly"]) if "is_anomaly" in df else np.nan
        return df


def hours_since_event(flags: pd.Series, cap: int = 720) -> pd.Series:
    """Hours since the *previous* flagged hour (uses only the past)."""
    prev = flags.shift(1).fillna(0).astype(int).to_numpy()
    out = np.empty(len(prev), dtype=float)
    counter = cap
    for i, f in enumerate(prev):
        counter = 0 if f == 1 else min(counter + 1, cap)
        out[i] = counter
    return pd.Series(out, index=flags.index)


# --------------------------------------------------------------------------------------
# 4. Full pipeline
# --------------------------------------------------------------------------------------
@dataclass
class FeaturePipeline:
    labeler: AnomalyLabeler = field(default_factory=AnomalyLabeler)
    lags: LagFeatures = field(default_factory=LagFeatures)
    rolling: RollingFeatures = field(default_factory=RollingFeatures)

    def fit(self, hourly: pd.DataFrame) -> "FeaturePipeline":
        self.labeler.fit(hourly)
        return self

    def transform(self, hourly: pd.DataFrame, add_target: bool = True) -> pd.DataFrame:
        df = ensure_hourly_index(hourly)
        df = self.labeler.transform(df)
        df = TemporalFeatures().transform(df)
        df = self.lags.transform(df)
        df = self.rolling.transform(df)
        df = InteractionFeatures().transform(df)
        if add_target:
            df[FORECAST_TARGET] = df[POWER].shift(-1)
        return df

    def fit_transform(self, hourly: pd.DataFrame) -> pd.DataFrame:
        return self.fit(hourly).transform(hourly)

    # ---- persistence -------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "labeler": asdict(self.labeler),
            "lags": asdict(self.lags),
            "rolling": asdict(self.rolling),
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "FeaturePipeline":
        cfg = json.loads(Path(path).read_text())
        lab = cfg["labeler"]
        lab["usage_hours"] = tuple(lab["usage_hours"])
        return cls(
            labeler=AnomalyLabeler(**lab),
            lags=LagFeatures(**{k: tuple(v) for k, v in cfg["lags"].items()}),
            rolling=RollingFeatures(**{k: tuple(v) for k, v in cfg["rolling"].items()}),
        )


# --------------------------------------------------------------------------------------
# 5. Feature-set selection
# --------------------------------------------------------------------------------------
NON_FEATURES = {*LABEL_COLUMNS, FORECAST_TARGET, "datetime"}
# Columns that define the anomaly label directly. Feeding them to the classifier
# would make it re-learn the rule instead of the consumption pattern.
ANOMALY_LEAKAGE = {"power_zscore"}


def numeric_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in NON_FEATURES and pd.api.types.is_numeric_dtype(df[c])]


def anomaly_feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in numeric_feature_columns(df) if c not in ANOMALY_LEAKAGE]


def forecast_feature_columns(df: pd.DataFrame) -> list[str]:
    return numeric_feature_columns(df)


# --------------------------------------------------------------------------------------
# 6. Helpers
# --------------------------------------------------------------------------------------
def ensure_hourly_index(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        if "datetime" not in df.columns:
            raise ValueError("Expected a DatetimeIndex or a 'datetime' column.")
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    if "missing_ratio" not in df:
        df["missing_ratio"] = 0.0
    missing_cols = [c for c in RAW_COLUMNS if c not in df]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")
    return df


def chronological_split(df: pd.DataFrame, val_frac: float = 0.15, test_frac: float = 0.15):
    """Time-ordered train / validation / test split (no shuffling for time series)."""
    n = len(df)
    i_val = int(n * (1 - val_frac - test_frac))
    i_test = int(n * (1 - test_frac))
    return df.iloc[:i_val], df.iloc[i_val:i_test], df.iloc[i_test:]


def load_clean_dataset(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["datetime"], index_col="datetime")
    return df.sort_index()


def recursive_forecast(
    history: pd.DataFrame,
    model,
    feature_cols: Iterable[str],
    pipeline: FeaturePipeline,
    horizon: int = 24,
    context_hours: int = 24 * 30,
) -> pd.DataFrame:
    """Roll a next-hour model forward `horizon` steps (1-48 h dashboard forecast).

    Each predicted hour is appended to the history and features are recomputed, so
    lag and rolling features include earlier predictions. Exogenous readings
    (voltage, sub-meters, reactive power) are taken from the same hour one week
    earlier, i.e. a weekly seasonal-naive assumption.
    """
    feature_cols = list(feature_cols)
    hist = ensure_hourly_index(history)[HOURLY_BASE_COLUMNS].iloc[-context_hours:].copy()
    rows = []
    for _ in range(horizon):
        feats = pipeline.transform(hist, add_target=False)
        x = feats[feature_cols].iloc[[-1]]
        y_hat = max(float(model.predict(x)[0]), 0.0)
        ts = hist.index[-1] + pd.Timedelta(hours=1)
        week_ago = ts - pd.Timedelta(hours=168)
        template = hist.loc[week_ago] if week_ago in hist.index else hist.iloc[-24]
        new_row = template.copy()
        new_row[POWER] = y_hat
        ratio = y_hat / (template[POWER] + EPS) if template[POWER] > 0 else 1.0
        new_row[INTENSITY] = y_hat * 1000.0 / max(template[VOLTAGE], 1.0)
        new_row[REACTIVE] = template[REACTIVE] * min(ratio, 3.0)
        for col in SUBMETERS:
            new_row[col] = min(template[col] * min(ratio, 3.0), y_hat * 1000.0)
        new_row["missing_ratio"] = 0.0
        hist.loc[ts] = new_row
        rows.append({"datetime": ts, "forecast_kw": y_hat})
    return pd.DataFrame(rows).set_index("datetime")
