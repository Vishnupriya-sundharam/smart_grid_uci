"""
Step 1 - Data acquisition and preprocessing.

Downloads the UCI Individual Household Electric Power Consumption dataset,
handles '?' missing values, resamples 1-minute readings to hourly, labels
anomalies, engineers features and writes:

    data/household_power_clean.csv           hourly data + engineered features + labels
    models/artifacts/feature_pipeline.json   fitted pipeline config (thresholds) for serving

Usage
    python data/download_data.py                       # download from UCI and process
    python data/download_data.py --raw path/to/household_power_consumption.txt
    python data/download_data.py --synthetic 180       # offline smoke test: 180 synthetic days
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.config import CLEAN_DATA_PATH, PIPELINE_PATH, RAW_DIR, UCI_URL  # noqa: E402
from utils.features import DataPreprocessor, FeaturePipeline  # noqa: E402

RAW_FILENAME = "household_power_consumption.txt"


def download_uci(url: str = UCI_URL, raw_dir: Path = RAW_DIR) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    txt_path = raw_dir / RAW_FILENAME
    if txt_path.exists():
        print(f"[download] using cached {txt_path}")
        return txt_path
    zip_path = raw_dir / "household_power_consumption.zip"
    print(f"[download] fetching {url}")

    def _progress(blocks, block_size, total):
        if total > 0:
            pct = min(blocks * block_size / total * 100, 100)
            print(f"\r[download] {pct:5.1f}%", end="", flush=True)

    urllib.request.urlretrieve(url, zip_path, _progress)
    print()
    with zipfile.ZipFile(zip_path) as zf:
        member = next(m for m in zf.namelist() if m.endswith(".txt"))
        with zf.open(member) as src, open(txt_path, "wb") as dst:
            dst.write(src.read())
    zip_path.unlink(missing_ok=True)
    print(f"[download] extracted to {txt_path}")
    return txt_path


def generate_synthetic_raw(days: int = 180, seed: int = 7, raw_dir: Path = RAW_DIR) -> Path:
    """Write a UCI-format minute file with realistic daily/weekly/seasonal patterns.

    Only for offline testing of the pipeline - real results must use the UCI data.
    """
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2008-01-01", periods=days * 1440, freq="min")
    h = idx.hour.to_numpy() + idx.minute.to_numpy() / 60
    dow = idx.dayofweek.to_numpy()
    doy = idx.dayofyear.to_numpy()

    seasonal = 1 + 0.35 * np.cos(2 * np.pi * (doy - 15) / 365)
    morning = 1.4 * np.exp(-((h - 7.8) ** 2) / 1.2)
    evening = 2.2 * np.exp(-((h - 20.0) ** 2) / 3.0)
    midday_weekend = np.where(dow >= 5, 0.9 * np.exp(-((h - 13) ** 2) / 6), 0)
    base = 0.35 + morning + evening + midday_weekend
    power = base * seasonal * rng.lognormal(0, 0.35, len(idx))

    # inject anomalies at the hourly scale: equipment faults (surges) and theft (drops)
    n_hours = days * 24
    surge_hours = rng.choice(n_hours, size=max(3, n_hours // 300), replace=False)
    theft_hours = rng.choice(n_hours, size=max(3, n_hours // 300), replace=False)
    for hr in surge_hours:
        power[hr * 60:(hr + 1) * 60] *= rng.uniform(3.5, 6.0)
    for hr in theft_hours:
        power[hr * 60:(hr + 1) * 60] *= 0.05
    power = np.clip(power, 0.08, 11)

    voltage = 241 - 0.8 * power + rng.normal(0, 1.5, len(idx))
    reactive = np.clip(0.08 + 0.05 * power + rng.normal(0, 0.03, len(idx)), 0, 1.4)
    intensity = power * 1000 / voltage * 1.02
    wh_per_min = power * 1000 / 60
    kitchen = np.where((h > 18) & (h < 21) & (rng.random(len(idx)) < 0.3), wh_per_min * 0.35, 0)
    laundry = np.where(rng.random(len(idx)) < 0.08, wh_per_min * 0.2, 1.0)
    heater = np.where((h > 6) & (h < 23), wh_per_min * 0.30, wh_per_min * 0.1)

    df = pd.DataFrame(
        {
            "Date": idx.strftime("%d/%m/%Y").str.lstrip("0").str.replace("/0", "/"),
            "Time": idx.strftime("%H:%M:%S"),
            "Global_active_power": power.round(3),
            "Global_reactive_power": reactive.round(3),
            "Voltage": voltage.round(2),
            "Global_intensity": intensity.round(1),
            "Sub_metering_1": kitchen.round(0),
            "Sub_metering_2": laundry.round(0),
            "Sub_metering_3": heater.round(0),
        }
    )

    # missing values written as '?' like the original: scattered minutes + outage blocks
    value_cols = df.columns[2:]
    df[value_cols] = df[value_cols].astype(object)
    scattered = rng.random(len(df)) < 0.003
    df.loc[scattered, value_cols] = "?"
    for start in rng.choice(len(df) - 2000, size=4, replace=False):
        df.loc[start:start + rng.integers(240, 1500), value_cols] = "?"

    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / "synthetic_household_power_consumption.txt"
    df.to_csv(path, sep=";", index=False)
    print(f"[synthetic] wrote {len(df):,} minute rows to {path}")
    return path


def build_clean_dataset(raw_path: Path, out_path: Path = CLEAN_DATA_PATH, pipeline_path: Path = PIPELINE_PATH) -> pd.DataFrame:
    print(f"[preprocess] loading {raw_path}")
    pre = DataPreprocessor()
    minute = pre.load_raw(raw_path)
    n_missing = int(minute["Global_active_power"].isna().sum())
    print(f"[preprocess] {len(minute):,} minute rows | {n_missing:,} missing ('?') "
          f"({n_missing / len(minute):.2%}) | {minute.index.min()} -> {minute.index.max()}")

    hourly = pre.to_hourly(minute)
    print(f"[preprocess] resampled to {len(hourly):,} hourly rows")

    pipeline = FeaturePipeline()
    features = pipeline.fit_transform(hourly)
    pipeline.save(pipeline_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    features.reset_index().to_csv(out_path, index=False, float_format="%.5f")

    print(f"[features] {features.shape[1]} columns written to {out_path}")
    print(f"[labels] anomaly rate {features['is_anomaly'].mean():.2%}")
    print(features["anomaly_type"].value_counts().to_string())
    print(f"[pipeline] thresholds saved to {pipeline_path}")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", type=Path, help="Path to an already downloaded raw .txt file")
    parser.add_argument("--url", default=UCI_URL)
    parser.add_argument("--synthetic", type=int, metavar="DAYS", help="Generate synthetic data instead (testing only)")
    parser.add_argument("--out", type=Path, default=CLEAN_DATA_PATH)
    args = parser.parse_args()

    if args.synthetic:
        raw_path = generate_synthetic_raw(args.synthetic)
    elif args.raw:
        raw_path = args.raw
    else:
        raw_path = download_uci(args.url)
    build_clean_dataset(raw_path, args.out)


if __name__ == "__main__":
    main()
