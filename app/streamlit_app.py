"""
Smart Grid Intelligence - Streamlit dashboard.

Pages
    1. Real-Time Overview   current-load gauge, 24 h trend + forecast overlay, active anomaly alert
    2. Anomaly Detection    interactive timeline, Theft / Fault / Malfunction filter, table with confidence
    3. Load Forecasting     1-48 h adjustable horizon, history vs prediction, model error metrics
    4. Batch Analysis       CSV upload, bulk predictions, download results

Run:  streamlit run app/streamlit_app.py
"""
from __future__ import annotations

import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.config import CLEAN_DATA_PATH, REPORTS_DIR  # noqa: E402
from utils.features import POWER, load_clean_dataset  # noqa: E402
from utils.inference import (  # noqa: E402
    batch_predict,
    categorize,
    forecast_ahead,
    load_artifacts,
    predict_load,
)

st.set_page_config(page_title="Smart Grid Intelligence", page_icon="⚡", layout="wide")

CATEGORY_COLORS = {"Theft": "#d62728", "Fault": "#ff7f0e", "Malfunction": "#9467bd", "Normal": "#1f77b4"}


# ------------------------------------------------------------------ cached loaders
@st.cache_resource(show_spinner="Loading models...")
def get_artifacts() -> dict:
    return load_artifacts()


@st.cache_data(show_spinner="Loading data...")
def get_scored_data(data_mtime: float) -> pd.DataFrame:
    """Clean hourly data with model scores attached (re-runs only if the CSV changes)."""
    df = load_clean_dataset(CLEAN_DATA_PATH)
    art = get_artifacts()
    if art["anomaly"]:
        b = art["anomaly"]
        df["anomaly_score"] = b["model"].predict_proba(df[b["feature_cols"]])[:, 1]
        df["anomaly_pred"] = (df["anomaly_score"] >= b["threshold"]).astype(int)
        df["predicted_category"] = categorize(df, df["anomaly_pred"].to_numpy())
    if art["forecast"]:
        df["next_hour_forecast"] = predict_load(df, art["forecast"])
    return df


@st.cache_data(show_spinner="Forecasting...")
def get_forecast(origin: str, horizon: int, data_mtime: float) -> pd.DataFrame:
    df = get_scored_data(data_mtime)
    history = df.loc[:pd.Timestamp(origin)]
    return forecast_ahead(history, get_artifacts(), horizon)


@st.cache_data
def read_report(name: str) -> pd.DataFrame | None:
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


# ------------------------------------------------------------------ guards
if not CLEAN_DATA_PATH.exists():
    st.error("No processed data found. Run `python data/download_data.py` then `python models/unified_pipeline.py`.")
    st.stop()
artifacts = get_artifacts()
if not (artifacts["anomaly"] and artifacts["forecast"] and artifacts["pipeline"]):
    st.error("Trained models not found in models/artifacts/. Run `python models/unified_pipeline.py`.")
    st.stop()

MTIME = CLEAN_DATA_PATH.stat().st_mtime
data = get_scored_data(MTIME)
clf_bundle, reg_bundle = artifacts["anomaly"], artifacts["forecast"]

# ------------------------------------------------------------------ sidebar
st.sidebar.title("⚡ Smart Grid Intelligence")
page = st.sidebar.radio(
    "Navigate", ["Real-Time Overview", "Anomaly Detection", "Load Forecasting", "Batch Analysis"]
)
st.sidebar.markdown("---")
st.sidebar.caption("**Models in service**")
st.sidebar.write(f"Anomaly: `{clf_bundle['model_name']}` (threshold {clf_bundle['threshold']:.3f})")
st.sidebar.write(f"Forecast: `{reg_bundle['model_name']}` ({reg_bundle['horizon']} h ahead)")
st.sidebar.caption(f"Data: {data.index.min():%d %b %Y} → {data.index.max():%d %b %Y} · {len(data):,} hours")


def gauge(value: float, max_value: float, thresholds: tuple[float, float]) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={"suffix": " kW", "valueformat": ".2f"},
        title={"text": "Current load"},
        gauge={
            "axis": {"range": [0, max_value]},
            "bar": {"color": "#1f77b4"},
            "steps": [
                {"range": [0, thresholds[0]], "color": "#e8f5e9"},
                {"range": [thresholds[0], thresholds[1]], "color": "#fff3e0"},
                {"range": [thresholds[1], max_value], "color": "#ffebee"},
            ],
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
    return fig


# ================================================================== 1. OVERVIEW
if page == "Real-Time Overview":
    st.title("Real-Time Grid Overview")
    st.caption("Replay mode: pick any hour to see the dashboard as an operator would have seen it at that moment.")

    recent = data.index[-24 * 60:]
    now = st.select_slider("Current time", options=list(recent), value=recent[-1],
                           format_func=lambda t: t.strftime("%d %b %Y %H:%M"))
    row = data.loc[now]
    window = data.loc[now - pd.Timedelta(hours=23):now]

    c1, c2 = st.columns([1, 2])
    with c1:
        q75, q95 = data[POWER].quantile([0.75, 0.95])
        st.plotly_chart(gauge(float(row[POWER]), float(data[POWER].quantile(0.999) * 1.1), (q75, q95)),
                        use_container_width=True)
        if row.get("anomaly_pred", 0) == 1:
            st.error(f"🚨 ACTIVE ANOMALY - **{row['predicted_category']}**  \n"
                     f"Confidence {row['anomaly_score']:.0%} · Rule label: {row['anomaly_type']}")
        else:
            st.success(f"✅ Normal operation (anomaly score {row.get('anomaly_score', 0):.1%})")
        t0 = time.perf_counter()
        clf_bundle["model"].predict_proba(data.loc[[now], clf_bundle["feature_cols"]])
        st.caption(f"Single-row inference latency: {(time.perf_counter() - t0) * 1000:.1f} ms")

    with c2:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("24 h average", f"{window[POWER].mean():.2f} kW")
        m2.metric("24 h peak", f"{window[POWER].max():.2f} kW")
        m3.metric("Next-hour forecast", f"{row['next_hour_forecast']:.2f} kW",
                  delta=f"{row['next_hour_forecast'] - row[POWER]:+.2f} kW")
        m4.metric("Anomalies (24 h)", int(window["anomaly_pred"].sum()))

        fc = get_forecast(str(now), 24, MTIME)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=window.index, y=window[POWER], name="Actual (last 24 h)", line=dict(width=2.5)))
        fig.add_trace(go.Scatter(x=[now, *fc.index], y=[row[POWER], *fc["forecast_kw"]], name="Forecast (next 24 h)",
                                 line=dict(dash="dash", color="#ff7f0e", width=2.5)))
        future_actual = data.loc[fc.index.min():fc.index.max(), POWER]
        if len(future_actual):
            fig.add_trace(go.Scatter(x=future_actual.index, y=future_actual, name="Actual (hindsight)",
                                     line=dict(color="grey", width=1), opacity=0.6))
        anom = window[window["anomaly_pred"] == 1]
        fig.add_trace(go.Scatter(x=anom.index, y=anom[POWER], mode="markers", name="Anomaly",
                                 marker=dict(color="red", size=11, symbol="x")))
        fig.add_vline(x=now, line_dash="dot", line_color="black")
        fig.update_layout(title="24-hour load trend with forecast overlay", yaxis_title="kW", height=380,
                          legend=dict(orientation="h", y=-0.2), margin=dict(t=50))
        st.plotly_chart(fig, use_container_width=True)

# ================================================================== 2. ANOMALIES
elif page == "Anomaly Detection":
    st.title("Anomaly Detection")
    c1, c2, c3 = st.columns([2, 2, 1])
    default_start = max(data.index.min(), data.index.max() - pd.Timedelta(days=30))
    dates = c1.date_input("Date range", value=(default_start.date(), data.index.max().date()),
                          min_value=data.index.min().date(), max_value=data.index.max().date())
    cats = c2.multiselect("Anomaly type", ["Theft", "Fault", "Malfunction"], default=["Theft", "Fault", "Malfunction"])
    min_conf = c3.slider("Min confidence", 0.0, 1.0, 0.0, 0.05)

    start, end = (dates if isinstance(dates, (tuple, list)) and len(dates) == 2 else (dates, dates))
    view = data.loc[pd.Timestamp(start):pd.Timestamp(end) + pd.Timedelta(hours=23)]
    flagged = view[(view["anomaly_pred"] == 1) & view["predicted_category"].isin(cats) & (view["anomaly_score"] >= min_conf)]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Hours in view", f"{len(view):,}")
    k2.metric("Flagged by model", len(flagged))
    k3.metric("Rule-labelled anomalies", int(view["is_anomaly"].sum()))
    agree = ((view["anomaly_pred"] == 1) & (view["is_anomaly"] == 1)).sum()
    k4.metric("Model ∩ rules", int(agree))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view.index, y=view[POWER], name="Active power", line=dict(color="#90a4ae", width=1)))
    for cat in cats:
        sub = flagged[flagged["predicted_category"] == cat]
        fig.add_trace(go.Scatter(
            x=sub.index, y=sub[POWER], mode="markers", name=cat,
            marker=dict(color=CATEGORY_COLORS[cat], size=9, line=dict(width=1, color="black")),
            customdata=np.stack([sub["anomaly_score"], sub["anomaly_type"]], axis=-1) if len(sub) else None,
            hovertemplate="%{x}<br>%{y:.2f} kW<br>confidence %{customdata[0]:.0%}<br>rule: %{customdata[1]}<extra></extra>",
        ))
    fig.update_layout(title="Consumption with detected anomalies", yaxis_title="kW", height=420,
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    b1, b2 = st.columns(2)
    by_hour = flagged.groupby(flagged.index.hour).size().reindex(range(24), fill_value=0)
    b1.plotly_chart(go.Figure(go.Bar(x=by_hour.index, y=by_hour.values, marker_color="#d62728"))
                    .update_layout(title="Flagged anomalies by hour of day", xaxis_title="Hour", height=300),
                    use_container_width=True)
    by_cat = flagged["predicted_category"].value_counts()
    b2.plotly_chart(go.Figure(go.Pie(labels=by_cat.index, values=by_cat.values, hole=0.5,
                                     marker_colors=[CATEGORY_COLORS[c] for c in by_cat.index]))
                    .update_layout(title="Anomalies by type", height=300), use_container_width=True)

    st.subheader("Anomaly details")
    table = flagged[[POWER, "Global_reactive_power", "Voltage", "power_zscore", "predicted_category",
                     "anomaly_type", "anomaly_score"]].rename(columns={
        POWER: "Active power (kW)", "Global_reactive_power": "Reactive (kVAR)", "power_zscore": "Z-score",
        "predicted_category": "Category", "anomaly_type": "Rule label", "anomaly_score": "Confidence"})
    st.dataframe(table.sort_values("Confidence", ascending=False).style.format(
        {"Active power (kW)": "{:.2f}", "Reactive (kVAR)": "{:.3f}", "Voltage": "{:.1f}",
         "Z-score": "{:.2f}", "Confidence": "{:.1%}"}), use_container_width=True, height=320)
    st.download_button("Download anomaly table (CSV)", table.to_csv().encode(), "anomalies.csv", "text/csv")

    with st.expander("Classifier evaluation (held-out test period)"):
        tm = clf_bundle["test_metrics"]
        cols = st.columns(5)
        for col, key in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(key.upper() if key == "roc_auc" else key.title(), f"{tm[key]:.3f}")
        comp = read_report("anomaly/classification_model_comparison.csv")
        if comp is not None:
            st.dataframe(comp.round(3), use_container_width=True)
        cm = REPORTS_DIR / "anomaly" / f"{clf_bundle['model_name']}_confusion_matrix.png"
        if cm.exists():
            st.image(str(cm), width=380)

# ================================================================== 3. FORECASTING
elif page == "Load Forecasting":
    st.title("Load Forecasting")
    c1, c2 = st.columns([1, 2])
    horizon = c1.slider("Forecast horizon (hours)", 1, 48, 24)
    origins = list(data.index[-24 * 60:])
    origin = c2.select_slider("Forecast from", options=origins, value=origins[-1],
                              format_func=lambda t: t.strftime("%d %b %Y %H:%M"))

    fc = get_forecast(str(origin), horizon, MTIME)
    hist = data.loc[origin - pd.Timedelta(hours=72):origin, POWER]
    actual = data.loc[fc.index.min():fc.index.max(), POWER]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Historical", line=dict(width=2)))
    fig.add_trace(go.Scatter(x=[origin, *fc.index], y=[hist.iloc[-1], *fc["forecast_kw"]], name="Predicted",
                             line=dict(color="#ff7f0e", dash="dash", width=2.5)))
    if len(actual):
        fig.add_trace(go.Scatter(x=actual.index, y=actual, name="Actual", line=dict(color="black", width=1.5)))
    fig.add_vline(x=origin, line_dash="dot")
    fig.update_layout(title=f"{horizon}-hour demand forecast", yaxis_title="kW", height=420,
                      legend=dict(orientation="h", y=-0.15))
    st.plotly_chart(fig, use_container_width=True)

    m = st.columns(4)
    m[0].metric("Forecast peak", f"{fc['forecast_kw'].max():.2f} kW", fc["forecast_kw"].idxmax().strftime("%d %b %H:%M"))
    m[1].metric("Forecast energy", f"{fc['forecast_kw'].sum():.1f} kWh")
    if len(actual) == len(fc):
        err = fc["forecast_kw"].values - actual.values
        m[2].metric("MAE (this window)", f"{np.abs(err).mean():.3f} kW")
        m[3].metric("RMSE (this window)", f"{np.sqrt((err ** 2).mean()):.3f} kW")
    else:
        m[2].info("Pick an earlier start time to compare against actuals.")

    st.subheader("Model error metrics - next-hour model on the held-out test period")
    tm = reg_bundle["test_metrics"]
    e = st.columns(4)
    e[0].metric("RMSE", f"{tm['rmse']:.3f} kW")
    e[1].metric("MAE", f"{tm['mae']:.3f} kW")
    e[2].metric("R²", f"{tm['r2']:.3f}")
    e[3].metric("MAPE", f"{tm['mape']:.1f} %")

    tp = reg_bundle["test_predictions"]
    days = st.slider("Days of test period to plot", 1, 30, 7)
    tp = tp.iloc[-24 * days:]
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=tp.index, y=tp["actual"], name="Actual", line=dict(width=1.5)))
    fig2.add_trace(go.Scatter(x=tp.index, y=tp["predicted"], name="Predicted", line=dict(width=1.5)))
    fig2.update_layout(height=320, yaxis_title="kW", title="One-step-ahead predictions vs actuals",
                       legend=dict(orientation="h", y=-0.2))
    st.plotly_chart(fig2, use_container_width=True)

    comp = read_report("forecast/regression_model_comparison.csv")
    fi = read_report(f"forecast/{reg_bundle['model_name']}_feature_importance.csv")
    a, b = st.columns(2)
    if comp is not None:
        a.markdown("**Model comparison**")
        a.dataframe(comp.round(3), use_container_width=True)
    if fi is not None:
        top = fi.head(15).iloc[::-1]
        b.plotly_chart(go.Figure(go.Bar(x=top["importance"], y=top["feature"], orientation="h"))
                       .update_layout(title="Top 15 features", height=420), use_container_width=True)

# ================================================================== 4. BATCH
elif page == "Batch Analysis":
    st.title("Batch Analysis")
    st.markdown(
        "Upload a CSV in either format:\n"
        "- **Raw UCI format** - `Date;Time;Global_active_power;...;Sub_metering_3` (1-minute, `?` for missing)\n"
        "- **Datetime format** - `datetime` column plus the seven measurement columns (minute or hourly)\n\n"
        "At least 8 days of history gives full lag features (168 h lag); shorter files are scored with imputed lags."
    )
    template = data[["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity",
                     "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]].tail(24 * 10).reset_index()
    st.download_button("Download a sample input file", template.to_csv(index=False).encode(),
                       "sample_hourly_input.csv", "text/csv")

    up = st.file_uploader("Upload CSV / TXT", type=["csv", "txt"])
    if up is not None:
        raw_bytes = up.getvalue()
        first_line = raw_bytes[:2000].decode(errors="ignore").splitlines()[0]
        sep = ";" if first_line.count(";") > first_line.count(",") else ","
        raw = pd.read_csv(io.BytesIO(raw_bytes), sep=sep, na_values=["?"], low_memory=False)
        st.write(f"Loaded **{len(raw):,}** rows × {raw.shape[1]} columns")
        st.dataframe(raw.head(), use_container_width=True)

        if st.button("Run predictions", type="primary"):
            try:
                with st.spinner("Preprocessing, engineering features and scoring..."):
                    results, latency = batch_predict(raw, artifacts)
            except Exception as exc:
                st.error(f"Could not process file: {exc}")
                st.stop()
            st.session_state["batch_results"] = (results, latency)

        if "batch_results" in st.session_state:
            results, latency = st.session_state["batch_results"]
            k = st.columns(4)
            k[0].metric("Hourly rows scored", f"{len(results):,}")
            k[1].metric("Anomalies flagged", int(results["anomaly_pred"].sum()))
            k[2].metric("Mean anomaly score", f"{results['anomaly_score'].mean():.1%}")
            k[3].metric("Latency", f"{latency:.2f} ms/row")

            fcol = [c for c in results.columns if c.startswith("forecast_t_plus")][0]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=results["datetime"], y=results[POWER], name="Actual"))
            fig.add_trace(go.Scatter(x=results["datetime"] + pd.Timedelta(hours=reg_bundle["horizon"]),
                                     y=results[fcol], name="Forecast", line=dict(dash="dash")))
            fl = results[results["anomaly_pred"] == 1]
            fig.add_trace(go.Scatter(x=fl["datetime"], y=fl[POWER], mode="markers", name="Anomaly",
                                     marker=dict(color="red", size=9, symbol="x")))
            fig.update_layout(height=380, yaxis_title="kW", legend=dict(orientation="h", y=-0.2))
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(results, use_container_width=True, height=320)
            st.download_button("Download predictions (CSV)", results.to_csv(index=False).encode(),
                               "smart_grid_predictions.csv", "text/csv", type="primary")
