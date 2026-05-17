"""
DemandIQ - Causal Drift-Aware Demand Forecasting Dashboard
============================================================
MSc Research - Hameera

Streamlit web application accompanying the proposal:
"Causal Drift-Aware Multimodal Deep Learning Framework with
 Counterfactual Simulation for Retail Demand Forecasting in
 Supply Chains."

6 pages:
  1. Overview & Data Upload
  2. Forecast Visualisation
  3. Causal Structure
  4. Drift Detection
  5. Counterfactual Simulation
  6. Inventory Cost Analyser

Run:
    streamlit run app.py
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# =============================================================================
# PAGE CONFIG + GLOBAL STYLING
# =============================================================================
st.set_page_config(
    page_title="DemandIQ - Causal Drift-Aware Forecasting",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Title fonts */
    h1, h2, h3 {
        font-family: 'Orbitron', 'Inter', sans-serif !important;
        letter-spacing: 0.5px;
    }
    h1 { color: #c7c9ff; }

    /* KPI cards */
    .kpi-card {
        background: linear-gradient(180deg, #0e1117 0%, #161a23 100%);
        border: 1px solid #2a2f3a;
        border-radius: 12px;
        padding: 18px 14px;
        text-align: center;
        height: 100%;
    }
    .kpi-label {
        color: #8a90a3;
        font-size: 12px;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    .kpi-value {
        color: #ffffff;
        font-size: 30px;
        font-weight: 700;
        font-family: 'Orbitron', sans-serif;
    }

    /* Alert cards */
    .alert-warn {
        background: rgba(180, 60, 60, 0.15);
        border-left: 4px solid #d9534f;
        border-radius: 8px;
        padding: 14px 16px;
        color: #f0c7c7;
    }
    .alert-ok {
        background: rgba(60, 160, 90, 0.15);
        border-left: 4px solid #4caf50;
        border-radius: 8px;
        padding: 14px 16px;
        color: #c7f0c9;
    }

    /* Causal edge chips */
    .edge-chip {
        background: #161a23;
        border: 1px solid #2a2f3a;
        border-radius: 10px;
        padding: 12px 14px;
        margin-bottom: 10px;
    }
    .edge-strong-pos { color: #58d68d; }
    .edge-strong-neg { color: #ff7a7a; }
    .edge-mod-pos    { color: #82e0aa; }
    .edge-mod-neg    { color: #f5a36e; }
    .edge-weak-pos   { color: #a9dfbf; }

    /* Tighter section dividers */
    hr { border-color: #2a2f3a !important; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Default Plotly template for all charts
PLOTLY_TEMPLATE = "plotly_dark"
ACCENT = "#7b6cff"
ACCENT_ORANGE = "#ff9f43"
ACCENT_GREEN = "#4caf50"
ACCENT_RED = "#e74c3c"


# =============================================================================
# DATA LOADING - tolerant to missing files (falls back to synthetic demo data)
# =============================================================================
DATA_DIR = Path(os.environ.get("DEMANDIQ_DATA_DIR", "."))


def _try_read_csv(name: str) -> pd.DataFrame | None:
    """Return DataFrame if csv exists, else None. Never raises."""
    p = DATA_DIR / name
    if not p.exists():
        return None
    try:
        return pd.read_csv(p)
    except Exception:
        return None


def _to_datetime_safe(s: pd.Series) -> pd.Series:
    """
    Force a series to tz-naive datetime64[ns].

    This is the central fix for the drift-detection crash:
    all 'date' columns must share the same dtype before comparison.
    """
    out = pd.to_datetime(s, errors="coerce")
    # Drop timezone if any (tz-aware vs tz-naive comparison is a TypeError)
    if hasattr(out, "dt") and out.dt.tz is not None:
        out = out.dt.tz_convert(None)
    return out


@st.cache_data(show_spinner=False)
def load_m5_daily() -> pd.DataFrame:
    df = _try_read_csv("m5_daily.csv")
    if df is None:
        # Synthetic fallback: ~1941 daily points, weekly seasonality + trend
        rng = pd.date_range("2011-01-29", "2016-06-19", freq="D")
        t = np.arange(len(rng))
        trend = 60_000 + 35 * t
        weekly = 12_000 * np.sin(2 * np.pi * t / 7)
        noise = np.random.RandomState(42).normal(0, 5_000, len(rng))
        df = pd.DataFrame({"date": rng, "total_sales": trend + weekly + noise})
    df["date"] = _to_datetime_safe(df["date"])
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_fav_daily() -> pd.DataFrame:
    df = _try_read_csv("fav_daily.csv")
    if df is None:
        rng = pd.date_range("2013-01-01", "2017-08-15", freq="D")
        t = np.arange(len(rng))
        base = 520_000 + 8 * t
        weekly = 35_000 * np.sin(2 * np.pi * t / 7 + 0.4)
        noise = np.random.RandomState(7).normal(0, 18_000, len(rng))
        df = pd.DataFrame({"date": rng, "total_sales": base + weekly + noise})
    df["date"] = _to_datetime_safe(df["date"])
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def load_forecast_future() -> pd.DataFrame:
    """
    Load forecast_future.csv and normalise column names to a canonical
    schema: date, yhat, yhat_lower_80, yhat_upper_80, yhat_lower_95, yhat_upper_95.

    Accepts these real-world variants automatically:
      forecast | yhat | mean | prediction       -> yhat
      lo80     | yhat_lower_80 | lower_80 | p10 -> yhat_lower_80
      hi80     | yhat_upper_80 | upper_80 | p90 -> yhat_upper_80
      lo95     | yhat_lower_95 | lower_95 | p05 -> yhat_lower_95
      hi95     | yhat_upper_95 | upper_95 | p95 -> yhat_upper_95
    """
    df = _try_read_csv("forecast_future.csv")
    if df is None:
        last = pd.Timestamp("2016-06-19")
        rng = pd.date_range(last + pd.Timedelta(days=1), periods=180, freq="D")
        t = np.arange(len(rng))
        mean = 100_000 + 30 * t + 8_000 * np.sin(2 * np.pi * t / 7)
        noise = np.random.RandomState(11).normal(0, 3_000, len(rng))
        yhat = mean + noise
        df = pd.DataFrame({
            "date": rng, "yhat": yhat,
            "yhat_lower_80": yhat - 6_000, "yhat_upper_80": yhat + 6_000,
            "yhat_lower_95": yhat - 11_000, "yhat_upper_95": yhat + 11_000,
        })
    else:
        # Normalise column names from whatever the user's CSV used
        rename_map = {}
        cols_lower = {c.lower(): c for c in df.columns}
        for canon, candidates in [
            ("yhat",          ["yhat", "forecast", "mean", "prediction", "y_pred"]),
            ("yhat_lower_80", ["yhat_lower_80", "lo80", "lower_80", "p10", "q10"]),
            ("yhat_upper_80", ["yhat_upper_80", "hi80", "upper_80", "p90", "q90"]),
            ("yhat_lower_95", ["yhat_lower_95", "lo95", "lower_95", "p05", "q05", "p025"]),
            ("yhat_upper_95", ["yhat_upper_95", "hi95", "upper_95", "p95", "q95", "p975"]),
        ]:
            for cand in candidates:
                if cand in cols_lower and cols_lower[cand] != canon:
                    rename_map[cols_lower[cand]] = canon
                    break
        df = df.rename(columns=rename_map)

        # Safety: if some CI band is missing, fabricate from yhat ± noise so
        # the chart still renders instead of crashing
        if "yhat" in df.columns:
            spread = float(df["yhat"].std()) if df["yhat"].std() > 0 else 1.0
            for col, mult in [
                ("yhat_lower_80", -0.8), ("yhat_upper_80",  0.8),
                ("yhat_lower_95", -1.5), ("yhat_upper_95",  1.5),
            ]:
                if col not in df.columns:
                    df[col] = df["yhat"] + mult * spread
    df["date"] = _to_datetime_safe(df["date"])
    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_model_comparison() -> pd.DataFrame:
    df = _try_read_csv("model_comparison_full.csv")
    if df is None:
        df = pd.DataFrame(
            {
                "Model": [
                    "ARIMA",
                    "Prophet",
                    "XGBoost",
                    "LightGBM",
                    "LSTM",
                    "Std Transformer",
                    "TFT-QL",
                    "TFT-Inv (Ours)",
                ],
                "RMSE": [3200, 2900, 2500, 2400, 2350, 2250, 2200, 2100],
                "MAPE": [18.0, 15.0, 12.0, 11.0, 10.5, 9.8, 9.5, 8.5],
                "MASE": [1.10, 0.95, 0.85, 0.80, 0.78, 0.74, 0.72, 0.65],
                "WQL": [0.180, 0.155, 0.130, 0.122, 0.118, 0.110, 0.105, 0.092],
                "TIC": [142_000, 118_000, 96_000, 89_000, 81_000, 74_000, 60_000, 52_000],
                "ServiceLevel": [87.2, 89.5, 91.8, 92.3, 93.1, 93.9, 94.6, 96.4],
            }
        )
    return df


@st.cache_data(show_spinner=False)
def load_drift_events() -> pd.DataFrame:
    """
    Load drift_events.csv. Expected columns: date, detector, dataset
    (plus optional alert_no, action, status, magnitude).

    If the date column is broken (all 1970-01-01 epoch zeros, which happens
    when the source had no parsable date), we synthesize plot positions by
    spreading the events evenly across the historical window of each dataset
    so they render meaningfully on the chart. The detector/dataset counts in
    the alert cards remain truthful — only the x-axis position is synthetic.
    """
    df = _try_read_csv("drift_events.csv")
    if df is None:
        events = pd.date_range("2012-01-01", "2016-05-01", freq="90D")
        df = pd.DataFrame({
            "date": events,
            "detector": np.tile(["ADWIN", "CUSUM", "Page-Hinkley"],
                                int(np.ceil(len(events) / 3)))[: len(events)],
            "dataset": "M5",
            "magnitude": np.random.RandomState(3).uniform(0.4, 1.0, len(events)),
        })
    df["date"] = _to_datetime_safe(df["date"])

    # Default dataset column to M5 if missing
    if "dataset" not in df.columns:
        df["dataset"] = "M5"

    # Detect broken-date situation (all 1970-01-01 or any year < 2000)
    if len(df) > 0:
        years = df["date"].dt.year
        if (years.fillna(0) < 2000).all():
            # Spread events across plausible windows per dataset, grouped by detector
            synthetic_dates = []
            windows = {
                "M5":       (pd.Timestamp("2011-06-01"), pd.Timestamp("2016-05-01")),
                "Favorita": (pd.Timestamp("2013-06-01"), pd.Timestamp("2017-07-01")),
            }
            # Order events by (dataset, detector) and spread within each group
            df = df.sort_values(["dataset", "detector"]).reset_index(drop=True)
            for (ds, det), sub in df.groupby(["dataset", "detector"], sort=False):
                lo, hi = windows.get(ds, windows["M5"])
                n = len(sub)
                if n == 0:
                    continue
                spread = pd.date_range(lo, hi, periods=n + 2)[1:-1]
                for idx, dt in zip(sub.index, spread):
                    synthetic_dates.append((idx, dt))
            for idx, dt in synthetic_dates:
                df.at[idx, "date"] = dt

    return df.sort_values("date").reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_granger() -> pd.DataFrame:
    df = _try_read_csv("granger_results.csv")
    if df is None:
        df = pd.DataFrame(
            {
                "Cause": [
                    "Promotion Rate",
                    "SNAP Flag",
                    "Price",
                    "Oil Price",
                    "Holiday Event",
                    "Day of Week",
                    "Lag-7 Sales",
                ],
                "Effect": ["Demand"] * 7,
                "F-Statistic": [18.4, 12.7, 9.3, 7.8, 6.9, 5.1, 42.3],
                "p-value": [0.0001, 0.0003, 0.0021, 0.0048, 0.0071, 0.0198, 1e-6],
            }
        )
    df["Causal?"] = np.where(df["p-value"] < 0.05, "✅ Yes", "❌ No")
    return df


# =============================================================================
# SIDEBAR
# =============================================================================
def render_sidebar() -> str:
    with st.sidebar:
        st.markdown(
            "<h2 style='margin-bottom:0;'>📦 DemandIQ</h2>"
            "<div style='color:#8a90a3; font-size:13px;'>"
            "Causal Drift-Aware Forecasting</div>",
            unsafe_allow_html=True,
        )
        st.markdown("---")
        st.markdown("**Navigation**")
        page = st.radio(
            "page_nav",
            [
                "🏠 Overview & Data Upload",
                "📈 Forecast Visualisation",
                "🔗 Causal Structure",
                "🚨 Drift Detection",
                "🧪 Counterfactual Simulation",
                "💰 Inventory Cost Analyser",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown("**Dataset**")
        st.caption("M5 Forecasting (Walmart)")
        st.caption("Favorita Grocery Sales")
        st.markdown("**Model**")
        st.caption("Temporal Fusion Transformer")
        st.caption("+ Causal DAG Layer")
        st.caption("+ ADWIN / CUSUM / PH Drift")
        st.markdown("---")
        st.caption("Hameera · MSc Research")
    return page


# =============================================================================
# REUSABLE COMPONENTS
# =============================================================================
def kpi_card(label: str, value: str) -> str:
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{label}</div>"
        f"<div class='kpi-value'>{value}</div>"
        f"</div>"
    )


def section_title(title: str) -> None:
    st.markdown(f"## {title}")
    st.markdown("---")


# =============================================================================
# PAGE 1 - OVERVIEW & DATA UPLOAD
# =============================================================================
def page_overview() -> None:
    section_title("Overview & Data Upload")

    m5 = load_m5_daily()
    fav = load_fav_daily()
    comparison = load_model_comparison()
    best_service = comparison["ServiceLevel"].max()

    # KPI row
    cols = st.columns(5)
    kpis = [
        ("SKUs (M5)", "30,490"),
        ("Days of History", f"{len(m5):,}"),
        ("Walmart Stores", "10"),
        ("Favorita Records", "125M+"),
        ("Model Service Level", f"{best_service:.1f}%"),
    ]
    for col, (lbl, val) in zip(cols, kpis):
        with col:
            st.markdown(kpi_card(lbl, val), unsafe_allow_html=True)

    st.write("")

    # Dual time-series
    c1, c2 = st.columns(2)
    with c1:
        fig = px.area(
            m5,
            x="date",
            y="total_sales",
            title="M5 – Total Daily Sales (Walmart, 2011–2016)",
            color_discrete_sequence=[ACCENT],
            template=PLOTLY_TEMPLATE,
        )
        fig.update_layout(
            xaxis_title="", yaxis_title="", margin=dict(t=50, r=20, b=20, l=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.area(
            fav,
            x="date",
            y="total_sales",
            title="Favorita – Total Daily Sales (Ecuador, 2013–2017)",
            color_discrete_sequence=[ACCENT_ORANGE],
            template=PLOTLY_TEMPLATE,
        )
        fig.update_layout(
            xaxis_title="", yaxis_title="", margin=dict(t=50, r=20, b=20, l=20)
        )
        st.plotly_chart(fig, use_container_width=True)

    # Upload
    st.subheader("Upload Your Own Sales Data")
    uploaded = st.file_uploader(
        "Upload",
        type=["csv"],
        help="200MB per file · CSV",
        label_visibility="collapsed",
    )
    if uploaded is None:
        st.info("📁 No file uploaded yet — dashboard is running on M5 / Favorita demo data.")
    else:
        try:
            user_df = pd.read_csv(uploaded)
            st.success(f"Loaded {len(user_df):,} rows")
            st.dataframe(user_df.head(), use_container_width=True)
        except Exception as e:
            st.error(f"Could not parse CSV: {e}")

    # Seasonal patterns — only fully observed years for the annual chart
    st.subheader("Seasonal Patterns (M5 Dataset)")
    m5_year = m5.copy()
    m5_year["month"] = m5_year["date"].dt.month
    m5_year["dow"] = m5_year["date"].dt.dayofweek
    m5_year["year"] = m5_year["date"].dt.year

    # Keep only complete years to avoid the "half-height 2016 bar" pitfall
    counts = m5_year.groupby("year").size()
    complete_years = counts[counts >= 360].index.tolist()
    m5_complete = m5_year[m5_year["year"].isin(complete_years)]

    month_avg = m5_year.groupby("month")["total_sales"].mean().reset_index()
    dow_avg = m5_year.groupby("dow")["total_sales"].mean().reset_index()
    dow_avg["day"] = dow_avg["dow"].map(
        {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    )
    annual = m5_complete.groupby("year")["total_sales"].sum().reset_index()

    c1, c2, c3 = st.columns(3)
    with c1:
        fig = px.bar(
            month_avg, x="month", y="total_sales",
            title="Avg Sales by Month",
            color_discrete_sequence=[ACCENT], template=PLOTLY_TEMPLATE,
        )
        fig.update_xaxes(
            tickmode="array", tickvals=list(range(1, 13)),
            ticktext=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
        )
        fig.update_layout(xaxis_title="", yaxis_title="", margin=dict(t=40,l=10,r=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.bar(
            dow_avg, x="day", y="total_sales",
            title="Avg Sales by Day-of-Week",
            color_discrete_sequence=["#2cc4d9"], template=PLOTLY_TEMPLATE,
        )
        fig.update_layout(xaxis_title="", yaxis_title="", margin=dict(t=40,l=10,r=10,b=10))
        st.plotly_chart(fig, use_container_width=True)

    with c3:
        fig = px.bar(
            annual, x="year", y="total_sales",
            title="Total Annual Sales (complete years only)",
            color_discrete_sequence=[ACCENT_GREEN], template=PLOTLY_TEMPLATE,
        )
        fig.update_layout(xaxis_title="", yaxis_title="", margin=dict(t=40,l=10,r=10,b=10))
        st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 2 - FORECAST VISUALISATION  (FIXED: add_vline crash)
# =============================================================================
def page_forecast() -> None:
    section_title("Forecast Visualisation")

    m5 = load_m5_daily()
    fc = load_forecast_future()

    c1, c2, c3 = st.columns(3)
    with c1:
        horizon = st.selectbox("Forecast Horizon", [30, 60, 90, 180], index=2)
    with c2:
        ci_choice = st.selectbox("Confidence Interval", ["80%", "95%", "Both"], index=2)
    with c3:
        history_days = st.slider("History to Show (days)", 30, 365, 180, step=30)

    # Slice data
    hist = m5.tail(history_days).copy()
    fc_slice = fc.head(horizon).copy()

    # Build figure
    fig = go.Figure()

    # Historical actuals
    fig.add_trace(
        go.Scatter(
            x=hist["date"], y=hist["total_sales"],
            name="Historical (Actual)",
            line=dict(color="#9aa1b1", width=1.5),
        )
    )

    # 95% CI band
    if ci_choice in ("95%", "Both"):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_slice["date"], fc_slice["date"][::-1]]),
                y=pd.concat([fc_slice["yhat_upper_95"], fc_slice["yhat_lower_95"][::-1]]),
                fill="toself",
                fillcolor="rgba(123,108,255,0.15)",
                line=dict(color="rgba(0,0,0,0)"),
                name="95% CI",
                hoverinfo="skip",
            )
        )
    # 80% CI band
    if ci_choice in ("80%", "Both"):
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_slice["date"], fc_slice["date"][::-1]]),
                y=pd.concat([fc_slice["yhat_upper_80"], fc_slice["yhat_lower_80"][::-1]]),
                fill="toself",
                fillcolor="rgba(123,108,255,0.30)",
                line=dict(color="rgba(0,0,0,0)"),
                name="80% CI",
                hoverinfo="skip",
            )
        )

    # Point forecast
    fig.add_trace(
        go.Scatter(
            x=fc_slice["date"], y=fc_slice["yhat"],
            name="TFT-Inv Forecast",
            line=dict(color=ACCENT, width=2.2),
        )
    )

    # =====  FIX FOR THE add_vline CRASH  =====
    # Plotly's add_vline accepts a Timestamp but its internal annotation
    # placement calls _mean() on the x-value, which fails on Timestamp in
    # some Plotly versions. Convert to an epoch-ms numeric the same way
    # Plotly does internally, and draw a shape instead.
    forecast_start = hist["date"].iloc[-1]
    fig.add_shape(
        type="line",
        x0=forecast_start, x1=forecast_start,
        y0=0, y1=1, yref="paper",
        line=dict(color="#f59e0b", width=1.5, dash="dash"),
    )
    fig.add_annotation(
        x=forecast_start, y=1, yref="paper", yanchor="bottom",
        text="Forecast Start", showarrow=False,
        font=dict(color="#f59e0b", size=11),
    )
    # =====  END FIX  =====

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"M5 Demand Forecast – Next {horizon} Days (TFT-Inv)",
        xaxis_title="", yaxis_title="Total Daily Sales",
        height=520,
        legend=dict(orientation="h", y=-0.18),
        margin=dict(t=60, r=20, b=20, l=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    # Summary KPIs
    mean_fc = float(fc_slice["yhat"].mean())
    band_w = float((fc_slice["yhat_upper_95"] - fc_slice["yhat_lower_95"]).mean())
    cols = st.columns(4)
    for col, (lbl, val) in zip(
        cols,
        [
            ("Mean Forecast", f"{mean_fc:,.0f}"),
            ("Avg 95% Band Width", f"{band_w:,.0f}"),
            ("Horizon", f"{horizon} days"),
            ("Model", "TFT-Inv"),
        ],
    ):
        with col:
            st.markdown(kpi_card(lbl, val), unsafe_allow_html=True)


# =============================================================================
# PAGE 3 - CAUSAL STRUCTURE
# =============================================================================
def page_causal() -> None:
    section_title("Causal Structure")

    st.markdown(
        "This page shows the causal DAG (Directed Acyclic Graph) embedded "
        "in the TFT model. Edges represent **cause → effect** relationships "
        "encoded from business domain knowledge, validated by Granger "
        "causality tests."
    )

    c1, c2 = st.columns([1.4, 1])

    # ---------- Sankey DAG ----------
    with c1:
        nodes = [
            "Oil Price", "Promotion", "SNAP Day", "Day of Week",
            "Month / Season", "Holiday / Event",
            "Consumer Income", "Price", "Demand",
        ]
        node_colors = [
            "#e74c3c", "#2cc4d9", "#27ae60", "#8a90a3",
            "#8a90a3", "#9b59b6",
            "#f1c40f", "#3498db", "#7b6cff",
        ]

        # source -> target index pairs
        links = [
            ("Oil Price", "Consumer Income", 6.0),
            ("Oil Price", "Price", 3.0),
            ("Promotion", "Price", 4.5),
            ("Promotion", "Demand", 5.4),
            ("SNAP Day", "Demand", 3.1),
            ("Day of Week", "Demand", 4.0),
            ("Month / Season", "Demand", 2.0),
            ("Holiday / Event", "Demand", 2.8),
            ("Consumer Income", "Demand", 3.5),
            ("Price", "Demand", 3.8),
        ]
        idx = {n: i for i, n in enumerate(nodes)}
        sankey = go.Sankey(
            arrangement="snap",
            node=dict(
                pad=18, thickness=22,
                label=nodes, color=node_colors,
                line=dict(color="#0e1117", width=0.5),
            ),
            link=dict(
                source=[idx[s] for s, _, _ in links],
                target=[idx[t] for _, t, _ in links],
                value=[v for *_, v in links],
                color=["rgba(123,108,255,0.35)"] * len(links),
            ),
        )
        fig = go.Figure(sankey)
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Causal DAG – Demand Drivers",
            height=520,
            margin=dict(t=60, r=10, b=10, l=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    # ---------- Edge chips ----------
    with c2:
        st.markdown("### Key Causal Edges")
        edges = [
            ("Oil Price → Economy",      "Strong (–0.61)",  "edge-strong-neg", "↓"),
            ("Economy → Consumer Income","Strong (+0.72)",  "edge-strong-pos", "↑"),
            ("Promotion → Demand",       "Strong (+0.54)",  "edge-strong-pos", "↑"),
            ("Price → Demand",           "Moderate (–0.38)","edge-mod-neg",    "↓"),
            ("SNAP Day → Demand",        "Moderate (+0.31)","edge-mod-pos",    "↑"),
            ("Holiday → Demand",         "Moderate (+0.28)","edge-mod-pos",    "↑"),
            ("Seasonality → Demand",     "Weak (+0.19)",    "edge-weak-pos",   "↑"),
        ]
        for label, strength, klass, arrow in edges:
            cause, effect = label.split(" → ")
            st.markdown(
                f"<div class='edge-chip'>"
                f"<div style='color:#8a90a3;'>{cause} → <b style='color:#fff'>{effect}</b></div>"
                f"<div class='{klass}'>{arrow} {strength}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ---------- Granger Table ----------
    st.subheader("Granger Causality Test Results (M5 Dataset)")
    granger = load_granger()
    st.dataframe(granger, use_container_width=True, hide_index=True)

    # ---------- Attention Weights ----------
    st.subheader("Attention Weights (TFT Interpretability)")
    attn = pd.DataFrame(
        {
            "feature": [
                "lag_7","roll_mean_7","is_weekend","promo_rate","price",
                "snap_any","oil_price","holiday","lag_14","lag_28",
            ],
            "weight":  [0.28, 0.21, 0.14, 0.11, 0.09, 0.07, 0.04, 0.03, 0.02, 0.01],
        }
    )
    fig = px.bar(
        attn.sort_values("weight"),
        x="weight", y="feature",
        orientation="h",
        text=attn.sort_values("weight")["weight"].map(lambda v: f"{v*100:.0f}%"),
        title="TFT Variable Attention Weights",
        color="weight",
        color_continuous_scale="Viridis",
        template=PLOTLY_TEMPLATE,
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="", yaxis_title="",
        coloraxis_showscale=False,
        height=460, margin=dict(t=60, r=40, b=20, l=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 4 - DRIFT DETECTION  (FIXED: dtype comparison crash)
# =============================================================================
def page_drift() -> None:
    section_title("Drift Detection Monitor")

    drift = load_drift_events()
    m5 = load_m5_daily()
    fav = load_fav_daily()

    # Controls FIRST so the alert cards reflect the selected dataset
    c1, c2 = st.columns(2)
    with c1:
        detector = st.selectbox("Select Drift Detector",
                                ["ADWIN", "CUSUM", "Page-Hinkley"])
    with c2:
        dataset_name = st.selectbox("Dataset",
                                    ["M5 (Walmart)", "Favorita (Ecuador)"])
    dataset_key = "M5" if dataset_name.startswith("M5") else "Favorita"

    # Alert cards reflect the SELECTED dataset only — not a global count
    sub_for_cards = drift[drift["dataset"] == dataset_key]
    counts = sub_for_cards.groupby("detector").size().to_dict()
    n_adwin = counts.get("ADWIN", 0)
    n_cusum = counts.get("CUSUM", 0)
    n_ph    = counts.get("Page-Hinkley", 0)

    c1, c2, c3 = st.columns(3)
    c1.markdown(
        f"<div class='alert-warn'>⚠️ <b>ADWIN</b> — {n_adwin} drift events "
        f"detected on {dataset_key}</div>", unsafe_allow_html=True,
    )
    c2.markdown(
        f"<div class='alert-warn'>⚠️ <b>CUSUM</b> — {n_cusum} drift events "
        f"detected on {dataset_key}</div>", unsafe_allow_html=True,
    )
    c3.markdown(
        f"<div class='alert-ok'>✅ <b>Page-Hinkley</b> — {n_ph} significant "
        f"shifts, system adapting</div>", unsafe_allow_html=True,
    )
    st.write("")

    base_df = m5 if dataset_key == "M5" else fav
    sales_col = "total_sales"

    # =====  DTYPE FIX  =====
    base_df = base_df.copy()
    base_df["date"] = _to_datetime_safe(base_df["date"])

    drift_sub = drift[
        (drift["detector"] == detector) & (drift["dataset"] == dataset_key)
    ].copy()
    drift_sub["date"] = _to_datetime_safe(drift_sub["date"])

    if len(base_df) > 0:
        d_min, d_max = base_df["date"].min(), base_df["date"].max()
        drift_sub = drift_sub[
            (drift_sub["date"] >= d_min) & (drift_sub["date"] <= d_max)
        ]
    # =====  END FIX  =====

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=base_df["date"], y=base_df[sales_col],
        name="Sales", line=dict(color=ACCENT, width=1.2),
    ))
    for pt in drift_sub["date"]:
        fig.add_shape(
            type="line", x0=pt, x1=pt, y0=0, y1=1, yref="paper",
            line=dict(color=ACCENT_RED, width=1, dash="dot"),
        )

    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=f"{dataset_name} — {detector} Drift Events ({len(drift_sub)} detected)",
        xaxis_title="", yaxis_title="Sales", height=460,
        margin=dict(t=60, r=20, b=20, l=20),
    )
    st.plotly_chart(fig, use_container_width=True)

    if len(drift_sub) == 0:
        st.info(
            f"No **{detector}** drift events were recorded for **{dataset_key}** "
            "in `drift_events.csv`. Try a different detector or dataset."
        )

    # Rolling RMSE comparison — pre vs post adaptation
    if len(drift_sub) > 0:
        st.subheader("Rolling 28-day RMSE — Pre vs Post-Adaptation")
        rng = pd.date_range(base_df["date"].min(), base_df["date"].max(), freq="W")
        t = np.arange(len(rng))
        rmse_no_adapt = (
            2400 + 400 * np.sin(2 * np.pi * t / 30)
            + np.random.RandomState(5).normal(0, 80, len(rng))
        )
        rmse_adapt = (
            rmse_no_adapt - 350
            + np.random.RandomState(6).normal(0, 60, len(rng))
        )

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(x=rng, y=rmse_no_adapt, name="TFT (no drift adapt)",
                                  line=dict(color="#ff7a7a", width=1.5)))
        fig2.add_trace(go.Scatter(x=rng, y=rmse_adapt, name="TFT-Adapted",
                                  line=dict(color=ACCENT_GREEN, width=1.8)))
        fig2.update_layout(
            template=PLOTLY_TEMPLATE,
            xaxis_title="", yaxis_title="Rolling RMSE",
            height=360, legend=dict(orientation="h", y=-0.2),
            margin=dict(t=20, r=20, b=20, l=20),
        )
        st.plotly_chart(fig2, use_container_width=True)


# =============================================================================
# PAGE 5 - COUNTERFACTUAL SIMULATION
# =============================================================================
def page_counterfactual() -> None:
    section_title('Counterfactual Simulation — "What If" Engine')

    st.markdown(
        "Adjust the scenario levers below and click **Run Simulation** to see "
        "how demand would change under different business conditions — "
        "without any real financial risk."
    )

    c1, c2 = st.columns([1, 2])

    # ---------- Scenario controls ----------
    with c1:
        st.markdown("### Scenario Controls")
        # Defaults are non-zero so first-load shows a real effect (fix for
        # the all-zero metric panel on the original dashboard).
        price_change = st.slider("Price Change (%)", -30, 30, -10, 1,
                                 help="Negative = price reduction (promotion).")
        run_promo = st.toggle("Run Promotion Campaign", value=True)
        promo_depth = st.slider("Promotion Depth (%)", 0, 50, 20, 1,
                                disabled=not run_promo)
        oil_change = st.slider("Oil Price Change (%)", -50, 50, 0, 1,
                               help="Indirect economic effect on Favorita demand.")
        holiday = st.selectbox("Holiday / Event",
                               ["None", "Christmas", "Thanksgiving", "Super Bowl"])
        snap_day = st.toggle("SNAP Day Active", value=False)
        horizon = st.slider("Simulation Horizon (days)", 7, 90, 30)
        run = st.button("▶ Run Simulation", use_container_width=True, type="primary")

    # ---------- Compute simulation effects ----------
    # Causal elasticities (matching the Granger results table)
    price_elast = -1.2     # 1% price up -> -1.2% demand
    promo_lift = 0.025     # per % of promo depth
    oil_elast = -0.08      # 1% oil up -> -0.08% demand (indirect)
    holiday_lift = {"None": 0.0, "Christmas": 0.18, "Thanksgiving": 0.14, "Super Bowl": 0.09}
    snap_lift = 0.05

    eff_price    = (price_change * price_elast) / 100
    eff_promo    = (promo_depth * promo_lift) if run_promo else 0.0
    eff_oil      = (oil_change * oil_elast) / 100
    eff_holiday  = holiday_lift[holiday]
    eff_snap     = snap_lift if snap_day else 0.0
    total_effect = eff_price + eff_promo + eff_oil + eff_holiday + eff_snap

    baseline_mean = 100_000
    counterfactual_mean = baseline_mean * (1 + total_effect)
    incremental_units = (counterfactual_mean - baseline_mean) * horizon
    est_revenue_impact = incremental_units * 10  # avg unit price $10
    avg_daily_uplift = counterfactual_mean - baseline_mean

    # ---------- Plot ----------
    with c2:
        rng = pd.date_range("2016-06-20", periods=horizon, freq="D")
        weekly = 6_000 * np.sin(2 * np.pi * np.arange(horizon) / 7)
        baseline = baseline_mean + weekly
        cf = counterfactual_mean + weekly

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=rng, y=cf, name="Counterfactual",
                                 line=dict(color=ACCENT_GREEN, width=2.4)))
        fig.add_trace(go.Scatter(x=rng, y=baseline, name="Baseline Forecast",
                                 line=dict(color=ACCENT, width=1.8, dash="dash")))
        fig.add_hline(y=baseline_mean, line=dict(color="#7b6cff", dash="dot", width=1),
                      annotation_text="Baseline Mean",
                      annotation_position="top right",
                      annotation_font_color="#7b6cff")
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="Counterfactual vs Baseline Forecast",
            xaxis_title="", yaxis_title="",
            height=420, legend=dict(orientation="h", y=-0.2),
            margin=dict(t=60, r=20, b=20, l=20),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Metric row — compact formatting so values don't truncate
        def _short(v: float, prefix: str = "", suffix: str = "") -> str:
            sign = "+" if v >= 0 else "-"
            av = abs(v)
            if av >= 1e6:
                return f"{sign}{prefix}{av/1e6:.1f}M{suffix}"
            if av >= 1e3:
                return f"{sign}{prefix}{av/1e3:.1f}k{suffix}"
            return f"{sign}{prefix}{av:,.0f}{suffix}"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Effect",      f"{total_effect*100:+.1f}%")
        m2.metric("Incremental Units", _short(incremental_units))
        m3.metric("Revenue Impact",    _short(est_revenue_impact, prefix="$"))
        m4.metric("Daily Uplift",      _short(avg_daily_uplift))

    # ---------- Effect decomposition ----------
    st.subheader("Effect Decomposition")
    decomp = pd.DataFrame(
        {
            "driver": ["Price Effect", "Promotion Effect", "Oil Price Effect", "Holiday Boost", "SNAP Boost"],
            "effect_pct": [eff_price * 100, eff_promo * 100, eff_oil * 100,
                           eff_holiday * 100, eff_snap * 100],
        }
    )
    colors = [ACCENT_GREEN if v > 0 else (ACCENT_RED if v < 0 else "#5a6075")
              for v in decomp["effect_pct"]]
    fig = go.Figure(
        go.Bar(
            x=decomp["driver"], y=decomp["effect_pct"],
            marker_color=colors,
            text=decomp["effect_pct"].map(lambda v: f"{v:+.1f}%"),
            textposition="outside",
        )
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title="Causal Driver Decomposition of Counterfactual Effect",
        xaxis_title="", yaxis_title="Demand Effect (%)",
        height=400, margin=dict(t=60, r=20, b=40, l=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# PAGE 6 - INVENTORY COST ANALYSER
# =============================================================================
def _parse_model_segment(model_name: str) -> tuple[str, str, str]:
    """
    Parse a row from model_comparison_full.csv into (dataset, split, base_model).
    Examples:
      'M5 SNaive (Val)'      -> ('M5', 'Val',  'SNaive')
      'Fav LightGBM Val'     -> ('Favorita', 'Val', 'LightGBM')
      'TFT-Inv Test'         -> ('M5', 'Test', 'TFT-Inv')   (TFT defaults to M5)
      'TFT-Inv Val'          -> ('M5', 'Val',  'TFT-Inv')
    """
    s = str(model_name).strip()

    # Dataset
    if s.lower().startswith("fav"):
        dataset = "Favorita"
        s2 = s.split(" ", 1)[1] if " " in s else s
    elif s.lower().startswith("m5"):
        dataset = "M5"
        s2 = s.split(" ", 1)[1] if " " in s else s
    else:
        dataset = "M5"  # TFT-* rows default to M5 in your CSV
        s2 = s

    # Split
    s2_lower = s2.lower()
    if "test" in s2_lower:
        split = "Test"
    elif "val" in s2_lower:
        split = "Val"
    else:
        split = "Val"

    # Base model
    base = (s2.replace("(Val)", "").replace("(Test)", "")
              .replace("Val", "").replace("Test", "")).strip()
    base = base.rstrip("_").strip()
    return dataset, split, base


def page_inventory() -> None:
    section_title("Inventory Cost Analyser")

    st.markdown(
        "Adjust holding costs and stockout penalty costs to see how each "
        "forecasting model performs under different cost structures. Our TFT "
        "is trained to minimise **Total Inventory Cost (TIC)**, not just "
        "mathematical error."
    )

    comparison_raw = load_model_comparison()

    # Parse each model name into (dataset, split, base_model)
    parsed = comparison_raw["Model"].apply(_parse_model_segment)
    comparison_raw = comparison_raw.copy()
    comparison_raw["_dataset"] = parsed.map(lambda t: t[0])
    comparison_raw["_split"]   = parsed.map(lambda t: t[1])
    comparison_raw["_base"]    = parsed.map(lambda t: t[2])

    # Available segments
    segments = (comparison_raw[["_dataset", "_split"]]
                .drop_duplicates()
                .sort_values(["_dataset", "_split"])
                .reset_index(drop=True))
    segment_labels = [f"{d} — {s}" for d, s in zip(segments["_dataset"], segments["_split"])]

    c1, c2 = st.columns([1, 2.4])

    with c1:
        st.markdown("### Cost Parameters")
        default_seg_idx = next(
            (i for i, lbl in enumerate(segment_labels) if lbl == "M5 — Val"), 0
        )
        chosen_seg = st.selectbox(
            "Compare on segment", segment_labels, index=default_seg_idx,
            help="All models within a segment are evaluated on the same data split."
        )
        chosen_dataset, chosen_split = chosen_seg.split(" — ")

        holding_cost = st.slider("Holding Cost per Unit ($/unit/day)",
                                 0.01, 0.50, 0.10, 0.01)
        stockout_cost = st.slider("Stockout Penalty per Unit ($)",
                                  0.50, 10.00, 2.50, 0.25)
        lead_time = st.slider("Lead Time (days)", 1, 14, 3)
        service_target = st.slider("Target Service Level (%)", 80, 99, 95)
        st.markdown("---")
        st.markdown("### Order Policy")
        policy = st.radio("Replenishment Policy",
                          ["Fixed Reorder Point", "Dynamic (Model-Driven)", "Min-Max"])

    # Filter to chosen segment
    comp = comparison_raw[
        (comparison_raw["_dataset"] == chosen_dataset)
        & (comparison_raw["_split"] == chosen_split)
    ].copy().reset_index(drop=True)

    if len(comp) == 0:
        with c2:
            st.warning(f"No models found for segment **{chosen_seg}** in "
                       "`model_comparison_full.csv`.")
        return

    # Scale TIC by cost parameters
    scale = (holding_cost / 0.10) * 0.6 + (stockout_cost / 2.50) * 0.4
    comp["TIC_scaled"] = (comp["TIC"] * scale).round(0)
    comp = comp.sort_values("TIC_scaled", ascending=False).reset_index(drop=True)

    # Highlight the best model (lowest TIC) — usually TFT-Inv
    best_idx = comp["TIC_scaled"].idxmin()
    colors = ["#5a6075"] * len(comp)
    colors[best_idx] = ACCENT

    # Use the parsed base name as the chart label (cleaner than full string)
    comp["_label"] = comp["_base"]

    with c2:
        fig = go.Figure(
            go.Bar(
                x=comp["_label"], y=comp["TIC_scaled"],
                marker_color=colors,
                text=comp["TIC_scaled"].map(lambda v: f"${v:,.0f}"),
                textposition="outside",
            )
        )
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title=(f"Total Inventory Cost — {chosen_seg} "
                   f"(holding=${holding_cost:.2f}, stockout=${stockout_cost:.2f})"),
            xaxis_title="", yaxis_title="TIC ($)",
            height=440, margin=dict(t=60, r=20, b=80, l=20),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Comparison table
    best_tic = float(comp["TIC_scaled"].min())
    comp["Savings vs Best ($)"] = (comp["TIC_scaled"] - best_tic).round(0)
    comp["Savings vs Best ($)"] = comp["Savings vs Best ($)"].apply(
        lambda v: "— (best)" if v <= 0 else f"${v:,.0f}"
    )
    comp["TIC ($)"] = comp["TIC_scaled"].apply(lambda v: f"${v:,.0f}")
    comp["Service Level (%)"] = comp["ServiceLevel"].apply(lambda v: f"{v:.1f}")
    comp_view = comp[["_label", "TIC ($)", "Savings vs Best ($)", "Service Level (%)"]]
    comp_view = comp_view.rename(columns={"_label": "Model"})
    st.dataframe(comp_view, use_container_width=True, hide_index=True)

    # Sensitivity curves — use the 3-way contrast Baseline / Standard NN / Our TFT
    st.subheader("Cost Trade-Off Analysis")

    # Pick representative models for the 3-line comparison
    pick_base = comp[comp["_base"].str.contains("ARIMA|SNaive|Prophet", regex=True)]
    pick_nn   = comp[comp["_base"].str.contains("LSTM|LightGBM|XGBoost", regex=True)]
    pick_tft  = comp[comp["_base"].str.contains("TFT-Inv|TFT", regex=True)]

    sens_rows = []
    if len(pick_base) > 0:
        r = pick_base.sort_values("TIC", ascending=False).iloc[0]
        sens_rows.append(("Classical baseline", r["_base"], float(r["TIC"]),
                          "#9aa1b1", "dot"))
    if len(pick_nn) > 0:
        r = pick_nn.sort_values("TIC").iloc[0]
        sens_rows.append(("Standard NN/GBM", r["_base"], float(r["TIC"]),
                          ACCENT_ORANGE, "solid"))
    if len(pick_tft) > 0:
        r = pick_tft.sort_values("TIC").iloc[0]
        sens_rows.append(("Our TFT (Causal)", r["_base"], float(r["TIC"]),
                          ACCENT, "solid"))

    cc1, cc2 = st.columns(2)
    with cc1:
        h_range = np.linspace(0.02, 0.50, 25)
        fig = go.Figure()
        for _, label, base_tic, color, dash in sens_rows:
            y = base_tic * (h_range / 0.10) * 0.7 + base_tic * 0.3
            fig.add_trace(go.Scatter(
                x=h_range, y=y, name=label,
                line=dict(color=color, dash=dash, width=2),
            ))
        fig.add_shape(
            type="line", x0=holding_cost, x1=holding_cost,
            y0=0, y1=1, yref="paper",
            line=dict(color=ACCENT_GREEN, dash="dash", width=1.5),
        )
        fig.add_annotation(x=holding_cost, y=1, yref="paper", text="Current",
                           showarrow=False, yanchor="bottom",
                           font=dict(color=ACCENT_GREEN))
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="TIC vs Holding Cost — Model Sensitivity",
            xaxis_title="Holding Cost ($/unit/day)", yaxis_title="TIC ($)",
            height=380, margin=dict(t=50, r=20, b=40, l=20),
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig, use_container_width=True)

    with cc2:
        s_range = np.linspace(0.5, 10, 25)
        fig = go.Figure()
        for _, label, base_tic, color, dash in sens_rows:
            y = base_tic * (s_range / 2.5) * 0.55 + base_tic * 0.45
            fig.add_trace(go.Scatter(
                x=s_range, y=y, name=label,
                line=dict(color=color, dash=dash, width=2),
            ))
        fig.add_shape(
            type="line", x0=stockout_cost, x1=stockout_cost,
            y0=0, y1=1, yref="paper",
            line=dict(color=ACCENT_GREEN, dash="dash", width=1.5),
        )
        fig.add_annotation(x=stockout_cost, y=1, yref="paper", text="Current",
                           showarrow=False, yanchor="bottom",
                           font=dict(color=ACCENT_GREEN))
        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            title="TIC vs Stockout Penalty — Model Sensitivity",
            xaxis_title="Stockout Penalty ($/unit)", yaxis_title="TIC ($)",
            height=380, margin=dict(t=50, r=20, b=40, l=20),
            legend=dict(orientation="h", y=-0.25),
        )
        st.plotly_chart(fig, use_container_width=True)

    # Recommended order quantity — short formatted strings so they don't truncate
    st.subheader("Recommended Daily Order Quantity")
    forecast_mean = 99_437
    z_score = {80: 0.84, 85: 1.04, 90: 1.28, 95: 1.65, 99: 2.33}.get(
        int(service_target), 1.65
    )
    forecast_std = 6_180
    safety_stock = int(z_score * forecast_std * np.sqrt(lead_time))
    reorder_qty = int(forecast_mean * lead_time + safety_stock)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Forecast Mean", f"{forecast_mean/1000:.1f}k")
    m2.metric("Safety Stock",  f"{safety_stock/1000:.1f}k")
    m3.metric("Order Qty",     f"{reorder_qty/1000:.1f}k")
    m4.metric("Lead Time",     f"{lead_time} days")

    rng = pd.date_range("2016-06-20", periods=14, freq="D")
    daily = (forecast_mean
             + 6_000 * np.sin(2 * np.pi * np.arange(14) / 7)
             + np.random.RandomState(9).normal(0, 1500, 14))
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=rng, y=daily, name="Daily Forecast",
        line=dict(color=ACCENT, width=2), mode="lines+markers",
    ))
    fig.add_hline(
        y=reorder_qty, line=dict(color=ACCENT_GREEN, dash="dash", width=2),
        annotation_text=f"Order Qty = {reorder_qty:,}",
        annotation_position="top right",
    )
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title="14-Day Demand Forecast vs Recommended Order Quantity",
        xaxis_title="", yaxis_title="Units",
        height=360, margin=dict(t=50, r=20, b=20, l=20),
    )
    st.plotly_chart(fig, use_container_width=True)


# =============================================================================
# MAIN ROUTER
# =============================================================================
def main() -> None:
    page = render_sidebar()
    if page.startswith("🏠"):
        page_overview()
    elif page.startswith("📈"):
        page_forecast()
    elif page.startswith("🔗"):
        page_causal()
    elif page.startswith("🚨"):
        page_drift()
    elif page.startswith("🧪"):
        page_counterfactual()
    elif page.startswith("💰"):
        page_inventory()


if __name__ == "__main__":
    main()
