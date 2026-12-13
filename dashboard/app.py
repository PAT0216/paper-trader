"""
Paper Trader - S&P 500 Systematic Strategy Monitor
Institutional quantitative tearsheet, risk, and statistical attribution dashboard.
"""

from datetime import datetime
import json
import os
import sqlite3
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

try:
    from _data_version import LAST_DATA_UPDATE
except ImportError:
    LAST_DATA_UPDATE = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.analytics.performance import (
    RF_ANNUAL_DEFAULT,
    align_nav_frame,
    compute_drawdown_series,
    compute_equal_weight_blend_series,
    compute_fifo_trade_analytics,
    compute_monthly_returns,
    compute_strategy_metrics,
    compute_two_factor_attribution,
    extract_value_series,
)
from src.trading.ledger_utils import compute_cash_and_holdings_from_df

st.set_page_config(
    page_title="Paper Trader | S&P 500 Systematic Monitor",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============ STRATEGY METADATA & PALETTE ============
STRATEGY_META = {
    "momentum": {
        "label": "Momentum",
        "subtitle": "12-1M Factor",
        "cadence": "MONTHLY",
        "color": "#10b981",
        "fill": "rgba(16, 185, 129, 0.10)",
    },
    "ml": {
        "label": "XGBoost ML",
        "subtitle": "Multi-Horizon GBDT",
        "cadence": "DAILY",
        "color": "#38bdf8",
        "fill": "rgba(56, 189, 248, 0.10)",
    },
    "lstm": {
        "label": "LSTM Net",
        "subtitle": "60d Sequence Model",
        "cadence": "DAILY",
        "color": "#f59e0b",
        "fill": "rgba(245, 158, 11, 0.10)",
    },
    "blend": {
        "label": "Eq-Wt Blend",
        "subtitle": "3-Strategy Composite",
        "cadence": "COMPOSITE",
        "color": "#e2e8f0",
        "fill": "rgba(226, 232, 240, 0.08)",
    },
    "SPY": {
        "label": "SPY Benchmark",
        "subtitle": "S&P 500 ETF",
        "cadence": "BENCHMARK",
        "color": "#64748b",
        "fill": "rgba(100, 116, 139, 0.08)",
    },
}

# ============ INSTITUTIONAL DARK TERMINAL CSS ============
st.markdown(
    """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap');

    :root {
        --bg-canvas: #0b0e14;
        --bg-surface: #111622;
        --bg-surface-alt: #151b2a;
        --border-subtle: #1e2636;
        --border-strong: #2d384d;
        --text-primary: #f1f5f9;
        --text-secondary: #94a3b8;
        --text-muted: #64748b;
        --pos: #10b981;
        --neg: #ef4444;
        --warn: #f59e0b;
    }

    .stApp {
        background-color: var(--bg-canvas);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        color: var(--text-primary);
    }

    .block-container {
        padding-top: 1.15rem !important;
        padding-bottom: 2.25rem !important;
        max-width: 1460px !important;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0.5rem !important;
    }
    [data-testid="stToolbar"], [data-testid="stAppDeployButton"] {
        visibility: hidden !important;
        display: none !important;
    }
    footer { visibility: hidden !important; }
    #MainMenu { visibility: hidden !important; }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #090c12 !important;
        border-right: 1px solid var(--border-subtle) !important;
    }
    section[data-testid="stSidebar"] > div {
        background-color: #090c12 !important;
        padding-top: 1.25rem !important;
    }
    [data-testid="collapsedControl"] { color: var(--text-secondary) !important; }

    /* Typography */
    h1, h2, h3, h4 {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.02em !important;
    }
    p, label, li, .stMarkdown, .stCaption {
        font-family: 'Inter', sans-serif !important;
        color: var(--text-secondary);
    }
    .mono {
        font-family: 'JetBrains Mono', monospace !important;
        font-variant-numeric: tabular-nums !important;
    }

    /* Sidebar Brand & Labels */
    .sb-brand {
        padding-bottom: 14px;
        margin-bottom: 14px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .sb-brand-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.95rem;
        font-weight: 600;
        color: var(--text-primary);
        letter-spacing: 0.04em;
        margin: 0;
    }
    .sb-brand-sub {
        font-size: 0.62rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin: 4px 0 0 0;
    }
    .sb-label {
        font-size: 0.66rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.11em;
        margin: 18px 0 8px 0;
    }

    /* Freshness Chip */
    .status-chip {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 5px 10px;
        border-radius: 4px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        font-weight: 500;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        border: 1px solid var(--border-subtle);
    }
    .status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        display: inline-block;
    }

    /* Top Command Header */
    .term-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        padding-bottom: 12px;
        margin-bottom: 14px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .term-title {
        font-family: 'Inter', sans-serif;
        font-size: 1.38rem;
        font-weight: 600;
        color: var(--text-primary);
        letter-spacing: -0.025em;
        margin: 0;
        line-height: 1.2;
    }
    .term-sub {
        font-size: 0.76rem;
        color: var(--text-muted);
        margin: 3px 0 0 0;
    }
    .window-pill {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 4px;
        padding: 7px 12px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.71rem;
        color: var(--text-secondary);
        white-space: nowrap;
    }
    .window-pill strong {
        color: var(--text-primary);
        font-weight: 600;
    }

    /* Executive Strategy Cards */
    .kpi-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-top: 2px solid var(--border-strong);
        border-radius: 6px;
        padding: 13px 15px 12px 15px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        min-height: 168px;
    }
    .kpi-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 8px;
    }
    .kpi-name {
        font-size: 0.80rem;
        font-weight: 600;
        color: var(--text-primary);
        letter-spacing: 0.01em;
    }
    .kpi-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.60rem;
        font-weight: 500;
        color: var(--text-muted);
        background: var(--bg-surface-alt);
        border: 1px solid var(--border-subtle);
        padding: 2px 6px;
        border-radius: 3px;
        letter-spacing: 0.06em;
    }
    .kpi-primary-label {
        font-size: 0.62rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-bottom: 2px;
    }
    .kpi-primary-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 1.65rem;
        font-weight: 600;
        line-height: 1.15;
        letter-spacing: -0.02em;
    }
    .kpi-subline {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.70rem;
        color: var(--text-secondary);
        margin-top: 5px;
        line-height: 1.45;
        margin-bottom: 10px;
    }
    .kpi-subline-muted {
        color: var(--text-muted);
    }
    .kpi-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 6px;
        padding-top: 9px;
        border-top: 1px solid var(--border-subtle);
    }
    .kpi-cell-lbl {
        font-size: 0.60rem;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    .kpi-cell-val {
        font-family: 'JetBrains Mono', monospace;
        font-variant-numeric: tabular-nums;
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--text-primary);
        margin-top: 2px;
    }

    .pos { color: var(--pos) !important; }
    .neg { color: var(--neg) !important; }
    .muted { color: var(--text-muted) !important; }

    /* Section Headers */
    .sec-bar {
        display: flex;
        justify-content: space-between;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 6px 12px;
        margin: 16px 0 8px 0;
        padding-bottom: 6px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .sec-title {
        font-size: 0.72rem;
        font-weight: 600;
        color: var(--text-secondary);
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin: 0;
    }
    .sec-note {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.66rem;
        color: var(--text-muted);
        margin: 0;
    }

    /* Callout Panel */
    .quant-note {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-left: 3px solid #38bdf8;
        border-radius: 4px;
        padding: 12px 15px;
        margin: 8px 0 16px 0;
        font-size: 0.80rem;
        line-height: 1.55;
        color: var(--text-secondary);
    }
    .quant-note strong {
        color: var(--text-primary);
        font-weight: 600;
    }

    /* Exposure Strip */
    .exp-card {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 5px;
        padding: 11px 13px;
        margin-bottom: 10px;
    }
    .exp-row {
        display: flex;
        justify-content: space-between;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.72rem;
        color: var(--text-secondary);
        margin-bottom: 6px;
    }
    .exp-bar-track {
        width: 100%;
        height: 5px;
        background: #1e2636;
        border-radius: 2px;
        overflow: hidden;
    }
    .exp-bar-fill {
        height: 100%;
        border-radius: 2px;
    }

    /* Sidebar Spec Box */
    .spec-box {
        background: var(--bg-surface);
        border: 1px solid var(--border-subtle);
        border-radius: 5px;
        padding: 10px 12px;
        font-size: 0.72rem;
        line-height: 1.65;
        color: var(--text-secondary);
    }
    .spec-row {
        display: flex;
        justify-content: space-between;
        gap: 8px;
    }
    .spec-k { color: var(--text-muted); }
    .spec-v {
        font-family: 'JetBrains Mono', monospace;
        color: var(--text-primary);
        font-size: 0.70rem;
    }

    /* Radio & Tabs Refinement */
    .stRadio > div {
        gap: 3px !important;
        flex-direction: column !important;
    }
    .stRadio > div > label {
        background: transparent !important;
        border-radius: 4px !important;
        padding: 6px 10px !important;
        color: var(--text-secondary) !important;
        font-size: 0.78rem !important;
        font-weight: 500 !important;
        margin: 0 !important;
    }
    .stRadio > div > label:hover {
        background: var(--bg-surface) !important;
        color: var(--text-primary) !important;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 2px;
        border-bottom: 1px solid var(--border-subtle);
    }
    .stTabs [data-baseweb="tab"] {
        background: transparent;
        border: none;
        border-bottom: 2px solid transparent;
        padding: 10px 16px;
        color: var(--text-muted);
        font-size: 0.80rem;
        font-weight: 500;
        letter-spacing: 0.01em;
    }
    .stTabs [data-baseweb="tab"]:hover {
        color: var(--text-primary);
    }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        border-bottom: 2px solid #38bdf8 !important;
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }

    /* DataFrames */
    .stDataFrame {
        border: 1px solid var(--border-subtle) !important;
        border-radius: 5px !important;
        overflow: hidden !important;
    }

    hr {
        border-color: var(--border-subtle) !important;
        margin: 16px 0 !important;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============ DATA LOADING ============
def _repo_path(rel_path: str) -> str:
    return os.path.join(REPO_ROOT, rel_path)


@st.cache_data(ttl=300)
def load_ledger(portfolio_id: str) -> pd.DataFrame:
    rel_path = f"data/ledgers/ledger_{portfolio_id}.csv"
    full_path = _repo_path(rel_path)
    if not os.path.exists(full_path):
        return pd.DataFrame()
    df = pd.read_csv(full_path)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


@st.cache_data(ttl=300)
def load_portfolio_snapshot() -> dict:
    path = _repo_path("data/portfolio_snapshot.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            return json.load(f)
    return {}


@st.cache_data(ttl=300)
def load_spy_series() -> pd.Series:
    path = _repo_path("data/spy_benchmark.json")
    if os.path.exists(path):
        with open(path, "r") as f:
            raw = json.load(f)
        if "portfolio_history" in raw and raw["portfolio_history"]:
            sdf = pd.DataFrame(raw["portfolio_history"], columns=["date", "value"])
            sdf["date"] = pd.to_datetime(sdf["date"], errors="coerce")
            sdf = sdf.dropna(subset=["date", "value"]).sort_values("date").drop_duplicates(subset=["date"], keep="last")
            return pd.Series(sdf["value"].astype(float).values, index=pd.DatetimeIndex(sdf["date"].values), name="SPY")

    db_path = _repo_path("data/market.db")
    if os.path.exists(db_path):
        con = sqlite3.connect(db_path)
        try:
            q = "SELECT date, COALESCE(adj_close, close) AS px FROM price_data WHERE ticker = 'SPY' ORDER BY date ASC"
            sdf = pd.read_sql_query(q, con)
            if not sdf.empty:
                sdf["date"] = pd.to_datetime(sdf["date"], errors="coerce")
                sdf = sdf.dropna(subset=["date", "px"])
                px = sdf["px"].astype(float).values
                norm = (px / px[0]) * 10000.0
                return pd.Series(norm, index=pd.DatetimeIndex(sdf["date"].values), name="SPY")
        finally:
            con.close()
    return pd.Series(dtype=float)


def _fmt_signed(val, suffix="%", decimals=2) -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}{suffix}"


def _fmt_num(val, decimals=2, suffix="") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return "--"
    return f"{val:.{decimals}f}{suffix}"


def _color_cls(val) -> str:
    if val is None:
        return "muted"
    return "pos" if val >= 0 else "neg"


# ============ LOAD ALL CORE DATA ============
ALL_STRATEGIES = ["momentum", "ml", "lstm"]
all_ledgers = {pid: load_ledger(pid) for pid in ALL_STRATEGIES}
all_ledgers = {k: v for k, v in all_ledgers.items() if not v.empty}
snapshot = load_portfolio_snapshot()
spy_full = load_spy_series()


# ============ SIDEBAR CONTROLS ============
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <p class="sb-brand-title">PAPER TRADER</p>
            <p class="sb-brand-sub">S&amp;P 500 Quant Monitor</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    price_dt_str = snapshot.get("price_date", "")
    badge_text = "DATA UNKNOWN"
    badge_color = "#64748b"
    badge_bg = "rgba(100, 116, 139, 0.12)"
    if price_dt_str:
        try:
            age_days = (datetime.utcnow().date() - pd.to_datetime(price_dt_str).date()).days
            dt_fmt = pd.to_datetime(price_dt_str).strftime("%b %d, %Y")
            if age_days <= 4:
                badge_text = f"LIVE · {dt_fmt}"
                badge_color = "#10b981"
                badge_bg = "rgba(16, 185, 129, 0.10)"
            else:
                badge_text = f"STALE ({age_days}D) · {dt_fmt}"
                badge_color = "#f59e0b"
                badge_bg = "rgba(245, 158, 11, 0.10)"
        except Exception:
            pass

    st.markdown(
        f"""
        <div style="margin-bottom: 6px;">
            <span class="status-chip" style="color: {badge_color}; background: {badge_bg}; border-color: {badge_color}33;">
                <span class="status-dot" style="background: {badge_color};"></span>
                {badge_text}
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-label">Portfolio Scope</div>', unsafe_allow_html=True)
    view_choice = st.radio(
        "Portfolio Scope",
        options=["All Strategies", "Momentum", "XGBoost ML", "LSTM Net"],
        index=0,
        label_visibility="collapsed",
    )
    if view_choice == "All Strategies":
        active_pids = [p for p in ALL_STRATEGIES if p in all_ledgers]
    elif view_choice == "Momentum":
        active_pids = ["momentum"] if "momentum" in all_ledgers else []
    elif view_choice == "XGBoost ML":
        active_pids = ["ml"] if "ml" in all_ledgers else []
    else:
        active_pids = ["lstm"] if "lstm" in all_ledgers else []

    st.markdown('<div class="sb-label">Evaluation Window</div>', unsafe_allow_html=True)
    timeframe = st.segmented_control(
        "Evaluation Window",
        options=["ALL", "1Y", "6M", "3M", "YTD", "1M"],
        default="ALL",
        label_visibility="collapsed",
    )
    if not timeframe:
        timeframe = "ALL"

    st.markdown('<div class="sb-label">Chart Display</div>', unsafe_allow_html=True)
    y_mode = st.radio(
        "Y-Axis Scale",
        options=["Cumulative Return (%)", "Portfolio NAV ($)"],
        index=0,
        label_visibility="collapsed",
    )
    show_blend = st.checkbox(
        "Overlay Equal-Weight Blend",
        value=False,
        disabled=len(active_pids) < 2,
    )

    st.markdown('<div class="sb-label">Simulation Parameters</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="spec-box">
            <div class="spec-row"><span class="spec-k">Universe</span><span class="spec-v">S&amp;P 500</span></div>
            <div class="spec-row"><span class="spec-k">Initial NAV</span><span class="spec-v">$10,000 / book</span></div>
            <div class="spec-row"><span class="spec-k">Slippage</span><span class="spec-v">5 bps / side</span></div>
            <div class="spec-row"><span class="spec-k">Risk-Free Rate</span><span class="spec-v">{RF_ANNUAL_DEFAULT * 100:.1f}% (T-Bill)</span></div>
            <div class="spec-row"><span class="spec-k">HAC Lags</span><span class="spec-v">Newey-West (5)</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div style="margin-top: 22px; padding-top: 14px; border-top: 1px solid #1e2636; display: flex; flex-direction: column; gap: 7px;">
            <a href="https://github.com/PAT0216/paper-trader" target="_blank"
               style="color: #94a3b8; text-decoration: none; font-size: 0.74rem; font-family: 'JetBrains Mono', monospace;">
                GitHub / PAT0216/paper-trader
            </a>
            <a href="https://pat0216.github.io" target="_blank"
               style="color: #64748b; text-decoration: none; font-size: 0.72rem; font-family: 'JetBrains Mono', monospace;">
                Prabuddha Tamhane
            </a>
        </div>
        """,
        unsafe_allow_html=True,
    )


if not all_ledgers or not active_pids:
    st.info("No trading ledger data available. Run strategy execution workflows to populate ledgers.")
    st.stop()


# ============ COMPUTE ALIGNED NAV & METRICS ============
all_series = {pid: extract_value_series(df) for pid, df in all_ledgers.items()}
nav_all_full = align_nav_frame(all_series, spy_full, timeframe="ALL")
nav_window = align_nav_frame(all_series, spy_full, timeframe=timeframe)

if nav_window.empty:
    st.warning("Insufficient overlapping dates to compute metrics.")
    st.stop()

win_start = nav_window.index[0].strftime("%b %d, %Y")
win_end = nav_window.index[-1].strftime("%b %d, %Y")
n_ret_days = max(1, len(nav_window) - 1)
win_years = n_ret_days / 252.0
use_cagr_headline = n_ret_days >= 180

spy_win = nav_window["SPY"] if "SPY" in nav_window.columns else None
metrics_map = {}
for pid in ALL_STRATEGIES:
    if pid in nav_window.columns:
        metrics_map[pid] = compute_strategy_metrics(nav_window[pid], spy_win, rf_annual=RF_ANNUAL_DEFAULT)
if spy_win is not None:
    metrics_map["SPY"] = compute_strategy_metrics(spy_win, None, rf_annual=RF_ANNUAL_DEFAULT)

blend_series_win = compute_equal_weight_blend_series(nav_window, [p for p in ALL_STRATEGIES if p in nav_window.columns])
if not blend_series_win.empty:
    metrics_map["blend"] = compute_strategy_metrics(blend_series_win, spy_win, rf_annual=RF_ANNUAL_DEFAULT)

trade_stats_map = {
    pid: compute_fifo_trade_analytics(all_ledgers[pid], all_series.get(pid))
    for pid in ALL_STRATEGIES
    if pid in all_ledgers
}


# ============ HEADER BAR ============
st.markdown(
    f"""
    <div class="term-header">
        <div>
            <div class="term-title">Systematic Strategy Monitor</div>
            <p class="term-sub">
                Three independent quantitative models competing live on S&amp;P 500 equities · Leak-free V2 execution ledgers
            </p>
        </div>
        <div class="window-pill">
            WINDOW: <strong>{win_start} &ndash; {win_end}</strong> &nbsp;|&nbsp;
            <strong>{n_ret_days}</strong> trading days ({win_years:.2f} yrs)
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# ============ EXECUTIVE KPI STRIP ============
card_keys = list(active_pids) + (["SPY"] if "SPY" in metrics_map else [])
kpi_cols = st.columns(len(card_keys), gap="medium")

for idx, key in enumerate(card_keys):
    m = metrics_map.get(key, {})
    meta = STRATEGY_META[key]
    if not m:
        continue

    if use_cagr_headline:
        primary_lbl = f"CAGR (Ann. · {win_years:.2f}y)"
        primary_val = m["cagr_pct"]
    else:
        primary_lbl = f"Period Return ({n_ret_days}d)"
        primary_val = m["cum_return_pct"]

    primary_cls = _color_cls(primary_val)
    nav_now = m["end_nav"]
    cum_ret = m["cum_return_pct"]

    if key == "SPY":
        subline_1 = f"Cum {_fmt_signed(cum_ret)} · Idx ${nav_now:,.0f}"
        subline_2 = '<span class="kpi-subline-muted">S&amp;P 500 Total Benchmark</span>'
        c3_lbl, c3_val = "ANN VOL", _fmt_num(m["ann_vol_pct"], 1, "%")
    else:
        excess_val = m["excess_cagr_pct"] if use_cagr_headline else m["excess_cum_pct"]
        excess_lbl = "CAGR vs SPY" if use_cagr_headline else "vs SPY"
        ex_cls = _color_cls(excess_val)
        subline_1 = f"Cum {_fmt_signed(cum_ret)} · NAV ${nav_now:,.0f}"
        subline_2 = f'<span class="{ex_cls}">{_fmt_signed(excess_val)}</span> <span class="kpi-subline-muted">{excess_lbl}</span>'
        c3_lbl, c3_val = "BETA", _fmt_num(m["capm_beta"], 2)

    with kpi_cols[idx]:
        st.markdown(
            f"""
            <div class="kpi-card" style="border-top-color: {meta['color']};">
                <div>
                    <div class="kpi-head">
                        <span class="kpi-name">{meta['label']}</span>
                        <span class="kpi-tag">{meta['cadence']}</span>
                    </div>
                    <div class="kpi-primary-label">{primary_lbl}</div>
                    <div class="kpi-primary-val {primary_cls}">{_fmt_signed(primary_val)}</div>
                    <div class="kpi-subline">{subline_1}<br/>{subline_2}</div>
                </div>
                <div class="kpi-grid">
                    <div>
                        <div class="kpi-cell-lbl">Sharpe</div>
                        <div class="kpi-cell-val">{_fmt_num(m['sharpe'], 2)}</div>
                    </div>
                    <div>
                        <div class="kpi-cell-lbl">Max DD</div>
                        <div class="kpi-cell-val neg">{_fmt_num(m['max_drawdown_pct'], 1, '%')}</div>
                    </div>
                    <div>
                        <div class="kpi-cell-lbl">{c3_lbl}</div>
                        <div class="kpi-cell-val">{c3_val}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============ PRIMARY VISUAL: EQUITY CURVE + UNDERWATER DRAWDOWN ============
st.markdown(
    f"""
    <div class="sec-bar">
        <p class="sec-title">Cumulative Performance &amp; Underwater Drawdown</p>
        <p class="sec-note">Indexed to window start ({win_start}) · Synchronized daily NAV</p>
    </div>
    """,
    unsafe_allow_html=True,
)

fig = make_subplots(
    rows=2,
    cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.70, 0.30],
)

plot_keys = list(active_pids)
if show_blend and not blend_series_win.empty:
    plot_keys.append("blend")

is_pct_mode = y_mode.startswith("Cumulative")

for key in plot_keys:
    series = blend_series_win if key == "blend" else nav_window[key]
    meta = STRATEGY_META[key]
    base = float(series.iloc[0])
    if is_pct_mode:
        y_vals = ((series / base) - 1.0) * 100.0
        hover_fmt = f"{meta['label']}: %{{y:+.2f}}%<extra></extra>"
    else:
        y_vals = (series / base) * 10000.0 if timeframe != "ALL" else series
        hover_fmt = f"{meta['label']}: $%{{y:,.0f}}<extra></extra>"

    dash_style = "dash" if key == "blend" else "solid"
    fig.add_trace(
        go.Scatter(
            x=series.index,
            y=y_vals,
            name=meta["label"],
            line=dict(color=meta["color"], width=2.0, dash=dash_style),
            hovertemplate=hover_fmt,
            legendgroup=key,
        ),
        row=1,
        col=1,
    )

    dd = compute_drawdown_series(series)
    fig.add_trace(
        go.Scatter(
            x=dd.index,
            y=dd,
            name=meta["label"],
            line=dict(color=meta["color"], width=1.4, dash=dash_style),
            hovertemplate=f"{meta['label']} DD: %{{y:.1f}}%<extra></extra>",
            legendgroup=key,
            showlegend=False,
        ),
        row=2,
        col=1,
    )

if spy_win is not None:
    meta = STRATEGY_META["SPY"]
    base_spy = float(spy_win.iloc[0])
    if is_pct_mode:
        y_spy = ((spy_win / base_spy) - 1.0) * 100.0
        hover_spy = "SPY: %{y:+.2f}%<extra></extra>"
    else:
        y_spy = (spy_win / base_spy) * 10000.0
        hover_spy = "SPY: $%{y:,.0f}<extra></extra>"

    fig.add_trace(
        go.Scatter(
            x=spy_win.index,
            y=y_spy,
            name="SPY Benchmark",
            line=dict(color=meta["color"], width=1.5, dash="dot"),
            hovertemplate=hover_spy,
            legendgroup="SPY",
        ),
        row=1,
        col=1,
    )

    dd_spy = compute_drawdown_series(spy_win)
    fig.add_trace(
        go.Scatter(
            x=dd_spy.index,
            y=dd_spy,
            name="SPY Benchmark",
            line=dict(color=meta["color"], width=1.2, dash="dot"),
            hovertemplate="SPY DD: %{y:.1f}%<extra></extra>",
            legendgroup="SPY",
            showlegend=False,
        ),
        row=2,
        col=1,
    )

# Baseline rule on top panel
ref_val = 0.0 if is_pct_mode else 10000.0
fig.add_hline(y=ref_val, line_width=1, line_dash="solid", line_color="rgba(148,163,184,0.18)", row=1, col=1)
fig.add_hline(y=0.0, line_width=1, line_dash="solid", line_color="rgba(148,163,184,0.18)", row=2, col=1)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#111622",
    plot_bgcolor="#111622",
    font=dict(family="JetBrains Mono, monospace", color="#94a3b8", size=11),
    legend=dict(
        orientation="h",
        yanchor="bottom",
        y=1.02,
        xanchor="left",
        x=0.0,
        bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=11, color="#cbd5e1"),
    ),
    margin=dict(l=12, r=16, t=34, b=10),
    hovermode="x unified",
    hoverlabel=dict(
        bgcolor="#0b0e14",
        bordercolor="#2d384d",
        font=dict(family="JetBrains Mono, monospace", size=11, color="#f1f5f9"),
    ),
    height=445,
)

fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.06)", showline=False, zeroline=False)
fig.update_yaxes(
    row=1,
    col=1,
    showgrid=True,
    gridcolor="rgba(148,163,184,0.07)",
    zeroline=False,
    ticksuffix="%" if is_pct_mode else "",
    tickprefix="" if is_pct_mode else "$",
    tickformat="+.0f" if is_pct_mode else ",.0f",
    title_text="Return" if is_pct_mode else "NAV",
    title_font=dict(size=10, color="#64748b"),
)
fig.update_yaxes(
    row=2,
    col=1,
    showgrid=True,
    gridcolor="rgba(148,163,184,0.07)",
    zeroline=False,
    ticksuffix="%",
    tickformat=".0f",
    title_text="Drawdown",
    title_font=dict(size=10, color="#64748b"),
)

st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})


# ============ DEEP-DIVE ANALYTICAL TABS ============
tab_tearsheet, tab_stats, tab_holdings, tab_trades = st.tabs(
    [
        "Tearsheet & Risk",
        "Statistical Attribution",
        "Holdings & Exposure",
        "Execution & Trade Audit",
    ]
)


# -------- TAB 1: TEARSHEET & RISK --------
with tab_tearsheet:
    st.markdown(
        f"""
        <div class="sec-bar" style="margin-top: 8px;">
            <p class="sec-title">Risk-Adjusted Performance Tearsheet</p>
            <p class="sec-note">Window: {win_start} &ndash; {win_end} ({n_ret_days}d) · rf = {RF_ANNUAL_DEFAULT * 100:.1f}%</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tear_keys = list(active_pids)
    if len(active_pids) >= 2 and "blend" in metrics_map:
        tear_keys.append("blend")
    if "SPY" in metrics_map:
        tear_keys.append("SPY")

    rows = []
    for k in tear_keys:
        m = metrics_map.get(k, {})
        if not m:
            continue
        meta = STRATEGY_META[k]
        if k in all_ledgers:
            holdings_d, cash_b = compute_cash_and_holdings_from_df(all_ledgers[k])
            n_pos = len([v for v in holdings_d.values() if v > 0])
            nav_latest = float(all_series[k].iloc[-1])
            inv_pct = max(0.0, (1.0 - cash_b / nav_latest) * 100.0) if nav_latest > 0 else 0.0
            turn_str = f"{trade_stats_map[k]['ann_turnover_x']:.2f}x"
        elif k == "blend":
            n_pos = None
            inv_pct = None
            turn_str = "--"
        else:
            n_pos = None
            inv_pct = 100.0
            turn_str = "0.00x"

        rows.append(
            {
                "Book": meta["label"],
                "CAGR (Ann.)": _fmt_signed(m["cagr_pct"]) if use_cagr_headline else f"{_fmt_signed(m['cagr_pct'])}*",
                "Cum. Return": _fmt_signed(m["cum_return_pct"]),
                "Excess vs SPY": _fmt_signed(m["excess_cum_pct"]) if k != "SPY" else "--",
                "Ann. Vol": _fmt_num(m["ann_vol_pct"], 1, "%"),
                "Sharpe": _fmt_num(m["sharpe"], 2),
                "Sortino": _fmt_num(m["sortino"], 2),
                "Max DD": _fmt_num(m["max_drawdown_pct"], 1, "%"),
                "Calmar": _fmt_num(m["calmar"], 2),
                "Beta": _fmt_num(m["capm_beta"], 2) if k != "SPY" else "1.00",
                "Alpha (Ann.)": _fmt_signed(m["capm_alpha_ann_pct"]) if k != "SPY" else "--",
                "Alpha t-stat": _fmt_num(m["capm_alpha_tstat"], 2) if k != "SPY" else "--",
                "Info Ratio": _fmt_num(m["info_ratio"], 2) if k != "SPY" else "--",
                "Invested": f"{inv_pct:.0f}%" if inv_pct is not None else "--",
                "Positions": f"{n_pos}" if n_pos is not None else "--",
                "Ann. Turn": turn_str,
            }
        )

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    if not use_cagr_headline:
        st.caption("*Sub-1-year window selected: annualized CAGR is extrapolated and should be interpreted alongside period return.")

    # Monthly Returns Calendar Matrix
    st.markdown(
        """
        <div class="sec-bar">
            <p class="sec-title">Monthly Return Matrix (%)</p>
            <p class="sec-note">Full live history · Month-end mark-to-market</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m_options = list(active_pids) + (["SPY"] if "SPY" in nav_all_full.columns else [])
    m_sel = st.segmented_control(
        "Monthly Return Strategy",
        options=m_options,
        format_func=lambda x: STRATEGY_META[x]["label"],
        default=m_options[0],
        label_visibility="collapsed",
    )
    if not m_sel:
        m_sel = m_options[0]

    m_series = nav_all_full[m_sel] if m_sel in nav_all_full.columns else pd.Series(dtype=float)
    mpiv = compute_monthly_returns(m_series)
    if not mpiv.empty:
        month_order = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        cols_present = [c for c in month_order if c in mpiv.columns]
        mpiv = mpiv[cols_present]
        z_vals = mpiv.values.astype(float)
        text_vals = [[f"{v:+.1f}%" if pd.notna(v) else "" for v in row] for row in z_vals]

        hm = go.Figure(
            data=go.Heatmap(
                z=z_vals,
                x=cols_present,
                y=[str(y) for y in mpiv.index],
                text=text_vals,
                texttemplate="%{text}",
                textfont=dict(family="JetBrains Mono, monospace", size=11, color="#f1f5f9"),
                colorscale=[
                    [0.0, "#7f1d1d"],
                    [0.35, "#3b1d24"],
                    [0.5, "#151b2a"],
                    [0.65, "#11332a"],
                    [1.0, "#065f46"],
                ],
                zmid=0.0,
                zmin=-18.0,
                zmax=18.0,
                showscale=False,
                xgap=3,
                ygap=3,
                hovertemplate="%{y} %{x}: %{z:+.2f}%<extra></extra>",
            )
        )
        hm.update_layout(
            template="plotly_dark",
            paper_bgcolor="#111622",
            plot_bgcolor="#111622",
            margin=dict(l=10, r=10, t=12, b=10),
            height=max(130, 56 + 46 * len(mpiv)),
            xaxis=dict(side="top", tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#94a3b8")),
            yaxis=dict(autorange="reversed", tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#cbd5e1")),
        )
        st.plotly_chart(hm, use_container_width=True, config={"displayModeBar": False})


# -------- TAB 2: STATISTICAL ATTRIBUTION --------
with tab_stats:
    st.markdown(
        f"""
        <div class="quant-note">
            <strong>Statistical Significance Assessment ({win_start} &ndash; {win_end}, N = {n_ret_days} days):</strong>
            Point-estimate alpha is positive for Momentum and XGBoost ML, but standard errors on a {win_years:.2f}-year
            concentrated equity track record remain wide (+/- 10% to 18%/yr). All Newey-West HAC alpha <em>t</em>-statistics
            are below 2.0, meaning outperformance over SPY is <strong>not yet statistically significant</strong>.
            Minimum Track Record Length (MinTRL, Bailey &amp; Lopez de Prado) indicates 11&ndash;17 years of live returns
            would be required at current volatility to confirm excess Sharpe at 95% confidence.
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sec-bar" style="margin-top: 6px;">
            <p class="sec-title">CAPM Alpha / Beta &amp; Track Record Sufficiency</p>
            <p class="sec-note">CAPM OLS · Newey-West HAC (5 lags)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    capm_rows = []
    for k in [p for p in ALL_STRATEGIES if p in metrics_map] + (["blend"] if "blend" in metrics_map else []):
        m = metrics_map[k]
        if m.get("capm_beta") is None:
            continue
        t_val = m["capm_alpha_tstat"]
        sig_label = "Significant (p < 0.05)" if (m["capm_alpha_pval"] is not None and m["capm_alpha_pval"] < 0.05) else "Not Significant"
        mintrl_str = f"{m['mintrl_years_vs_spy']:.1f} yrs" if m["mintrl_years_vs_spy"] is not None else "> 100 yrs"
        capm_rows.append(
            {
                "Strategy": STRATEGY_META[k]["label"],
                "CAPM Beta (SE)": f"{m['capm_beta']:.2f} (+/-{m['capm_beta_se']:.2f})",
                "R^2 (Market)": f"{m['capm_r2']:.3f}",
                "CAPM Alpha (Ann.)": f"{_fmt_signed(m['capm_alpha_ann_pct'])} (+/-{m['capm_alpha_se_ann_pct']:.1f}%)",
                "HAC t-stat": f"{t_val:.2f}",
                "p-value": f"{m['capm_alpha_pval']:.3f}",
                "PSR vs SPY": f"{m['psr_vs_spy']:.1f}%",
                "MinTRL (95%)": mintrl_str,
                "Verdict": sig_label,
            }
        )
    st.dataframe(pd.DataFrame(capm_rows), use_container_width=True, hide_index=True)

    col_2f, col_corr = st.columns([1.15, 1.0], gap="medium")

    with col_2f:
        st.markdown(
            """
            <div class="sec-bar">
                <p class="sec-title">2-Factor Test (SPY + Momentum)</p>
                <p class="sec-note">Orthogonality check</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        tf_rows = []
        for target in ["ml", "lstm"]:
            res_2f = compute_two_factor_attribution(nav_window, target, spy_col="SPY", mom_col="momentum")
            if res_2f:
                tf_rows.append(
                    {
                        "Strategy": STRATEGY_META[target]["label"],
                        "Beta (SPY)": f"{res_2f['beta_spy']:+.2f} (t={res_2f['beta_spy_tstat']:.1f})",
                        "Beta (Momentum)": f"{res_2f['beta_mom']:+.2f} (t={res_2f['beta_mom_tstat']:.2f})",
                        "Residual Alpha": f"{res_2f['alpha_ann_pct']:+.2f}% (t={res_2f['alpha_tstat']:.2f})",
                        "2F R^2": f"{res_2f['r2']:.3f}",
                    }
                )
        if tf_rows:
            st.dataframe(pd.DataFrame(tf_rows), use_container_width=True, hide_index=True)
            st.caption(
                "Negative Momentum betas show ML and LSTM behave with a contrarian/mean-reverting tilt relative to "
                "the 12-1M Momentum book, providing diversification in an equal-weight blend."
            )

    with col_corr:
        st.markdown(
            """
            <div class="sec-bar">
                <p class="sec-title">Daily Return Correlation</p>
                <p class="sec-note">Selected window</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        corr_cols = [c for c in ["momentum", "ml", "lstm", "SPY"] if c in nav_window.columns]
        if len(corr_cols) >= 2:
            cmat = nav_window[corr_cols].pct_change().dropna().corr()
            labels = [STRATEGY_META[c]["label"].replace(" Benchmark", "") for c in corr_cols]
            cfig = go.Figure(
                data=go.Heatmap(
                    z=cmat.values,
                    x=labels,
                    y=labels,
                    text=[[f"{v:.2f}" for v in row] for row in cmat.values],
                    texttemplate="%{text}",
                    textfont=dict(family="JetBrains Mono, monospace", size=11, color="#f1f5f9"),
                    colorscale=[[0.0, "#1e293b"], [0.5, "#1d4ed8"], [1.0, "#0ea5e9"]],
                    zmin=-0.2,
                    zmax=1.0,
                    showscale=False,
                    xgap=3,
                    ygap=3,
                    hovertemplate="%{y} vs %{x}: %{z:.3f}<extra></extra>",
                )
            )
            cfig.update_layout(
                template="plotly_dark",
                paper_bgcolor="#111622",
                plot_bgcolor="#111622",
                margin=dict(l=8, r=8, t=12, b=8),
                height=230,
                xaxis=dict(tickfont=dict(family="Inter, sans-serif", size=10, color="#94a3b8")),
                yaxis=dict(autorange="reversed", tickfont=dict(family="Inter, sans-serif", size=10, color="#cbd5e1")),
            )
            st.plotly_chart(cfig, use_container_width=True, config={"displayModeBar": False})


# -------- TAB 3: HOLDINGS & EXPOSURE --------
with tab_holdings:
    st.markdown(
        """
        <div class="sec-bar" style="margin-top: 8px;">
            <p class="sec-title">Open Book Holdings &amp; Cash Allocation</p>
            <p class="sec-note">Authoritative ledger replay · FIFO open-lot cost basis</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    h_cols = st.columns(len(active_pids), gap="medium")
    for idx, pid in enumerate(active_pids):
        meta = STRATEGY_META[pid]
        df_led = all_ledgers[pid]
        holdings_dict, cash_bal = compute_cash_and_holdings_from_df(df_led)
        nav_cur = float(all_series[pid].iloc[-1])
        eq_val = max(0.0, nav_cur - cash_bal)
        inv_pct = (eq_val / nav_cur * 100.0) if nav_cur > 0 else 0.0
        open_lots = trade_stats_map[pid].get("open_lots", {})

        with h_cols[idx]:
            st.markdown(
                f"""
                <div class="exp-card" style="border-top: 2px solid {meta['color']};">
                    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                        <span style="font-weight:600; font-size:0.82rem; color:#f1f5f9;">{meta['label']}</span>
                        <span class="mono" style="font-size:0.74rem; color:#cbd5e1;">NAV ${nav_cur:,.0f}</span>
                    </div>
                    <div class="exp-row">
                        <span>Equity {inv_pct:.1f}% (${eq_val:,.0f})</span>
                        <span>Cash {100.0 - inv_pct:.1f}% (${cash_bal:,.0f})</span>
                    </div>
                    <div class="exp-bar-track">
                        <div class="exp-bar-fill" style="width: {min(100.0, max(0.0, inv_pct)):.1f}%; background: {meta['color']};"></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            h_rows = []
            for ticker, sh in sorted(holdings_dict.items()):
                if sh <= 0:
                    continue
                lot = open_lots.get(ticker, {})
                avg_cost = lot.get("avg_cost", 0.0)
                cost_basis = lot.get("cost_basis", 0.0)
                est_wt = (cost_basis / nav_cur * 100.0) if nav_cur > 0 else 0.0
                h_rows.append(
                    {
                        "Ticker": ticker,
                        "Shares": int(sh),
                        "Avg Cost": f"${avg_cost:,.2f}" if avg_cost > 0 else "--",
                        "Cost Basis": f"${cost_basis:,.0f}" if cost_basis > 0 else "--",
                        "Cost Wt": f"{est_wt:.1f}%",
                        "_sort": cost_basis,
                    }
                )
            if not h_rows:
                st.caption("100% cash — no open positions.")
            else:
                hdf = pd.DataFrame(h_rows).sort_values("_sort", ascending=False).drop(columns=["_sort"])
                st.dataframe(
                    hdf,
                    use_container_width=True,
                    hide_index=True,
                    height=min(360, 42 + len(hdf) * 35),
                )


# -------- TAB 4: EXECUTION & TRADE AUDIT --------
with tab_trades:
    st.markdown(
        """
        <div class="sec-bar" style="margin-top: 8px;">
            <p class="sec-title">Closed-Lot Trade Skill &amp; Turnover Friction (FIFO)</p>
            <p class="sec-note">Full ledger history · Round-trip slippage sensitivity</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tr_rows = []
    for pid in active_pids:
        ts = trade_stats_map[pid]
        tr_rows.append(
            {
                "Strategy": STRATEGY_META[pid]["label"],
                "Executions": ts["total_executions"],
                "Closed Lots": ts["closed_lots"],
                "Win Rate": f"{ts['win_rate_pct']:.1f}%" if ts["win_rate_pct"] is not None else "--",
                "Mean Trade": _fmt_signed(ts["mean_trade_ret_pct"]),
                "Avg Win / Loss": (
                    f"+{ts['avg_win_pct']:.1f}% / {ts['avg_loss_pct']:.1f}%"
                    if ts["avg_win_pct"] is not None
                    else "--"
                ),
                "Payoff": f"{ts['payoff_ratio']:.2f}x" if ts["payoff_ratio"] is not None else "--",
                "Profit Factor": f"{ts['profit_factor']:.2f}" if ts["profit_factor"] is not None else "--",
                "Med. Hold": f"{int(ts['median_hold_days'])}d" if ts["median_hold_days"] is not None else "--",
                "Ann. Turnover": f"{ts['ann_turnover_x']:.2f}x",
                "5 bps Drag": f"{ts['est_cost_drag_5bps_pct']:.2f}%/yr",
                "20 bps Drag": f"{ts['est_cost_drag_20bps_pct']:.2f}%/yr",
            }
        )
    st.dataframe(pd.DataFrame(tr_rows), use_container_width=True, hide_index=True)

    st.markdown(
        """
        <div class="sec-bar">
            <p class="sec-title">Recent Execution Tape</p>
            <p class="sec-note">Latest 25 fills from immutable Git ledger</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(active_pids) > 1:
        tape_pid = st.segmented_control(
            "Execution Tape Strategy",
            options=active_pids,
            format_func=lambda x: STRATEGY_META[x]["label"],
            default=active_pids[0],
            label_visibility="collapsed",
        )
        if not tape_pid:
            tape_pid = active_pids[0]
    else:
        tape_pid = active_pids[0]

    raw_tape = all_ledgers[tape_pid]
    fills = raw_tape[
        (raw_tape["ticker"] != "CASH")
        & (raw_tape["ticker"] != "PORTFOLIO")
        & (raw_tape["action"].isin(["BUY", "SELL"]))
    ].sort_values("date", kind="mergesort").tail(25).iloc[::-1]

    if fills.empty:
        st.caption("No executions recorded.")
    else:
        disp = pd.DataFrame(
            {
                "Date": pd.to_datetime(fills["date"]).dt.strftime("%Y-%m-%d"),
                "Ticker": fills["ticker"].astype(str),
                "Side": fills["action"].astype(str),
                "Shares": fills["shares"].astype(int),
                "Exec Price": fills["price"].apply(lambda x: f"${float(x):,.2f}"),
                "Notional": fills["amount"].apply(lambda x: f"${abs(float(x)):,.2f}"),
            }
        )
        if "reason" in fills.columns:
            disp["Reason"] = fills["reason"].fillna("").astype(str)
        st.dataframe(disp, use_container_width=True, hide_index=True, height=380)


# ============ FOOTER ============
st.markdown(
    """
    <div style="margin-top: 28px; padding-top: 14px; border-top: 1px solid #1e2636;
                display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px;
                font-size: 0.72rem; color: #64748b;">
        <span>Paper Trader AI · S&amp;P 500 Systematic Research Sandbox · Built by
            <a href="https://pat0216.github.io" target="_blank" style="color: #94a3b8; text-decoration: none;">Prabuddha Tamhane</a>
        </span>
        <span class="mono">Simulated paper execution only · Not investment advice</span>
    </div>
    """,
    unsafe_allow_html=True,
)
