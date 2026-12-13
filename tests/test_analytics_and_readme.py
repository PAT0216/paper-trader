"""Tests for institutional performance analytics and automated README updater."""

import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.utils.update_readme_metrics import (
    END_MARKER,
    START_MARKER,
    build_live_metrics_markdown,
    update_readme,
)
from src.analytics.performance import (
    align_nav_frame,
    compute_drawdown_series,
    compute_equal_weight_blend_series,
    compute_fifo_trade_analytics,
    compute_strategy_metrics,
    compute_two_factor_attribution,
)


def test_capm_beta_and_alpha_exact_recovery():
    """Verify Newey-West CAPM OLS recovers known beta and annualized alpha accurately."""
    rng = np.random.default_rng(7)
    n = 252
    dates = pd.bdate_range("2025-01-02", periods=n + 1)
    rf_d = 0.04 / 252.0
    r_spy = rng.normal(0.0004, 0.01, size=n)
    true_alpha_d = 0.10 / 252.0
    true_beta = 1.25
    eps = rng.normal(0.0, 0.0005, size=n)
    eps = eps - np.mean(eps)
    r_strat = rf_d + true_alpha_d + true_beta * (r_spy - rf_d) + eps

    spy_nav = pd.Series(10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + r_spy)]), index=dates)
    strat_nav = pd.Series(10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + r_strat)]), index=dates)

    m = compute_strategy_metrics(strat_nav, spy_nav, rf_annual=0.04)
    assert abs(m["capm_beta"] - true_beta) < 0.03
    assert abs(m["capm_alpha_ann_pct"] - 10.0) < 1.5
    assert m["capm_alpha_tstat"] > 2.0
    assert m["capm_alpha_pval"] < 0.05
    assert m["cagr_is_annualized_reliable"] is True


def test_drawdown_and_timeframe_slicing():
    dates = pd.bdate_range("2025-01-02", periods=300)
    vals = np.linspace(10000, 12000, 300)
    vals[150:180] = 9600.0  # -20% below local peak
    s = pd.Series(vals, index=dates)
    dd = compute_drawdown_series(s)
    assert dd.max() <= 1e-9
    assert dd.min() < -10.0

    nav_1m = align_nav_frame({"a": s}, None, timeframe="1M")
    assert 15 <= len(nav_1m) <= 25


def test_two_factor_and_blend_computation():
    rng = np.random.default_rng(11)
    n = 260
    dates = pd.bdate_range("2025-01-02", periods=n + 1)
    r_spy = rng.normal(0.0003, 0.01, size=n)
    r_mom = 1.1 * r_spy + rng.normal(0.0002, 0.012, size=n)
    r_ml = 1.4 * r_spy - 0.25 * r_mom + rng.normal(0.0002, 0.005, size=n)

    nav = pd.DataFrame(
        {
            "SPY": 10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + r_spy)]),
            "momentum": 10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + r_mom)]),
            "ml": 10000.0 * np.concatenate([[1.0], np.cumprod(1.0 + r_ml)]),
        },
        index=dates,
    )
    res = compute_two_factor_attribution(nav, "ml", spy_col="SPY", mom_col="momentum")
    assert res is not None
    assert res["beta_mom"] < -0.10
    assert res["beta_spy"] > 1.20

    blend = compute_equal_weight_blend_series(nav, ["momentum", "ml"])
    assert len(blend) == len(nav)
    assert blend.iloc[0] == 10000.0


def test_fifo_trade_analytics_open_and_closed_lots():
    ledger = pd.DataFrame(
        [
            {"date": "2025-10-01", "ticker": "AAPL", "action": "BUY", "shares": 10, "price": 100.0, "amount": 1000.0},
            {"date": "2025-10-10", "ticker": "AAPL", "action": "BUY", "shares": 10, "price": 110.0, "amount": 1100.0},
            {"date": "2025-10-20", "ticker": "AAPL", "action": "SELL", "shares": 10, "price": 120.0, "amount": 1200.0},
        ]
    )
    res = compute_fifo_trade_analytics(ledger)
    assert res["closed_lots"] == 1
    assert res["win_rate_pct"] == 100.0
    assert res["mean_trade_ret_pct"] == 20.0
    assert res["open_lots"]["AAPL"]["shares"] == 10
    assert res["open_lots"]["AAPL"]["avg_cost"] == 110.0


def test_readme_updater_is_idempotent_and_contains_cagr(tmp_path):
    block = build_live_metrics_markdown(REPO_ROOT)
    assert "Annualized Return (CAGR)" in block
    assert "Beta (vs SPY)" in block
    assert "Sharpe Ratio" in block
    assert "live_performance_chart.svg" in block

    svg_path = os.path.join(REPO_ROOT, "docs/assets/live_performance_chart.svg")
    assert os.path.exists(svg_path)
    with open(svg_path, "r") as f:
        svg_text = f.read()
    assert svg_text.startswith("<svg") and "<polyline" in svg_text

    # Verify real README has markers and is already synced
    readme_path = os.path.join(REPO_ROOT, "README.md")
    with open(readme_path, "r") as f:
        text = f.read()
    assert START_MARKER in text and END_MARKER in text
    assert update_readme(readme_path) is False
