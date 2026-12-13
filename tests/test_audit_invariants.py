"""
Audit Invariant & Regression Test Suite (Gates A, B, C).

Enforces accounting invariants, zero-leakage prefix/split invariants,
backtester execution parity, and strategy/config contracts uncovered during
the December 2026 audit.
"""

import os
import tempfile
import numpy as np
import pandas as pd
import pytest

from src.trading.portfolio import Portfolio
from src.trading.ledger_utils import (
    append_portfolio_value_to_ledger,
    compute_cash_and_holdings_from_df,
    get_current_holdings_from_ledger,
)
from src.trading.risk_manager import RiskManager, RiskLimits, DrawdownController
from src.analytics.portfolio_comparison import PortfolioComparison
from src.features.indicators import generate_features
from src.features.behavioral_factors import compute_alpha_factors, fit_zscore_scaler, normalize_features_zscore
from src.models.trainer import purged_date_splits
from src.models.lstm.features import generate_lstm_features, create_sequences
from src.models.lstm.threshold import create_pit_target
from src.strategies.momentum_strategy import MomentumStrategy
from src.strategies.registry import register_strategy, list_strategies, get_strategy
from src.strategies.base import BaseStrategy
from src.backtesting.backtester import Backtester, BacktestConfig, create_cross_sectional_signal_generator
from src.data.validator import DataValidator
from src.utils.config import load_config, load_momentum_config


def _make_ohlcv(n=350, seed=42, start="2023-01-02", drift=0.0005):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n)
    rets = rng.normal(drift, 0.015, size=n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_px = close * (1.0 + rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.0, 0.005, size=n)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.0, 0.005, size=n)))
    vol = rng.integers(500_000, 5_000_000, size=n).astype(float)
    return pd.DataFrame(
        {"Open": open_px, "High": high, "Low": low, "Close": close, "Adj Close": close, "Volume": vol},
        index=dates,
    )


# ==================== GATE A: ACCOUNTING & RISK INVARIANTS ====================

def test_portfolio_value_rows_do_not_wipe_cash(tmp_path, monkeypatch):
    """Appending PORTFOLIO,VALUE (even legacy cash_balance=0.0) must never zero out cash."""
    monkeypatch.chdir(tmp_path)
    pf = Portfolio(portfolio_id="test_cash", start_cash=10000.0)
    assert pf.record_trade("AAPL", "BUY", 100.0, 20, strategy="ml", trade_date="2026-01-02")
    assert np.isclose(pf.get_last_balance(), 8000.0)

    # Simulate legacy snapshot row with cash_balance=0.0
    legacy_row = pd.DataFrame([{
        "date": "2026-01-02", "ticker": "PORTFOLIO", "action": "VALUE",
        "price": 1.0, "shares": 0, "amount": 0.0, "cash_balance": 0.0,
        "total_value": 10000.0, "strategy": "ml", "momentum_score": ""
    }])
    pf.ledger = pd.concat([pf.ledger, legacy_row], ignore_index=True)
    pf.ledger.to_csv(pf.ledger_file, index=False)

    reloaded = Portfolio(portfolio_id="test_cash", start_cash=10000.0)
    assert np.isclose(reloaded.get_last_balance(), 8000.0)
    assert reloaded.get_holdings() == {"AAPL": 20}

    # New append_portfolio_value_to_ledger must write real cash balance (8000.0), not 0.0
    assert append_portfolio_value_to_ledger(reloaded.ledger_file, 10200.0, "2026-01-03", "ml")
    df = pd.read_csv(reloaded.ledger_file)
    val_row = df[(df["date"] == "2026-01-03") & (df["action"] == "VALUE")].iloc[0]
    assert np.isclose(val_row["cash_balance"], 8000.0)


def test_fifo_entry_prices_reset_across_round_trips(tmp_path, monkeypatch):
    """Closing a position and re-entering at a new price must use ONLY the new open lot cost."""
    monkeypatch.chdir(tmp_path)
    pf = Portfolio(portfolio_id="test_fifo", start_cash=10000.0)
    assert pf.record_trade("NVDA", "BUY", 100.0, 10, strategy="momentum", trade_date="2026-01-02")
    assert pf.record_trade("NVDA", "SELL", 150.0, 10, strategy="momentum", trade_date="2026-02-02")
    assert pf.get_holdings() == {}
    assert pf.get_entry_prices() == {}

    # Re-enter at $200
    assert pf.record_trade("NVDA", "BUY", 200.0, 5, strategy="momentum", trade_date="2026-03-02")
    assert np.isclose(pf.get_entry_prices()["NVDA"], 200.0)

    # Partial FIFO sell: buy 5 more at $220, sell 5 (consumes $200 lot), remaining 5 cost $220
    assert pf.record_trade("NVDA", "BUY", 220.0, 5, strategy="momentum", trade_date="2026-03-03")
    assert pf.record_trade("NVDA", "SELL", 230.0, 5, strategy="momentum", trade_date="2026-03-04")
    assert pf.get_holdings()["NVDA"] == 5
    assert np.isclose(pf.get_entry_prices()["NVDA"], 220.0)


def test_drawdown_peak_persists_from_ledger(tmp_path, monkeypatch):
    """DrawdownController seeded from Portfolio.get_peak_portfolio_value remembers historical highs."""
    monkeypatch.chdir(tmp_path)
    pf = Portfolio(portfolio_id="test_dd", start_cash=10000.0)
    append_portfolio_value_to_ledger(pf.ledger_file, 20000.0, "2026-06-18", "momentum")
    append_portfolio_value_to_ledger(pf.ledger_file, 14000.0, "2026-12-11", "momentum")

    reloaded = Portfolio(portfolio_id="test_dd", start_cash=10000.0)
    dd = DrawdownController(warning_threshold=0.15, halt_threshold=0.20, liquidate_threshold=0.25)
    dd.update(reloaded.get_peak_portfolio_value())
    dd.update(14000.0)

    assert np.isclose(dd.peak_value, 20000.0)
    assert np.isclose(dd.current_drawdown, 0.30)
    assert dd.should_liquidate() is True
    assert dd.get_position_multiplier() == 0.0


def test_risk_manager_blocks_pyramiding_and_maps_sp500_sectors():
    """RiskManager must include existing holdings in max_position_pct and map full S&P 500 sectors."""
    rm = RiskManager(RiskLimits(max_position_pct=0.15, max_sector_pct=0.30, min_cash_buffer=200.0))
    # Ticker outside legacy 34-ticker list must not collapse into 'Other'
    assert rm.sector_map.get("LRCX") == "Technology"
    assert rm.sector_map.get("NEM") == "Materials"

    # Existing AAPL holding is already $1,400 (14% of $10,000); buying $500 more -> 19% > 15%
    is_valid, reason = rm.validate_trade(
        ticker="AAPL", action="BUY", shares=5, price=100.0,
        current_holdings={"AAPL": 14}, current_prices={"AAPL": 100.0},
        cash_balance=5000.0, portfolio_value=10000.0,
    )
    assert not is_valid
    assert "Position too large" in reason

    # Zero portfolio_value must fail gracefully without ZeroDivisionError
    ok, _ = rm.validate_trade("AAPL", "BUY", 1, 100.0, {}, {}, 1000.0, 0.0)
    assert not ok


def test_portfolio_comparison_excludes_value_rows_from_trade_count(tmp_path, monkeypatch):
    """PortfolioComparison must not count PORTFOLIO,VALUE rows as trades."""
    monkeypatch.chdir(tmp_path)
    pf = Portfolio(portfolio_id="comp_test", start_cash=10000.0)
    pf.record_trade("AAPL", "BUY", 100.0, 10, strategy="momentum", trade_date="2026-01-02")
    append_portfolio_value_to_ledger(pf.ledger_file, 10100.0, "2026-01-02", "momentum")
    append_portfolio_value_to_ledger(pf.ledger_file, 10500.0, "2026-01-05", "momentum")

    comp = PortfolioComparison()
    m = comp.calculate_metrics("comp_test")
    assert m is not None
    assert m.num_trades == 1
    assert np.isclose(m.current_value, 10500.0)
    assert np.isclose(m.total_return, 0.05)


# ==================== GATE B: ZERO-LEAKAGE & SPLIT INVARIANTS ====================

def test_prefix_invariance_indicators_lstm_behavioral():
    """Features at date t computed on data[:t+1] must equal features at date t on full data[:T]."""
    df = _make_ohlcv(n=320, seed=7)
    cutoff = 260

    full_ind = generate_features(df, include_target=False)
    part_ind = generate_features(df.iloc[:cutoff], include_target=False)
    common_dt = part_ind.index[-1]
    assert np.allclose(full_ind.loc[common_dt].values, part_ind.loc[common_dt].values, atol=1e-10, rtol=1e-10)

    full_lstm = generate_lstm_features(df)
    part_lstm = generate_lstm_features(df.iloc[:cutoff])
    common_dt_l = part_lstm.index[-1]
    assert np.allclose(full_lstm.loc[common_dt_l].values, part_lstm.loc[common_dt_l].values, atol=1e-10, rtol=1e-10)

    full_beh = compute_alpha_factors(df).dropna()
    part_beh = compute_alpha_factors(df.iloc[:cutoff]).dropna()
    common_dt_b = part_beh.index[-1]
    assert np.allclose(full_beh.loc[common_dt_b].values, part_beh.loc[common_dt_b].values, atol=1e-10, rtol=1e-10)


def test_purged_date_splits_strict_chronology_and_gap():
    """Multi-ticker panel splits must never share a date across train/test and must obey purge+embargo gap."""
    dates = pd.bdate_range("2022-01-03", periods=200)
    # 5 tickers per date (panel data)
    panel_dates = np.repeat(dates.values, 5)
    splits = purged_date_splits(panel_dates, n_splits=4, purge_days=5, embargo_days=2)
    assert len(splits) == 4

    unique_dates = list(dates.values)
    for train_idx, test_idx in splits:
        max_train = panel_dates[train_idx].max()
        min_test = panel_dates[test_idx].min()
        assert max_train < min_test
        pos_train = unique_dates.index(max_train)
        pos_test = unique_dates.index(min_test)
        assert (pos_test - pos_train) > 7  # strictly more than purge+embargo gap


def test_lstm_target_preserves_nans_and_sequence_alignment():
    """create_pit_target must keep tail/warmup NaNs and create_sequences must align end bar to its own target."""
    df = _make_ohlcv(n=200, seed=11)
    target = create_pit_target(df, horizon=1, sigma_multiplier=2.0, lookback=60)
    # Last row has unknown forward return -> MUST be NaN (not coerced to 0)
    assert pd.isna(target.iloc[-1])
    # Warmup rows must be NaN
    assert pd.isna(target.iloc[0])

    feats = generate_lstm_features(df)
    X, y, seq_dates = create_sequences(feats, target, sequence_length=60, step_size=1, return_dates=True)
    assert len(X) == len(y) == len(seq_dates) > 0
    # Verify exact timestamp alignment: seq_dates[0] maps to target.loc[seq_dates[0]]
    for k in [0, len(y) // 2, len(y) - 1]:
        assert y[k] == target.loc[seq_dates[k]]


def test_cross_sectional_backtest_order_independence_and_t1_stoploss():
    """Cross-sectional signal generator must be ticker-order independent and stop-loss must fill at T+1 Open."""
    class DummyPred:
        def predict(self, df):
            return float(df["Close"].iloc[-1] / df["Close"].iloc[-5] - 1.0)

    data_a = {f"T{i}": _make_ohlcv(n=120, seed=100 + i, drift=0.001 * (i - 5)) for i in range(10)}
    data_b = dict(reversed(list(data_a.items())))

    gen = create_cross_sectional_signal_generator(DummyPred(), buy_pct=0.2, sell_pct=0.2)
    out_a = gen.generate_batch(data_a, {})
    out_b = gen.generate_batch(data_b, {})
    assert out_a == out_b

    # Stop-loss execution timing: trigger at Close[t], fill at Open[t+1]
    dates = pd.bdate_range("2024-01-02", periods=65)
    close = np.full(65, 100.0)
    open_px = np.full(65, 100.0)
    # Buy triggered on day 51 -> fills day 52 open ($100)
    # Day 55 Close drops to $80 (-20% <= -15% stop); day 56 Open is $78
    close[55] = 80.0
    open_px[56] = 78.0
    close[56:] = 78.0
    open_px[57:] = 78.0
    df = pd.DataFrame(
        {"Open": open_px, "High": np.maximum(open_px, close), "Low": np.minimum(open_px, close), "Close": close, "Volume": 1_000_000.0},
        index=dates,
    )

    def buy_once(ticker, df_to_date, state):
        if len(df_to_date) == 52 and not state["holdings"]:
            return ("BUY", 0.05)
        return ("HOLD", 0.0)

    bt = Backtester(BacktestConfig(
        start_date="2024-01-02", end_date="2024-05-01",
        initial_cash=10000.0, use_risk_manager=False, use_stop_loss=True, stop_loss_pct=0.15,
        use_drawdown_control=True, drawdown_halt=0.10, rebalance_frequency="daily"
    ))
    metrics, trades_df, _ = bt.run({"CRASH": df}, buy_once)
    sells = trades_df[trades_df["action"] == "SELL"]
    assert len(sells) == 1
    assert pd.Timestamp(sells.iloc[0]["date"]) == dates[56]  # T+1, NOT dates[55]
    assert np.isclose(float(sells.iloc[0]["price"]), 78.0)


# ==================== GATE C: CONFIG, STRATEGY & VALIDATOR CONTRACTS ====================

def test_config_env_override_and_momentum_config(tmp_path, monkeypatch):
    cfg_file = tmp_path / "settings.yaml"
    cfg_file.write_text("model:\n  retrain_daily: true\nportfolio:\n  initial_cash: 10000\n")
    monkeypatch.setenv("PAPER_TRADER_CONFIG", str(cfg_file))
    monkeypatch.setenv("PAPER_TRADER_DISABLE_RETRAIN", "true")
    cfg = load_config()
    assert cfg["model"]["retrain_daily"] is False

    mom_cfg = load_momentum_config()
    assert mom_cfg.get("strategy", {}).get("n_stocks") == 10


def test_momentum_nan_guard_and_monthly_rebalance():
    strat = MomentumStrategy()
    df_nan = _make_ohlcv(n=300, seed=1)
    df_nan.iloc[-21, df_nan.columns.get_loc("Adj Close")] = np.nan
    assert strat.calculate_momentum(df_nan) is None

    assert strat.should_rebalance("2026-02-02", "2026-01-05") is True
    assert strat.should_rebalance("2026-02-03", "2026-02-02") is False


def test_registry_persists_runtime_registration():
    class DummyStrat(BaseStrategy):
        def get_name(self): return "dummy_test"
        def rank_universe(self, d): return {}
        def generate_signals(self, d, top_pct=0.1, bottom_pct=0.1): return {}
        def needs_training(self): return False

    register_strategy("dummy_test", DummyStrat)
    assert "dummy_test" in list_strategies()
    assert isinstance(get_strategy("dummy_test"), DummyStrat)


def test_validator_rejects_empty_post_2010():
    df_old = _make_ohlcv(n=100, start="2005-01-03")
    res = DataValidator(backtest_mode=True).validate_dataframe(df_old, "OLD")
    assert res.is_valid is False


# ==================== POST-FIX ADVERSARIAL REGRESSION TESTS ====================

def test_macro_merge_causal_publication_lag_and_unnamed_index():
    """FRED macro merge must lag observations by 1 business day and handle unnamed indices."""
    from src.data.macro import merge_macro_features

    dates = pd.bdate_range("2025-01-02", periods=5)
    stock = pd.DataFrame({"Close": [100, 101, 102, 103, 104]}, index=dates)
    stock.index.name = None  # Unnamed index must not raise KeyError
    macro = pd.DataFrame({"VIX": [15.0, 20.0, 35.0, 18.0, 16.0]}, index=dates)
    macro.index.name = None

    merged = merge_macro_features(stock, macro, publication_lag_bdays=1)
    # Day 0 has no prior lagged macro print -> NaN; Day 1 sees Day 0's print (15.0), NOT Day 1's (20.0)
    assert pd.isna(merged["VIX"].iloc[0])
    assert np.isclose(merged["VIX"].iloc[1], 15.0)
    assert np.isclose(merged["VIX"].iloc[2], 20.0)


def test_factor_features_blocks_historical_live_info_leakage():
    """calculate_factor_scores must block live yf.Ticker.info when called for past dates."""
    from src.features.factor_features import calculate_factor_scores

    df = _make_ohlcv(n=300, seed=5)
    with pytest.raises(ValueError, match="Point-in-time leakage guard"):
        calculate_factor_scores({"AAPL": df}, as_of_date="2023-06-01", allow_live_info=False)


def test_momentum_skip_days_zero_uses_latest_bar_and_last_buy_rebalance(tmp_path, monkeypatch):
    """skip_days=0 must use latest close (iloc[-1]), and stop-loss SELL must not block monthly rebalance."""
    df = _make_ohlcv(n=300, seed=9)
    strat = MomentumStrategy(lookback_days=252, skip_days=0, n_stocks=10)
    expected = float(df["Adj Close"].iloc[-1] / df["Adj Close"].iloc[-252] - 1.0)
    assert np.isclose(strat.calculate_momentum(df), expected)

    monkeypatch.chdir(tmp_path)
    pf = Portfolio(portfolio_id="mom_rebal", start_cash=10000.0)
    pf.record_trade("AAPL", "BUY", 100.0, 10, strategy="momentum", trade_date="2026-01-02")
    # Daily stop-loss SELL on Feb 1 before rebalance
    pf.record_trade("AAPL", "SELL", 80.0, 10, strategy="momentum", trade_date="2026-02-01")
    # Last BUY was still Jan -> Feb 1 monthly rebalance MUST still be allowed
    assert strat.should_rebalance("2026-02-01", pf.get_last_buy_date()) is True


def test_backtester_without_benchmark_returns_real_metrics():
    """Backtester.run with benchmark_data=None must compute non-zero strategy return metrics."""
    df = _make_ohlcv(n=80, seed=19, start="2024-01-02", drift=0.005)
    def always_buy(ticker, df_to_date, state):
        if not state["holdings"]:
            return ("BUY", 0.05)
        return ("HOLD", 0.0)

    bt = Backtester(BacktestConfig(
        start_date="2024-01-02", end_date="2024-06-01",
        initial_cash=10000.0, use_risk_manager=False, rebalance_frequency="daily"
    ))
    metrics, trades_df, equity = bt.run({"UP": df}, always_buy, benchmark_data=None)
    assert len(trades_df) >= 1
    assert metrics.total_return != 0.0

