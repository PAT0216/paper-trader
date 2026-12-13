"""
Tests for Causal Volatility Forecasting, Adaptive Conformal Risk Intervals,
Champion/Challenger CT Promotion Gate, and RiskManager forecast hook.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.forecasting.conformal import AdaptiveConformalVol, CoverageDriftMonitor
from src.forecasting.volatility_model import (
    ALL_FEATURES,
    VolatilityRiskModel,
    build_volatility_features,
    build_volatility_target,
    diebold_mariano_test,
    qlike_loss,
    qlike_pointwise,
    r2_log_vol,
)
from src.models.promotion_gate import ModelPromotionGate
from src.trading.risk_manager import RiskLimits, RiskManager


def _make_synthetic_ohlcv(n_days: int = 750, seed: int = 42, vol_regime_shift: bool = False) -> pd.DataFrame:
    """Generate realistic GARCH-like synthetic OHLCV bars."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Persistent volatility process
    sigma = np.zeros(n_days)
    sigma[0] = 0.012
    rets = np.zeros(n_days)
    for t in range(1, n_days):
        base = 0.028 if (vol_regime_shift and t > int(n_days * 0.72)) else 0.012
        sigma[t] = np.clip(0.85 * sigma[t - 1] + 0.15 * base + 0.08 * abs(rets[t - 1]), 0.004, 0.08)
        rets[t] = rng.normal(0.0003, sigma[t])

    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = close * np.exp(rng.normal(0.0, 0.003, size=n_days))
    intraday = np.abs(rng.normal(0.0, sigma * 0.8, size=n_days)) + 0.002
    high = np.maximum(open_, close) * (1.0 + intraday)
    low = np.minimum(open_, close) * np.clip(1.0 - intraday, 0.5, 1.0)
    vol = rng.integers(500_000, 5_000_000, size=n_days).astype(float)

    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )


def _make_synthetic_macro(dates: pd.DatetimeIndex, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(dates)
    vix = np.clip(18.0 + np.cumsum(rng.normal(0.0, 0.35, size=n)), 10.0, 55.0)
    baa = np.clip(2.0 + np.cumsum(rng.normal(0.0, 0.02, size=n)), 0.8, 5.0)
    t10y2y = np.clip(0.5 + np.cumsum(rng.normal(0.0, 0.02, size=n)), -1.0, 2.5)
    df = pd.DataFrame({"VIXCLS": vix, "BAA10Y": baa, "T10Y2Y": t10y2y}, index=dates)
    # Match production +1 trading day publication lag on BAA10Y
    df["BAA10Y"] = df["BAA10Y"].shift(1)
    return df


def test_feature_builder_prefix_invariance_zero_leakage():
    """Appending future bars must not alter historical feature rows by > 1e-11."""
    full_df = _make_synthetic_ohlcv(n_days=400, seed=101)
    full_macro = _make_synthetic_macro(full_df.index, seed=11)

    cutoff = 260
    f_prefix = build_volatility_features(full_df.iloc[:cutoff], macro_df=full_macro.iloc[:cutoff])
    f_full = build_volatility_features(full_df, macro_df=full_macro).iloc[:cutoff]

    valid = f_prefix.notna().all(axis=1)
    assert valid.sum() > 150
    max_diff = float(np.max(np.abs(f_prefix.loc[valid].to_numpy() - f_full.loc[valid].to_numpy())))
    assert max_diff < 1e-11, f"Prefix invariance violated: max_diff={max_diff}"


def test_qlike_and_diebold_mariano_properties():
    """QLIKE is 0 on exact forecast, strictly positive otherwise; DM detects better forecast."""
    rng = np.random.default_rng(123)
    y_true = rng.uniform(0.10, 0.45, size=250)
    assert qlike_loss(y_true, y_true) == pytest.approx(0.0, abs=1e-12)

    good_pred = y_true * np.exp(rng.normal(0.0, 0.05, size=250))
    bad_pred = y_true * np.exp(rng.normal(0.0, 0.35, size=250))

    q_good = qlike_loss(y_true, good_pred)
    q_bad = qlike_loss(y_true, bad_pred)
    assert 0.0 < q_good < q_bad
    assert r2_log_vol(y_true, good_pred) > r2_log_vol(y_true, bad_pred)

    dm = diebold_mariano_test(
        qlike_pointwise(y_true, bad_pred),
        qlike_pointwise(y_true, good_pred),
        h=21,
    )
    assert dm["dm_stat"] > 2.5
    assert dm["p_value"] < 0.01


def test_volatility_model_fit_predict_calibrate_and_roundtrip(tmp_path):
    """VolatilityRiskModel outputs positive forecasts, calibrated probs, and persists cleanly."""
    df = _make_synthetic_ohlcv(n_days=600, seed=42)
    macro = _make_synthetic_macro(df.index, seed=42)
    feats = build_volatility_features(df, macro_df=macro)
    target = build_volatility_target(df, horizon=21)
    valid = feats.notna().all(axis=1) & target.notna()

    X_train = feats.loc[valid].iloc[:320]
    y_train = target.loc[valid].iloc[:320].to_numpy()
    X_test = feats.loc[valid].iloc[341:]
    y_test = target.loc[valid].iloc[341:].to_numpy()

    model = VolatilityRiskModel(model_type="ridge_har_x", alpha=25.0)
    model.fit(X_train, y_train)

    preds = model.predict_volatility(X_test)
    probs = model.predict_spike_probability(X_test)

    assert len(preds) == len(X_test)
    assert np.all(np.isfinite(preds)) and np.all(preds > 0.0)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
    assert qlike_loss(y_test, preds) < 0.50

    latest_vol = model.predict_latest_volatility(df, macro_df=macro)
    assert latest_vol is not None and 0.03 <= latest_vol <= 3.0

    # Save / Load roundtrip
    artifact = str(tmp_path / "vol_risk_model.joblib")
    model.save(artifact)
    loaded = VolatilityRiskModel.load(artifact)
    preds_loaded = loaded.predict_volatility(X_test)
    assert np.allclose(preds, preds_loaded, atol=1e-12)


def test_adaptive_conformal_delayed_feedback_and_drift_monitor():
    """Delayed h=21 ACI maintains near-nominal 90% coverage and detects sustained miscoverage."""
    rng = np.random.default_rng(77)
    n = 500
    y_pred = rng.uniform(0.14, 0.28, size=n)
    y_true = y_pred * np.exp(rng.normal(0.0, 0.18, size=n))
    dates = pd.bdate_range("2023-01-02", periods=n)

    aci = AdaptiveConformalVol(target_alpha=0.10, gamma=0.02, horizon=21, window=252)
    res = aci.evaluate_series(y_true, y_pred, dates=dates)

    assert np.all(res["lower"] > 0.0)
    assert np.all(res["lower"] <= res["upper"])
    assert 0.80 <= res["coverage"] <= 0.97

    # Drift monitor flags sustained miscoverage cleanly
    mon = CoverageDriftMonitor(window=60, target_coverage=0.90, alert_threshold=0.82)
    mon.evaluate_history([True] * 80)
    assert mon.status == "HEALTHY"
    mon.evaluate_history([True] * 20 + [False] * 40)
    assert mon.status == "REGIME_SHIFT_ALERT"
    assert mon.rolling_coverage == pytest.approx(20.0 / 60.0)


class _BadChallenger(VolatilityRiskModel):
    """Stub degraded challenger that outputs wildly wrong volatility to test gate rejection/fallback."""

    def __init__(self, constant_vol: float = 1.80) -> None:
        super().__init__(model_type="ridge_har_x")
        self.constant_vol = constant_vol
        self.is_fitted = True

    def predict_volatility(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.constant_vol, dtype=float)


def test_promotion_gate_seed_reject_promote_and_fallback(tmp_path):
    """ModelPromotionGate promotes better models, rejects worse ones, and falls back to Log-HAR."""
    frames = []
    for i, seed in enumerate((10, 20, 30)):
        df = _make_synthetic_ohlcv(n_days=500, seed=seed)
        feats = build_volatility_features(df)
        target = build_volatility_target(df, horizon=21)
        joined = feats.copy()
        joined["fwd_vol_21d"] = target
        joined["date"] = joined.index
        joined["ticker"] = f"SYN{i}"
        frames.append(joined.dropna().reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True)

    champ_path = str(tmp_path / "vol_risk_model.joblib")
    reg_path = str(tmp_path / "model_registry.json")
    gate = ModelPromotionGate(
        champion_path=champ_path,
        registry_path=reg_path,
        horizon=21,
        purge_days=21,
        val_days=80,
        fallback_degradation_pct=0.05,
    )

    # 1. Initial seed promotes clean Ridge HAR-X
    rec1 = gate.evaluate_and_promote(panel)
    assert rec1["decision"] in ("INITIAL_PROMOTE", "FALLBACK_LOG_HAR")
    assert os.path.exists(champ_path)
    assert os.path.exists(reg_path)

    # 2. Degraded challenger is strictly REJECTED (champion preserved)
    rec2 = gate.evaluate_and_promote(panel, challenger_model=_BadChallenger(constant_vol=1.90))
    assert rec2["decision"] == "REJECTED"
    assert rec2["challenger_qlike"] > rec2["champion_qlike"]

    # 3. If both champion and challenger are badly degraded vs Log-HAR, fallback triggers
    _BadChallenger(constant_vol=1.90).save(champ_path)
    rec3 = gate.evaluate_and_promote(panel, challenger_model=_BadChallenger(constant_vol=1.80))
    assert rec3["decision"] == "FALLBACK_LOG_HAR"
    assert rec3["active_model_type"] == "log_har"

    with open(reg_path, "r") as f:
        reg = json.load(f)
    assert len(reg["history"]) == 3
    assert reg["active_champion"]["model_type"] == "log_har"


def test_risk_manager_predicted_volatility_hook_backwards_compatible():
    """RiskManager uses predicted_volatility when provided and falls back cleanly when omitted."""
    df = _make_synthetic_ohlcv(n_days=120, seed=99)
    rm = RiskManager(risk_limits=RiskLimits(max_position_pct=0.15, max_sector_pct=0.40))

    # Backwards-compatible call without predicted_volatility
    shares_default, reason_default = rm.calculate_position_size(
        ticker="AAPL",
        current_price=100.0,
        available_cash=50000.0,
        portfolio_value=100000.0,
        historical_data=df,
        current_holdings={},
        current_prices={"AAPL": 100.0},
    )
    assert shares_default > 0
    assert "trailing" in reason_default

    # High forecasted volatility must strictly reduce position size vs low forecasted volatility
    shares_high_vol, reason_high = rm.calculate_position_size(
        ticker="AAPL",
        current_price=100.0,
        available_cash=50000.0,
        portfolio_value=100000.0,
        historical_data=df,
        current_holdings={},
        current_prices={"AAPL": 100.0},
        predicted_volatility=0.50,
    )
    shares_low_vol, reason_low = rm.calculate_position_size(
        ticker="AAPL",
        current_price=100.0,
        available_cash=50000.0,
        portfolio_value=100000.0,
        historical_data=df,
        current_holdings={},
        current_prices={"AAPL": 100.0},
        predicted_volatility=0.15,
    )
    assert shares_high_vol < shares_low_vol
    assert "forecast" in reason_high and "forecast" in reason_low
