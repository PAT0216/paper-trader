"""
Causal Volatility Forecasting and Adaptive Conformal Risk Engine.

Provides:
- VolatilityRiskModel: Regularized Ridge HAR-X log-volatility forecaster with
  econometric Log-HAR fallback, Patton QLIKE evaluation, Newey-West HAC
  Diebold-Mariano significance testing, and Isotonic volatility-spike calibration.
- AdaptiveConformalVol: Multiplicative log-volatility Adaptive Conformal Inference
  (Gibbs & Candes, 2021) with strict h-day delayed feedback.
- CoverageDriftMonitor: Rolling 60-day conformal coverage monitor for regime-shift
  detection without raw-macro false alarms.
"""

from src.forecasting.volatility_model import (
    ALL_FEATURES,
    HAR_FEATURES,
    VolatilityRiskModel,
    build_volatility_features,
    build_volatility_target,
    diebold_mariano_test,
    fetch_fred_macro,
    qlike_loss,
    qlike_pointwise,
    r2_log_vol,
)
from src.forecasting.conformal import (
    AdaptiveConformalVol,
    CoverageDriftMonitor,
)

__all__ = [
    "ALL_FEATURES",
    "HAR_FEATURES",
    "VolatilityRiskModel",
    "build_volatility_features",
    "build_volatility_target",
    "diebold_mariano_test",
    "fetch_fred_macro",
    "qlike_loss",
    "qlike_pointwise",
    "r2_log_vol",
    "AdaptiveConformalVol",
    "CoverageDriftMonitor",
]
