"""
Adaptive Conformal Inference (ACI) for Multiplicative Volatility Intervals
and Rolling 60-Day Coverage Drift Monitoring.

Implements Gibbs & Candes (2021) online quantile adaptation with strict
h-trading-day delayed feedback so no future label is ever revealed early.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

MIN_VOL = 0.03
MAX_VOL = 3.00


class AdaptiveConformalVol:
    """
    Multiplicative log-volatility Adaptive Conformal Inference (ACI) wrapper.

    Given a point forecast sigma_hat_t, outputs a strictly positive 1 - alpha
    confidence band:
        [sigma_hat_t * exp(-q_t),  sigma_hat_t * exp(+q_t)]
    where q_t is the (1 - alpha_t) empirical quantile of the rolling buffer of
    matured log-volatility absolute residuals |log(y) - log(y_hat)|.
    """

    def __init__(
        self,
        target_alpha: float = 0.10,
        gamma: float = 0.02,
        horizon: int = 21,
        window: int = 252,
        default_log_radius: float = 0.35,
    ) -> None:
        self.target_alpha = float(target_alpha)
        self.alpha_t = float(target_alpha)
        self.gamma = float(gamma)
        self.horizon = int(horizon)
        self.window = int(window)
        self.default_log_radius = float(default_log_radius)
        self.residuals: Deque[float] = deque(maxlen=self.window)

    def current_quantile(self) -> float:
        """Compute current conformal radius q_t in log-volatility space."""
        if len(self.residuals) < 10:
            return self.default_log_radius
        q_level = float(np.clip(1.0 - self.alpha_t, 0.01, 0.995))
        arr = np.fromiter(self.residuals, dtype=float)
        # Finite-sample conformal quantile ceiling
        n = len(arr)
        level = min(1.0, math_ceil_ratio(q_level, n))
        return float(np.quantile(arr, level))

    def predict_interval(self, pred_vol: float) -> Tuple[float, float]:
        """Return strictly positive multiplicative (lower, upper) volatility band."""
        pv = float(np.clip(pred_vol, MIN_VOL, MAX_VOL))
        q = self.current_quantile()
        lo = float(np.clip(pv * np.exp(-q), MIN_VOL, MAX_VOL))
        hi = float(np.clip(pv * np.exp(q), MIN_VOL, MAX_VOL))
        return lo, hi

    def update_from_matured(
        self,
        realized_vol: float,
        pred_vol: float,
        interval_lo: float,
        interval_hi: float,
    ) -> bool:
        """
        Update alpha_t and residual buffer using ONE matured observation.

        Returns True if realized_vol fell inside [interval_lo, interval_hi].
        """
        yt = float(np.clip(realized_vol, MIN_VOL, MAX_VOL))
        yp = float(np.clip(pred_vol, MIN_VOL, MAX_VOL))
        covered = bool(interval_lo <= yt <= interval_hi)
        err = 0.0 if covered else 1.0
        self.alpha_t = float(np.clip(self.alpha_t + self.gamma * (self.target_alpha - err), 0.005, 0.50))
        self.residuals.append(abs(float(np.log(yt) - np.log(yp))))
        return covered

    def evaluate_series(
        self,
        y_true_vol: Sequence[float],
        y_pred_vol: Sequence[float],
        dates: Optional[Sequence[Any]] = None,
    ) -> Dict[str, Any]:
        """
        Run a strictly causal chronological ACI pass with exact h-day delayed feedback.

        At step i:
          1. If i >= horizon, mature observation (i - horizon) and update alpha_t + residuals.
          2. Emit interval for step i using ONLY matured history up to (i - horizon).
        """
        yt = np.asarray(y_true_vol, dtype=float)
        yp = np.asarray(y_pred_vol, dtype=float)
        n = len(yt)
        if len(yp) != n:
            raise ValueError("y_true_vol and y_pred_vol must have equal length.")

        lo_arr = np.zeros(n, dtype=float)
        hi_arr = np.zeros(n, dtype=float)
        covered_arr = np.zeros(n, dtype=bool)
        alpha_trace = np.zeros(n, dtype=float)

        for i in range(n):
            # Step 1: Mature the observation issued h trading days ago
            if i >= self.horizon:
                m_idx = i - self.horizon
                if np.isfinite(yt[m_idx]) and np.isfinite(yp[m_idx]):
                    self.update_from_matured(
                        realized_vol=yt[m_idx],
                        pred_vol=yp[m_idx],
                        interval_lo=lo_arr[m_idx],
                        interval_hi=hi_arr[m_idx],
                    )

            # Step 2: Issue interval for day i strictly from matured state
            alpha_trace[i] = self.alpha_t
            lo, hi = self.predict_interval(yp[i])
            lo_arr[i] = lo
            hi_arr[i] = hi
            covered_arr[i] = bool(lo <= yt[i] <= hi)

        # Evaluate coverage after warmup of at least horizon + 20 observations
        eval_start = min(n, self.horizon + 20)
        if eval_start < n:
            eval_cov = float(np.mean(covered_arr[eval_start:]))
            avg_width = float(np.mean(hi_arr[eval_start:] - lo_arr[eval_start:]))
        else:
            eval_cov = float(np.mean(covered_arr)) if n > 0 else float("nan")
            avg_width = float(np.mean(hi_arr - lo_arr)) if n > 0 else float("nan")

        monitor = CoverageDriftMonitor(target_coverage=1.0 - self.target_alpha)
        rolling_cov = monitor.evaluate_history(covered_arr)

        return {
            "lower": lo_arr,
            "upper": hi_arr,
            "covered": covered_arr,
            "alpha_trace": alpha_trace,
            "coverage": eval_cov,
            "avg_width": avg_width,
            "rolling_60d_coverage": rolling_cov,
            "drift_summary": monitor.summary(
                last_date=str(dates[-1])[:10] if dates is not None and len(dates) > 0 else None
            ),
        }


def math_ceil_ratio(q_level: float, n: int) -> float:
    return float(np.ceil((n + 1) * q_level) / max(n, 1))


class CoverageDriftMonitor:
    """
    Rolling 60-day matured conformal coverage monitor for regime-shift alerts.

    Replaces raw macro PSI (which triggered 100% false alarms in calm years during
    Phase 3 empirical testing) with direct outcome-calibrated coverage monitoring.
    """

    def __init__(
        self,
        window: int = 60,
        target_coverage: float = 0.90,
        alert_threshold: float = 0.82,
    ) -> None:
        self.window = int(window)
        self.target_coverage = float(target_coverage)
        self.alert_threshold = float(alert_threshold)
        self._history: List[int] = []

    def record(self, covered: bool) -> None:
        self._history.append(1 if covered else 0)

    def evaluate_history(self, covered_flags: Sequence[bool]) -> np.ndarray:
        self._history = [1 if bool(c) else 0 for c in covered_flags]
        n = len(self._history)
        arr = np.asarray(self._history, dtype=float)
        rolling = np.full(n, np.nan, dtype=float)
        if n == 0:
            return rolling
        csum = np.cumsum(arr)
        for i in range(n):
            if i + 1 >= self.window:
                prev = csum[i - self.window] if i >= self.window else 0.0
                rolling[i] = (csum[i] - prev) / self.window
        return rolling

    @property
    def rolling_coverage(self) -> Optional[float]:
        if len(self._history) < self.window:
            return float(np.mean(self._history)) if self._history else None
        return float(np.mean(self._history[-self.window :]))

    @property
    def full_coverage(self) -> Optional[float]:
        if not self._history:
            return None
        return float(np.mean(self._history))

    @property
    def status(self) -> str:
        rc = self.rolling_coverage
        if rc is None or len(self._history) < self.window:
            return "WARMING_UP"
        if rc < self.alert_threshold:
            return "REGIME_SHIFT_ALERT"
        return "HEALTHY"

    def summary(self, last_date: Optional[str] = None) -> Dict[str, Any]:
        return {
            "status": self.status,
            "rolling_60d_coverage": round(self.rolling_coverage, 4) if self.rolling_coverage is not None else None,
            "full_oos_coverage": round(self.full_coverage, 4) if self.full_coverage is not None else None,
            "target_coverage": self.target_coverage,
            "alert_threshold": self.alert_threshold,
            "window_days": self.window,
            "n_matured": len(self._history),
            "last_date": last_date,
        }
