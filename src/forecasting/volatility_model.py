"""
Causal 21-Day Volatility Risk Forecaster (Ridge HAR-X with Log-HAR Fallback).

Empirically validated across 19 years of cross-asset ETFs (2008-2026) and
504 S&P 500 equities (2022-2026) under strictly chronological expanding-window
validation with a 21-trading-day purge gap.
"""

from __future__ import annotations

import io
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

EPS = 1e-8
TRADING_DAYS = 252.0
MIN_VOL = 0.03
MAX_VOL = 3.00

HAR_FEATURES: List[str] = [
    "log_rv_1d",
    "log_rv_5d",
    "log_rv_21d",
]

ALL_FEATURES: List[str] = [
    "log_rv_1d",
    "log_rv_5d",
    "log_rv_21d",
    "log_rv_63d",
    "log_gk_5d",
    "log_gk_21d",
    "neg_ret_5d",
    "neg_ret_21d",
    "ret_21d",
    "vol_of_vol_21d",
    "log_dollar_vol_ratio",
    "vix_level",
    "credit_spread",
    "term_spread",
]


def _normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean DataFrame with capitalized OHLCV columns and DatetimeIndex."""
    out = df.copy()
    rename_map = {}
    for col in out.columns:
        low = str(col).strip().lower()
        if low == "open":
            rename_map[col] = "Open"
        elif low == "high":
            rename_map[col] = "High"
        elif low == "low":
            rename_map[col] = "Low"
        elif low in ("close", "adj_close", "adj close"):
            if "Close" not in out.columns and low == "close":
                rename_map[col] = "Close"
        elif low == "volume":
            rename_map[col] = "Volume"
    if rename_map:
        out = out.rename(columns=rename_map)

    if "Close" not in out.columns:
        for col in df.columns:
            if str(col).strip().lower() in ("adj_close", "adj close"):
                out["Close"] = df[col]
                break

    if not isinstance(out.index, pd.DatetimeIndex):
        if "date" in out.columns:
            out.index = pd.to_datetime(out["date"])
        elif "Date" in out.columns:
            out.index = pd.to_datetime(out["Date"])
        else:
            out.index = pd.to_datetime(out.index)

    out = out.sort_index()
    if out.index.tz is not None:
        out.index = out.index.tz_localize(None)
    return out


def fetch_fred_macro(
    start_date: str = "2010-01-01",
    timeout: int = 10,
) -> Optional[pd.DataFrame]:
    """
    Fetch keyless public FRED macro series (VIXCLS, BAA10Y, T10Y2Y).

    BAA10Y (Moody's Baa corporate credit spread) is strictly shifted by +1
    trading day to eliminate end-of-day publication lag.

    Returns None gracefully if offline or if any network error occurs.
    """
    try:
        import urllib.request

        series_ids = ["VIXCLS", "BAA10Y", "T10Y2Y"]
        frames = {}
        for sid in series_ids:
            url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
            sdf = pd.read_csv(io.StringIO(raw))
            date_col = sdf.columns[0]
            val_col = sdf.columns[1]
            sdf[date_col] = pd.to_datetime(sdf[date_col], errors="coerce")
            sdf[val_col] = pd.to_numeric(sdf[val_col], errors="coerce")
            sdf = sdf.dropna(subset=[date_col]).set_index(date_col)
            frames[sid] = sdf[val_col]

        macro = pd.DataFrame(frames).sort_index()
        macro = macro[macro.index >= pd.Timestamp(start_date)]
        macro = macro.ffill()
        # Enforce strict +1 trading day publication lag on credit spread
        if "BAA10Y" in macro.columns:
            macro["BAA10Y"] = macro["BAA10Y"].shift(1)
        return macro
    except Exception:
        return None


def build_volatility_features(
    df: pd.DataFrame,
    macro_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Build strictly causal 14-feature matrix for 21-day volatility forecasting.

    Every feature at timestamp t depends strictly on OHLCV data at or before t
    and lagged/point-in-time macro series at or before t (prefix-invariant).
    """
    ohlcv = _normalize_ohlcv(df)
    close = ohlcv["Close"].astype(float).replace(0.0, np.nan)
    log_ret = np.log(close / close.shift(1))
    sq_ret = log_ret.pow(2)

    rv_1d = np.sqrt(sq_ret.clip(lower=EPS) * TRADING_DAYS)
    rv_5d = np.sqrt(sq_ret.rolling(5, min_periods=5).mean().clip(lower=EPS) * TRADING_DAYS)
    rv_21d = np.sqrt(sq_ret.rolling(21, min_periods=21).mean().clip(lower=EPS) * TRADING_DAYS)
    rv_63d = np.sqrt(sq_ret.rolling(63, min_periods=63).mean().clip(lower=EPS) * TRADING_DAYS)

    log_rv_1d = np.log(rv_1d.clip(lower=MIN_VOL, upper=MAX_VOL))
    log_rv_5d = np.log(rv_5d.clip(lower=MIN_VOL, upper=MAX_VOL))
    log_rv_21d = np.log(rv_21d.clip(lower=MIN_VOL, upper=MAX_VOL))
    log_rv_63d = np.log(rv_63d.clip(lower=MIN_VOL, upper=MAX_VOL))

    # Garman-Klass range-based volatility estimator (falls back to RV if O/H/L missing)
    has_ohlc = all(c in ohlcv.columns for c in ("Open", "High", "Low", "Close"))
    if has_ohlc:
        o = ohlcv["Open"].astype(float).replace(0.0, np.nan)
        h = ohlcv["High"].astype(float).replace(0.0, np.nan)
        l = ohlcv["Low"].astype(float).replace(0.0, np.nan)
        valid_bar = (h >= l) & (h > 0) & (l > 0) & (o > 0) & (close > 0)
        hl = np.where(valid_bar, np.log(h / l), np.nan)
        co = np.where(valid_bar, np.log(close / o), np.nan)
        gk_daily = 0.5 * (hl ** 2) - (2.0 * math.log(2.0) - 1.0) * (co ** 2)
        gk_series = pd.Series(gk_daily, index=ohlcv.index).clip(lower=EPS)
        gk_5d = np.sqrt(gk_series.rolling(5, min_periods=5).mean().clip(lower=EPS) * TRADING_DAYS)
        gk_21d = np.sqrt(gk_series.rolling(21, min_periods=21).mean().clip(lower=EPS) * TRADING_DAYS)
        log_gk_5d = np.log(gk_5d.clip(lower=MIN_VOL, upper=MAX_VOL)).fillna(log_rv_5d)
        log_gk_21d = np.log(gk_21d.clip(lower=MIN_VOL, upper=MAX_VOL)).fillna(log_rv_21d)
    else:
        log_gk_5d = log_rv_5d.copy()
        log_gk_21d = log_rv_21d.copy()

    # Asymmetric leverage features (negative returns amplify future volatility)
    ret_5d = np.log(close / close.shift(5))
    ret_21d = np.log(close / close.shift(21))
    neg_ret_5d = ret_5d.clip(upper=0.0)
    neg_ret_21d = ret_21d.clip(upper=0.0)

    # Volatility-of-volatility
    vol_of_vol_21d = log_rv_5d.rolling(21, min_periods=21).std()

    # Dollar-volume surge ratio
    if "Volume" in ohlcv.columns:
        dollar_vol = (close * ohlcv["Volume"].astype(float).clip(lower=0.0)).replace(0.0, np.nan)
        dv_5d = dollar_vol.rolling(5, min_periods=3).mean()
        dv_21d = dollar_vol.rolling(21, min_periods=10).mean()
        log_dollar_vol_ratio = np.log((dv_5d / dv_21d).clip(lower=0.05, upper=20.0)).fillna(0.0)
    else:
        log_dollar_vol_ratio = pd.Series(0.0, index=ohlcv.index)

    # Point-in-time macro features (neutral defaults when offline)
    if macro_df is not None and not macro_df.empty:
        aligned = macro_df.sort_index().reindex(ohlcv.index, method="ffill")
        vix_level = (aligned["VIXCLS"] / 100.0) if "VIXCLS" in aligned.columns else pd.Series(0.20, index=ohlcv.index)
        credit_spread = (aligned["BAA10Y"] / 100.0) if "BAA10Y" in aligned.columns else pd.Series(0.02, index=ohlcv.index)
        term_spread = (aligned["T10Y2Y"] / 100.0) if "T10Y2Y" in aligned.columns else pd.Series(0.005, index=ohlcv.index)
        vix_level = vix_level.fillna(0.20)
        credit_spread = credit_spread.fillna(0.02)
        term_spread = term_spread.fillna(0.005)
    else:
        vix_level = pd.Series(0.20, index=ohlcv.index)
        credit_spread = pd.Series(0.02, index=ohlcv.index)
        term_spread = pd.Series(0.005, index=ohlcv.index)

    feats = pd.DataFrame(
        {
            "log_rv_1d": log_rv_1d,
            "log_rv_5d": log_rv_5d,
            "log_rv_21d": log_rv_21d,
            "log_rv_63d": log_rv_63d,
            "log_gk_5d": log_gk_5d,
            "log_gk_21d": log_gk_21d,
            "neg_ret_5d": neg_ret_5d,
            "neg_ret_21d": neg_ret_21d,
            "ret_21d": ret_21d,
            "vol_of_vol_21d": vol_of_vol_21d,
            "log_dollar_vol_ratio": log_dollar_vol_ratio,
            "vix_level": vix_level,
            "credit_spread": credit_spread,
            "term_spread": term_spread,
        },
        index=ohlcv.index,
    )
    return feats[ALL_FEATURES]


def build_volatility_target(df: pd.DataFrame, horizon: int = 21) -> pd.Series:
    """
    Build forward realized annualized volatility over [t+1, t+horizon].

    Strictly for training labels and out-of-sample evaluation; never used as a feature.
    """
    ohlcv = _normalize_ohlcv(df)
    close = ohlcv["Close"].astype(float).replace(0.0, np.nan)
    sq_ret = np.log(close / close.shift(1)).pow(2)
    # Sum squared returns over [t+1 .. t+horizon] by reversing / shifting
    fwd_mean_sq = sq_ret.shift(-horizon).rolling(horizon, min_periods=horizon).mean()
    # Note: shift(-horizon) puts t+horizon at index t, and backward rolling(h) at t covers [t-h+1..t],
    # which after shift(-horizon) corresponds to [t+1 .. t+horizon] exactly!
    fwd_vol = np.sqrt(fwd_mean_sq.clip(lower=EPS) * TRADING_DAYS)
    fwd_vol = fwd_vol.clip(lower=MIN_VOL, upper=MAX_VOL)
    fwd_vol.name = f"fwd_vol_{horizon}d"
    return fwd_vol


def qlike_pointwise(
    y_true_vol: Sequence[float],
    y_pred_vol: Sequence[float],
    eps: float = 1e-6,
) -> np.ndarray:
    """
    Patton (2011) Quasi-Likelihood (QLIKE) pointwise loss on annualized variance.

    L(v_true, v_pred) = (v_true / v_pred) - log(v_true / v_pred) - 1 >= 0,
    where v = sigma^2. Strictly proper and robust to volatility-proxy noise.
    """
    yt = np.asarray(y_true_vol, dtype=float)
    yp = np.asarray(y_pred_vol, dtype=float)
    vt = np.clip(yt, eps, None) ** 2
    vp = np.clip(yp, eps, None) ** 2
    ratio = vt / vp
    return ratio - np.log(ratio) - 1.0


def qlike_loss(
    y_true_vol: Sequence[float],
    y_pred_vol: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """Mean Patton (2011) QLIKE loss across observations."""
    vals = qlike_pointwise(y_true_vol, y_pred_vol, eps=eps)
    finite = vals[np.isfinite(vals)]
    if len(finite) == 0:
        return float("nan")
    return float(np.mean(finite))


def r2_log_vol(
    y_true_vol: Sequence[float],
    y_pred_vol: Sequence[float],
    eps: float = 1e-6,
) -> float:
    """Out-of-sample R^2 computed in log-volatility space."""
    lt = np.log(np.clip(np.asarray(y_true_vol, dtype=float), eps, None))
    lp = np.log(np.clip(np.asarray(y_pred_vol, dtype=float), eps, None))
    mask = np.isfinite(lt) & np.isfinite(lp)
    lt, lp = lt[mask], lp[mask]
    if len(lt) < 2:
        return float("nan")
    ss_res = float(np.sum((lt - lp) ** 2))
    ss_tot = float(np.sum((lt - np.mean(lt)) ** 2))
    if ss_tot <= 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


def diebold_mariano_test(
    loss_baseline: Sequence[float],
    loss_candidate: Sequence[float],
    h: int = 21,
    newey_west_lags: Optional[int] = None,
) -> Dict[str, float]:
    """
    Diebold-Mariano (1995) test with Newey-West HAC variance and
    Harvey-Leybourne-Newbold (1997) finite-sample adjustment.

    Positive dm_stat means candidate has strictly lower loss than baseline.
    """
    lb = np.asarray(loss_baseline, dtype=float)
    lc = np.asarray(loss_candidate, dtype=float)
    mask = np.isfinite(lb) & np.isfinite(lc)
    d = lb[mask] - lc[mask]
    n = len(d)
    if n < 10:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_loss_diff": 0.0, "n": int(n)}

    d_mean = float(np.mean(d))
    d_centered = d - d_mean

    max_lag = int(newey_west_lags) if newey_west_lags is not None else max(1, min(h - 1, int(round(4.0 * (n / 100.0) ** (2.0 / 9.0)))))
    gamma0 = float(np.dot(d_centered, d_centered) / n)
    var_hac = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - lag / (max_lag + 1.0)
        cov_k = float(np.dot(d_centered[lag:], d_centered[:-lag]) / n)
        var_hac += 2.0 * weight * cov_k

    if var_hac <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_loss_diff": d_mean, "n": int(n)}

    dm_raw = d_mean / math.sqrt(var_hac / n)
    # Harvey-Leybourne-Newbold (1997) finite-sample adjustment
    h_eff = max(1, min(int(h), max(1, n // 4)))
    hln_factor = math.sqrt((n + 1.0 - 2.0 * h_eff + (h_eff * (h_eff - 1.0)) / n) / n)
    dm_adj = dm_raw * hln_factor
    p_val = float(2.0 * stats.t.sf(abs(dm_adj), df=max(1, n - 1)))

    return {
        "dm_stat": float(dm_adj),
        "p_value": p_val,
        "mean_loss_diff": d_mean,
        "n": int(n),
    }


class VolatilityRiskModel:
    """
    Regularized log-volatility forecaster with Jensen bias correction and
    chronologically calibrated Isotonic volatility-spike probability estimator.

    Supported model types:
      - 'ridge_har_x': 14-feature Ridge(alpha=25.0) over standardized HAR + range +
        leverage + volume + macro features (Phase 3 empirical winner).
      - 'log_har': 3-feature econometric Corsi (2009) Log-HAR fallback.
    """

    def __init__(
        self,
        model_type: str = "ridge_har_x",
        alpha: float = 25.0,
        horizon: int = 21,
        spike_quantile: float = 0.80,
    ) -> None:
        if model_type not in ("ridge_har_x", "log_har"):
            raise ValueError(f"Unsupported model_type: {model_type}")
        self.model_type = model_type
        self.alpha = float(alpha)
        self.horizon = int(horizon)
        self.spike_quantile = float(spike_quantile)
        self.feature_names: List[str] = list(ALL_FEATURES if model_type == "ridge_har_x" else HAR_FEATURES)

        self.scaler = StandardScaler()
        self.regressor = Ridge(alpha=self.alpha)
        self.residual_var: float = 0.0
        self.spike_threshold: float = 0.25
        self.calibrator: Optional[IsotonicRegression] = None
        self.is_fitted: bool = False
        self.metadata: Dict[str, Any] = {}

    def _prepare_matrix(self, X: pd.DataFrame) -> np.ndarray:
        missing = [c for c in self.feature_names if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required features: {missing}")
        arr = X[self.feature_names].to_numpy(dtype=float)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(
        self,
        X: pd.DataFrame,
        y_vol: Sequence[float],
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "VolatilityRiskModel":
        """
        Fit log-volatility regressor and chronological Isotonic spike calibrator.
        """
        y_arr = np.asarray(y_vol, dtype=float)
        X_df = X[self.feature_names].copy()
        valid = np.isfinite(y_arr) & (y_arr > 0) & np.all(np.isfinite(X_df.to_numpy(dtype=float)), axis=1)
        X_clean = X_df.loc[valid]
        y_clean = np.clip(y_arr[valid], MIN_VOL, MAX_VOL)

        if len(y_clean) < 30:
            raise ValueError(f"Need at least 30 valid samples to fit VolatilityRiskModel, got {len(y_clean)}")

        log_y = np.log(y_clean)
        self.spike_threshold = float(np.quantile(y_clean, self.spike_quantile))

        # Fit chronological calibrator on the final 20% slice (with purge gap) if enough rows exist
        n = len(y_clean)
        if n >= 200:
            split = int(n * 0.80)
            cal_start = min(n - 30, split + self.horizon)
            if cal_start < n - 20:
                X_tr = self._prepare_matrix(X_clean.iloc[:split])
                log_y_tr = log_y[:split]
                sc_tmp = StandardScaler().fit(X_tr)
                reg_tmp = Ridge(alpha=self.alpha).fit(sc_tmp.transform(X_tr), log_y_tr)
                tr_resid = log_y_tr - reg_tmp.predict(sc_tmp.transform(X_tr))
                tr_rvar = float(np.var(tr_resid, ddof=1)) if len(tr_resid) > 1 else 0.0

                X_cal = self._prepare_matrix(X_clean.iloc[cal_start:])
                pred_cal = np.exp(reg_tmp.predict(sc_tmp.transform(X_cal)) + 0.5 * tr_rvar)
                spike_cal = (y_clean[cal_start:] >= self.spike_threshold).astype(float)
                if len(np.unique(spike_cal)) == 2:
                    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
                    iso.fit(pred_cal, spike_cal)
                    self.calibrator = iso

        # Refit final regressor on 100% of clean training window
        X_mat = self._prepare_matrix(X_clean)
        X_scaled = self.scaler.fit_transform(X_mat)
        self.regressor.fit(X_scaled, log_y)
        resid = log_y - self.regressor.predict(X_scaled)
        self.residual_var = float(np.var(resid, ddof=1)) if len(resid) > 1 else 0.0

        # Fallback calibrator if dataset was too small for held-out slice
        if self.calibrator is None:
            pred_all = np.exp(self.regressor.predict(X_scaled) + 0.5 * self.residual_var)
            spike_all = (y_clean >= self.spike_threshold).astype(float)
            if len(np.unique(spike_all)) == 2:
                iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip")
                iso.fit(pred_all, spike_all)
                self.calibrator = iso

        self.is_fitted = True
        self.metadata = dict(metadata or {})
        self.metadata.update(
            {
                "model_type": self.model_type,
                "alpha": self.alpha,
                "horizon": self.horizon,
                "n_train_samples": int(len(y_clean)),
                "residual_var": self.residual_var,
                "spike_threshold": self.spike_threshold,
            }
        )
        return self

    def predict_volatility(self, X: pd.DataFrame) -> np.ndarray:
        """Predict strictly positive 21-day annualized volatility with Jensen correction."""
        if not self.is_fitted:
            raise RuntimeError("VolatilityRiskModel must be fitted before calling predict_volatility().")
        X_mat = self._prepare_matrix(X)
        log_pred = self.regressor.predict(self.scaler.transform(X_mat))
        vol = np.exp(np.clip(log_pred + 0.5 * self.residual_var, math.log(MIN_VOL), math.log(MAX_VOL)))
        return np.clip(vol, MIN_VOL, MAX_VOL)

    def predict_spike_probability(self, X: pd.DataFrame) -> np.ndarray:
        """Predict calibrated probability P(fwd_vol_21d >= spike_threshold)."""
        pred_vol = self.predict_volatility(X)
        if self.calibrator is not None:
            return np.clip(self.calibrator.predict(pred_vol), 0.0, 1.0)
        # Smooth logistic fallback around spike_threshold
        z = (np.log(pred_vol) - math.log(max(self.spike_threshold, MIN_VOL))) / 0.25
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def predict_latest_volatility(
        self,
        ohlcv_df: pd.DataFrame,
        macro_df: Optional[pd.DataFrame] = None,
    ) -> Optional[float]:
        """
        Compute causal 21-day volatility forecast for the most recent bar of a ticker.
        Returns None cleanly if insufficient history (< 65 bars) or invalid values.
        """
        if not self.is_fitted or ohlcv_df is None or len(ohlcv_df) < 65:
            return None
        try:
            feats = build_volatility_features(ohlcv_df, macro_df=macro_df)
            last_row = feats.iloc[[-1]]
            if not np.all(np.isfinite(last_row[self.feature_names].to_numpy(dtype=float))):
                return None
            val = float(self.predict_volatility(last_row)[0])
            return val if np.isfinite(val) and val > 0 else None
        except Exception:
            return None

    def save(self, path: str) -> None:
        """Persist fitted model artifact to disk via joblib."""
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "model_type": self.model_type,
            "alpha": self.alpha,
            "horizon": self.horizon,
            "spike_quantile": self.spike_quantile,
            "feature_names": self.feature_names,
            "scaler": self.scaler,
            "regressor": self.regressor,
            "residual_var": self.residual_var,
            "spike_threshold": self.spike_threshold,
            "calibrator": self.calibrator,
            "is_fitted": self.is_fitted,
            "metadata": self.metadata,
        }
        joblib.dump(payload, path)

    @classmethod
    def load(cls, path: str) -> "VolatilityRiskModel":
        """Load persisted model artifact from disk."""
        payload = joblib.load(path)
        obj = cls(
            model_type=payload["model_type"],
            alpha=payload["alpha"],
            horizon=payload["horizon"],
            spike_quantile=payload["spike_quantile"],
        )
        obj.feature_names = list(payload["feature_names"])
        obj.scaler = payload["scaler"]
        obj.regressor = payload["regressor"]
        obj.residual_var = float(payload["residual_var"])
        obj.spike_threshold = float(payload["spike_threshold"])
        obj.calibrator = payload["calibrator"]
        obj.is_fitted = bool(payload["is_fitted"])
        obj.metadata = dict(payload.get("metadata", {}))
        return obj
