"""
Weekly Gated Retraining CLI for the Volatility & Adaptive Conformal Risk Engine.

1. Loads S&P 500 + SPY OHLCV history from SQLite (`data/market.db` or `--db-path`).
2. Optionally fetches point-in-time FRED macro series (VIXCLS, lagged BAA10Y, T10Y2Y)
   with graceful offline fallback.
3. Builds strictly causal 14-feature panel and runs `ModelPromotionGate` (purged 21d
   validation split, automatic rollback/rejection on degradation, Log-HAR safety net).
4. Evaluates SPY Adaptive Conformal Inference (h=21 delayed feedback) + 60-day
   coverage drift monitor and exports `data/risk_health.json` for the Streamlit
   dashboard's Risk & Model Health tab.
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.trading.ledger_utils import compute_cash_and_holdings_from_df
from src.forecasting.conformal import AdaptiveConformalVol
from src.forecasting.volatility_model import (
    ALL_FEATURES,
    VolatilityRiskModel,
    build_volatility_features,
    build_volatility_target,
    fetch_fred_macro,
    qlike_loss,
    r2_log_vol,
)
from src.models.promotion_gate import ModelPromotionGate


def _load_active_holdings() -> Dict[str, List[str]]:
    """Collect currently held tickers across all active strategy ledgers."""
    held_by_ticker: Dict[str, List[str]] = {}
    for pid in ("momentum", "ml", "lstm"):
        lpath = os.path.join(REPO_ROOT, "data", "ledgers", f"ledger_{pid}.csv")
        if not os.path.exists(lpath):
            continue
        try:
            df = pd.read_csv(lpath)
            holdings, _ = compute_cash_and_holdings_from_df(df)
            for ticker, sh in holdings.items():
                if sh > 0:
                    held_by_ticker.setdefault(ticker, []).append(pid)
        except Exception:
            continue
    return held_by_ticker


def _load_ohlcv_from_sqlite(
    db_path: str,
    max_tickers: int = 120,
    priority_tickers: Optional[List[str]] = None,
) -> Dict[str, pd.DataFrame]:
    """Load OHLCV DataFrames from SQLite market cache."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Market database not found at {db_path}")

    con = sqlite3.connect(db_path)
    try:
        # Select top liquid/complete tickers plus SPY and any currently held tickers
        q_counts = """
            SELECT ticker, COUNT(*) AS cnt, AVG(COALESCE(close, 0) * COALESCE(volume, 0)) AS avg_dv
            FROM price_data
            GROUP BY ticker
            HAVING cnt >= 300
            ORDER BY avg_dv DESC
        """
        meta = pd.read_sql_query(q_counts, con)
        if meta.empty:
            raise ValueError(f"No tickers with >= 300 bars found in {db_path}")

        available = set(meta["ticker"].tolist())
        selected: List[str] = []
        for t in (["SPY"] + list(priority_tickers or [])):
            if t in available and t not in selected:
                selected.append(t)
        for t in meta["ticker"].tolist():
            if len(selected) >= max_tickers:
                break
            if t not in selected:
                selected.append(t)

        placeholders = ",".join("?" for _ in selected)
        q_px = f"""
            SELECT ticker, date, open, high, low, COALESCE(adj_close, close) AS close, volume
            FROM price_data
            WHERE ticker IN ({placeholders})
              AND date >= '2005-01-01'
            ORDER BY ticker, date ASC
        """
        raw = pd.read_sql_query(q_px, con, params=selected)
    finally:
        con.close()

    raw["date"] = pd.to_datetime(raw["date"], errors="coerce")
    raw = raw.dropna(subset=["date", "close"])

    out: Dict[str, pd.DataFrame] = {}
    for ticker, grp in raw.groupby("ticker", sort=False):
        gdf = grp.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
        out[str(ticker)] = gdf[["open", "high", "low", "close", "volume"]].rename(
            columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"}
        )
    return out


def _build_panel(
    ohlcv_map: Dict[str, pd.DataFrame],
    macro_df: Optional[pd.DataFrame],
    horizon: int = 21,
) -> Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]:
    """Build combined training panel and per-ticker feature tables."""
    frames: List[pd.DataFrame] = []
    feat_map: Dict[str, pd.DataFrame] = {}

    for ticker, df in ohlcv_map.items():
        if len(df) < 120:
            continue
        feats = build_volatility_features(df, macro_df=macro_df)
        feat_map[ticker] = feats
        target = build_volatility_target(df, horizon=horizon)
        joined = feats.copy()
        joined["fwd_vol_21d"] = target
        joined["ticker"] = ticker
        joined["date"] = joined.index
        joined = joined.dropna(subset=ALL_FEATURES + ["fwd_vol_21d"])
        if not joined.empty:
            frames.append(joined.reset_index(drop=True))

    if not frames:
        raise ValueError("Failed to construct any valid feature/target rows from database.")
    panel = pd.concat(frames, ignore_index=True)
    return panel, feat_map


def _build_market_proxy_from_stocks(ohlcv_map: Dict[str, pd.DataFrame]) -> Optional[pd.DataFrame]:
    """
    Build a deterministic equal-weight S&P 500 market proxy OHLCV DataFrame
    from loaded stocks whenever SPY is not present in SQLite.
    """
    ret_series = []
    for ticker, df in ohlcv_map.items():
        if len(df) < 252 or "Close" not in df.columns:
            continue
        r = df["Close"].astype(float).pct_change().clip(-0.35, 0.35)
        r.name = ticker
        ret_series.append(r)
    if not ret_series:
        return None
    ret_mat = pd.concat(ret_series, axis=1).sort_index()
    # Require at least 20 stocks reporting on a day
    valid_days = ret_mat.notna().sum(axis=1) >= min(20, len(ret_series))
    ew_ret = ret_mat.loc[valid_days].mean(axis=1).fillna(0.0)
    if len(ew_ret) < 300:
        return None
    idx_close = 100.0 * (1.0 + ew_ret).cumprod()
    return pd.DataFrame({"Close": idx_close}, index=ew_ret.index)


def _compute_spy_conformal_health(
    spy_df: pd.DataFrame,
    spy_feats: pd.DataFrame,
    active_model: VolatilityRiskModel,
    horizon: int = 21,
    benchmark_label: str = "SPY",
) -> Dict[str, Any]:
    """
    Compute strictly out-of-sample expanding/walk-forward SPY conformal diagnostics
    plus latest live 21-day SPY risk forecast.
    """
    target = build_volatility_target(spy_df, horizon=horizon)
    valid_feats = spy_feats.dropna(subset=ALL_FEATURES)
    if valid_feats.empty:
        return {}

    # Walk-forward refit every 63 trading days strictly on SPY history so OOS ACI
    # coverage reflects genuine out-of-sample calibration (zero in-sample optimism).
    joined = valid_feats.copy()
    joined["fwd_vol_21d"] = target
    matured = joined.dropna(subset=["fwd_vol_21d"]).copy()

    oos_dates: List[pd.Timestamp] = []
    oos_true: List[float] = []
    oos_pred: List[float] = []

    min_train = 252
    step = 63
    n_mat = len(matured)
    if n_mat > min_train + horizon + 30:
        for start in range(min_train + horizon, n_mat, step):
            end = min(n_mat, start + step)
            tr_end = start - horizon
            tr_slice = matured.iloc[:tr_end]
            te_slice = matured.iloc[start:end]
            wf_model = VolatilityRiskModel(
                model_type=active_model.model_type,
                alpha=active_model.alpha,
                horizon=horizon,
            )
            wf_model.fit(tr_slice[ALL_FEATURES], tr_slice["fwd_vol_21d"].to_numpy(dtype=float))
            preds = wf_model.predict_volatility(te_slice[ALL_FEATURES])
            oos_dates.extend(list(te_slice.index))
            oos_true.extend(te_slice["fwd_vol_21d"].to_numpy(dtype=float).tolist())
            oos_pred.extend(preds.tolist())

    aci = AdaptiveConformalVol(target_alpha=0.10, gamma=0.02, horizon=horizon, window=252)
    aci_res: Dict[str, Any] = {}
    if len(oos_dates) >= 80:
        aci_res = aci.evaluate_series(oos_true, oos_pred, dates=oos_dates)

    # Fit final market-index model on all matured index rows so market-level forecast
    # and 80th-percentile spike threshold are calibrated to index-level volatility.
    idx_model = VolatilityRiskModel(
        model_type=active_model.model_type,
        alpha=active_model.alpha,
        horizon=horizon,
    )
    if len(matured) >= 60:
        idx_model.fit(matured[ALL_FEATURES], matured["fwd_vol_21d"].to_numpy(dtype=float))
    else:
        idx_model = active_model

    # Latest live market-index forecast (strictly causal at latest market bar)
    latest_row = valid_feats.iloc[[-1]]
    latest_date = str(pd.Timestamp(valid_feats.index[-1]).date())
    live_pred_vol = float(idx_model.predict_volatility(latest_row)[0])
    live_spike_prob = float(idx_model.predict_spike_probability(latest_row)[0])
    live_lo, live_hi = aci.predict_interval(live_pred_vol)
    trailing_21d_vol = float(np.exp(latest_row["log_rv_21d"].iloc[0]))

    # Recent 180 trading days trace for dashboard plotting
    trace: Dict[str, List[Any]] = {
        "dates": [],
        "pred_vol_pct": [],
        "lower_pct": [],
        "upper_pct": [],
        "realized_vol_pct": [],
        "rolling_60d_cov_pct": [],
    }
    if aci_res:
        tail_n = min(220, len(oos_dates))
        sl = slice(-tail_n, None)
        trace = {
            "dates": [str(pd.Timestamp(d).date()) for d in oos_dates[sl]],
            "pred_vol_pct": [round(float(x) * 100.0, 2) for x in oos_pred[sl]],
            "lower_pct": [round(float(x) * 100.0, 2) for x in aci_res["lower"][sl]],
            "upper_pct": [round(float(x) * 100.0, 2) for x in aci_res["upper"][sl]],
            "realized_vol_pct": [round(float(x) * 100.0, 2) for x in oos_true[sl]],
            "rolling_60d_cov_pct": [
                round(float(x) * 100.0, 2) if np.isfinite(x) else None
                for x in aci_res["rolling_60d_coverage"][sl]
            ],
        }

    return {
        "as_of_date": latest_date,
        "market_risk": {
            "ticker": benchmark_label,
            "pred_vol_pct": round(live_pred_vol * 100.0, 2),
            "lower_90_pct": round(live_lo * 100.0, 2),
            "upper_90_pct": round(live_hi * 100.0, 2),
            "trailing_21d_vol_pct": round(trailing_21d_vol * 100.0, 2),
            "spike_prob_pct": round(live_spike_prob * 100.0, 1),
            "spike_threshold_pct": round(float(idx_model.spike_threshold) * 100.0, 1),
            "oos_qlike": round(float(qlike_loss(oos_true, oos_pred)), 5) if oos_true else None,
            "oos_r2_log_vol": round(float(r2_log_vol(oos_true, oos_pred)), 4) if oos_true else None,
            "aci_coverage_pct": round(float(aci_res["coverage"]) * 100.0, 2) if aci_res else None,
            "aci_avg_width_pct": round(float(aci_res["avg_width"]) * 100.0, 2) if aci_res else None,
            "current_log_radius": round(float(aci.current_quantile()), 4),
        },
        "drift_monitor": aci_res.get("drift_summary", {"status": "WARMING_UP"}),
        "conformal_trace": trace,
    }


def _compute_holdings_risk_table(
    held_by_ticker: Dict[str, List[str]],
    feat_map: Dict[str, pd.DataFrame],
    active_model: VolatilityRiskModel,
    log_radius: float,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    target_vol = 0.20
    for ticker in sorted(held_by_ticker.keys()):
        if ticker not in feat_map:
            continue
        valid = feat_map[ticker].dropna(subset=ALL_FEATURES)
        if valid.empty:
            continue
        last_row = valid.iloc[[-1]]
        pred_vol = float(active_model.predict_volatility(last_row)[0])
        spike_prob = float(active_model.predict_spike_probability(last_row)[0])
        trailing_vol = float(np.exp(last_row["log_rv_21d"].iloc[0]))
        lo = float(np.clip(pred_vol * np.exp(-log_radius), 0.03, 3.0))
        hi = float(np.clip(pred_vol * np.exp(log_radius), 0.03, 3.0))
        vol_scalar = min(target_vol / max(pred_vol, 0.03), 1.5)
        rows.append(
            {
                "ticker": ticker,
                "strategies": ", ".join(s.upper() for s in held_by_ticker[ticker]),
                "pred_vol_pct": round(pred_vol * 100.0, 2),
                "lower_90_pct": round(lo * 100.0, 2),
                "upper_90_pct": round(hi * 100.0, 2),
                "trailing_21d_vol_pct": round(trailing_vol * 100.0, 2),
                "spike_prob_pct": round(spike_prob * 100.0, 1),
                "risk_scalar": round(vol_scalar, 2),
            }
        )
    rows.sort(key=lambda r: r["pred_vol_pct"], reverse=True)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Gated retraining for Volatility & Adaptive Conformal Risk Engine")
    parser.add_argument("--db-path", default=os.path.join(REPO_ROOT, "data", "market.db"))
    parser.add_argument("--champion-path", default=os.path.join(REPO_ROOT, "models", "vol_risk_model.joblib"))
    parser.add_argument("--registry-path", default=os.path.join(REPO_ROOT, "models", "model_registry.json"))
    parser.add_argument("--health-path", default=os.path.join(REPO_ROOT, "data", "risk_health.json"))
    parser.add_argument("--max-tickers", type=int, default=120)
    parser.add_argument("--no-macro", action="store_true", help="Skip live FRED macro download")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate without modifying model or JSON files")
    args = parser.parse_args()

    print(f"=== Gated Volatility Risk Retrain | DB: {args.db_path} ===")
    held_by_ticker = _load_active_holdings()
    priority_tickers = sorted(held_by_ticker.keys())

    ohlcv_map = _load_ohlcv_from_sqlite(
        db_path=args.db_path,
        max_tickers=args.max_tickers,
        priority_tickers=priority_tickers,
    )
    print(f"Loaded {len(ohlcv_map)} tickers (including SPY={'SPY' in ohlcv_map}, active holdings={len(priority_tickers)})")

    macro_df = None
    if not args.no_macro:
        macro_df = fetch_fred_macro(start_date="2010-01-01", timeout=10)
        print(f"FRED macro series: {'loaded (' + str(len(macro_df)) + ' rows)' if macro_df is not None else 'offline fallback'}")

    panel, feat_map = _build_panel(ohlcv_map, macro_df=macro_df, horizon=21)
    print(f"Panel constructed: {len(panel):,} clean rows across {panel['ticker'].nunique()} tickers")

    gate = ModelPromotionGate(
        champion_path=args.champion_path,
        registry_path=args.registry_path,
        horizon=21,
        purge_days=21,
        val_days=126,
        fallback_degradation_pct=0.05,
        ridge_alpha=25.0,
    )
    record = gate.evaluate_and_promote(panel, dry_run=args.dry_run)
    print(f"Gate decision: {record['decision']} | Active model: {record['active_model_type']}")
    print(
        f"Validation QLIKE: challenger={record['challenger_qlike']:.5f}, "
        f"champion={record['champion_qlike']}, Log-HAR={record['baseline_log_har_qlike']:.5f} | "
        f"DM vs Log-HAR p={record['dm_vs_log_har_p_value']:.4f}"
    )
    print(f"Reason: {record['reason']}")

    if args.dry_run:
        print("Dry-run complete (no files written).")
        return 0

    active_model = VolatilityRiskModel.load(args.champion_path)
    spy_health: Dict[str, Any] = {}
    if "SPY" in ohlcv_map and "SPY" in feat_map:
        spy_health = _compute_spy_conformal_health(
            ohlcv_map["SPY"], feat_map["SPY"], active_model, horizon=21, benchmark_label="SPY"
        )
    else:
        proxy_df = _build_market_proxy_from_stocks(ohlcv_map)
        if proxy_df is not None:
            proxy_feats = build_volatility_features(proxy_df, macro_df=macro_df)
            spy_health = _compute_spy_conformal_health(
                proxy_df, proxy_feats, active_model, horizon=21, benchmark_label="S&P 500 EW Index"
            )

    log_radius = float(spy_health.get("market_risk", {}).get("current_log_radius", 0.35))
    holdings_table = _compute_holdings_risk_table(held_by_ticker, feat_map, active_model, log_radius=log_radius)

    health_payload = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of_date": spy_health.get("as_of_date", record["val_end"]),
        "active_model_type": active_model.model_type,
        "macro_enabled": macro_df is not None,
        "n_universe_tickers": int(panel["ticker"].nunique()),
        "market_risk": spy_health.get("market_risk", {}),
        "drift_monitor": spy_health.get("drift_monitor", {}),
        "conformal_trace": spy_health.get("conformal_trace", {}),
        "portfolio_ticker_risk": holdings_table,
        "latest_gate_record": record,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.health_path)), exist_ok=True)
    with open(args.health_path, "w") as f:
        json.dump(health_payload, f, indent=2)
    print(f"Saved risk health telemetry to {args.health_path} ({len(holdings_table)} active holdings tracked)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
