"""
V2 Leak-Free Replay vs V1 Live Ledger Forensic Comparison (2025-10-01 to 2026-12-11)

Preserves all V1 ledgers in data/ledgers/ completely untouched.
Replays Momentum, ML (XGBoost Ensemble), and LSTM V4 from 2025-10-01 to 2026-12-11
using the fixed V2 codebase, authoritative cash/FIFO accounting, persisted drawdown
controls, proper rebalance cadences, and strictly point-in-time models trained ONLY
on pre-trade history (< cutoff minus purge gap).

Outputs:
- results/v2_comparison/ledgers_v2/ledger_{strategy}_v2.csv
- results/v2_comparison/v1_vs_v2_metrics.json
"""

import argparse
import json
import os
import sqlite3
import sys
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO_ROOT)

from src.backtesting.costs import TransactionCostModel
from src.features.indicators import FEATURE_COLUMNS, create_target, generate_features
from src.models.lstm.features import LSTM_FEATURES, create_sequences, generate_lstm_features
from src.models.lstm.model import build_xgb_threshold_model
from src.models.lstm.threshold import create_pit_target
from src.models.trainer import HORIZON_WEIGHTS, HORIZONS, select_features_better_than_noise
from src.strategies.momentum_strategy import MomentumStrategy
from src.trading.ledger_utils import compute_cash_and_holdings_from_df
from src.trading.risk_manager import DrawdownController, RiskLimits, RiskManager


START_DATE = "2025-10-01"
END_DATE = "2026-12-11"
INITIAL_CASH = 10000.0
MIN_CASH_BUFFER = 200.0
STOP_LOSS_PCT = 0.15


class InMemoryLedgerPortfolio:
    """
    Fast in-memory mirror of fixed V2 Portfolio (identical FIFO lots, cash replay,
    5 bps slippage, and PORTFOLIO,VALUE tracking) that flushes once to CSV at the end.
    """

    def __init__(self, strategy: str, start_cash: float = INITIAL_CASH):
        self.strategy = strategy
        self.start_cash = float(start_cash)
        self.cash = float(start_cash)
        self.holdings: Dict[str, int] = {}
        self.lots: Dict[str, deque] = {}
        self.rows: List[dict] = [
            {
                "date": START_DATE,
                "ticker": "CASH",
                "action": "DEPOSIT",
                "price": 1.0,
                "shares": int(start_cash),
                "amount": round(start_cash, 2),
                "cash_balance": round(start_cash, 2),
                "total_value": round(start_cash, 2),
                "strategy": strategy,
                "momentum_score": "",
            }
        ]
        self.last_trade_date: Optional[str] = None
        self.last_rebalance_month: Optional[str] = None
        self.peak_value = float(start_cash)

    def get_entry_prices(self) -> Dict[str, float]:
        out = {}
        for t, q in self.lots.items():
            tot_s = sum(s for s, _ in q)
            tot_c = sum(s * p for s, p in q)
            if tot_s > 0:
                out[t] = tot_c / tot_s
        return out

    def check_stop_losses(self, prices: Dict[str, float], stop_loss_pct: float = STOP_LOSS_PCT):
        triggered = []
        entries = self.get_entry_prices()
        for t, shares in self.holdings.items():
            px = prices.get(t)
            entry = entries.get(t)
            if px is None or entry is None or entry <= 0:
                continue
            loss_pct = (entry - px) / entry
            if loss_pct >= stop_loss_pct:
                triggered.append((t, px, entry, loss_pct))
        return triggered

    def get_portfolio_value(self, prices: Dict[str, float], last_known: Dict[str, float]) -> float:
        pos_val = 0.0
        for t, shares in self.holdings.items():
            px = prices.get(t, last_known.get(t, 0.0))
            pos_val += shares * px
        return self.cash + pos_val

    def record_trade(
        self,
        date_str: str,
        ticker: str,
        action: str,
        exec_price: float,
        shares: int,
        prices: Dict[str, float],
        last_known: Dict[str, float],
        score: Optional[float] = None,
    ) -> bool:
        shares = int(shares)
        if shares <= 0 or exec_price <= 0:
            return False
        amount = round(float(exec_price) * shares, 2)
        if action == "BUY":
            if self.cash + 1e-6 < amount:
                return False
            self.cash = max(0.0, self.cash - amount)
            self.holdings[ticker] = self.holdings.get(ticker, 0) + shares
            self.lots.setdefault(ticker, deque()).append([shares, float(exec_price)])
        elif action == "SELL":
            held = self.holdings.get(ticker, 0)
            if shares > held:
                return False
            self.cash += amount
            rem = held - shares
            if rem > 0:
                self.holdings[ticker] = rem
            else:
                self.holdings.pop(ticker, None)
            q = self.lots.get(ticker)
            to_sell = shares
            while q and to_sell > 0:
                ls, _ = q[0]
                if ls <= to_sell:
                    to_sell -= ls
                    q.popleft()
                else:
                    q[0][0] -= to_sell
                    to_sell = 0
            if q is not None and not q:
                del self.lots[ticker]
        else:
            return False

        self.last_trade_date = date_str
        tot_val = self.get_portfolio_value(prices, last_known)
        self.rows.append(
            {
                "date": date_str,
                "ticker": ticker,
                "action": action,
                "price": round(float(exec_price), 4),
                "shares": shares,
                "amount": amount,
                "cash_balance": round(self.cash, 2),
                "total_value": round(tot_val, 2),
                "strategy": self.strategy,
                "momentum_score": round(float(score), 4) if score is not None else "",
            }
        )
        return True

    def record_eod_value(self, date_str: str, prices: Dict[str, float], last_known: Dict[str, float]) -> float:
        val = self.get_portfolio_value(prices, last_known)
        if val > self.peak_value:
            self.peak_value = val
        self.rows.append(
            {
                "date": date_str,
                "ticker": "PORTFOLIO",
                "action": "VALUE",
                "price": 1.0,
                "shares": 0,
                "amount": 0.0,
                "cash_balance": round(self.cash, 2),
                "total_value": round(val, 2),
                "strategy": self.strategy,
                "momentum_score": "",
            }
        )
        return val

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)

    def save_csv(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.to_dataframe().to_csv(path, index=False)


def load_market_data(db_path: str, tickers: List[str], min_date: str = "2018-01-01") -> Dict[str, pd.DataFrame]:
    print(f"Loading market data from {db_path} (>= {min_date})...")
    con = sqlite3.connect(db_path)
    try:
        all_tickers = sorted(set(tickers) | {"SPY"})
        placeholders = ",".join(["?"] * len(all_tickers))
        q = f"""
            SELECT ticker, date, open, high, low, close, COALESCE(adj_close, close) AS adj_close, volume
            FROM price_data
            WHERE ticker IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY ticker, date ASC
        """
        df = pd.read_sql_query(q, con, params=all_tickers + [min_date, END_DATE])
    finally:
        con.close()

    df["date"] = pd.to_datetime(df["date"])
    data_dict: Dict[str, pd.DataFrame] = {}
    for ticker, grp in df.groupby("ticker", sort=False):
        g = grp.set_index("date")[["open", "high", "low", "close", "adj_close", "volume"]].copy()
        g.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        g = g[~g.index.duplicated(keep="last")].sort_index()
        data_dict[ticker] = g
    print(f"  Loaded {len(data_dict)} tickers from SQLite")
    return data_dict


def run_momentum_v2(
    data_dict: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
    use_drawdown_control: bool = True,
    use_risk_manager: bool = True,
    strategy_label: str = "momentum_v2",
) -> InMemoryLedgerPortfolio:
    print(f"\n=== Running {strategy_label} (dd={use_drawdown_control}, risk_mgr={use_risk_manager}) ===")
    strat = MomentumStrategy(lookback_days=252, skip_days=21, n_stocks=10)
    pf = InMemoryLedgerPortfolio(strategy=strategy_label, start_cash=INITIAL_CASH)
    cost_model = TransactionCostModel()
    risk_mgr = RiskManager(
        RiskLimits(
            max_position_pct=0.15,
            max_sector_pct=0.30,
            min_cash_buffer=MIN_CASH_BUFFER,
            drawdown_warning=0.15,
            drawdown_halt=0.20,
            drawdown_liquidate=0.25,
        )
    )
    dd_ctrl = DrawdownController(warning_threshold=0.15, halt_threshold=0.20, liquidate_threshold=0.25)
    dd_ctrl.update(INITIAL_CASH)

    # Pre-index close/adj_close/volume for fast PIT slicing
    universe_tickers = [t for t in data_dict.keys() if t != "SPY"]
    last_known: Dict[str, float] = {}

    for date in trading_dates:
        date_str = date.strftime("%Y-%m-%d")
        month_key = date_str[:7]
        current_prices: Dict[str, float] = {}

        for t in universe_tickers:
            df = data_dict[t]
            if date in df.index:
                px = float(df.loc[date, "Close"])
                if pd.notna(px) and px > 0:
                    current_prices[t] = px
                    last_known[t] = px

        portfolio_value = pf.get_portfolio_value(current_prices, last_known)
        dd_ctrl.update(portfolio_value)
        pos_mult = dd_ctrl.get_position_multiplier() if use_drawdown_control else 1.0

        signals: Dict[str, str] = {}
        expected_returns: Dict[str, float] = {}

        # Monthly rebalance on first trading day of each month
        is_rebalance = (pf.last_rebalance_month != month_key)
        if is_rebalance:
            pit_slice = {}
            for t in universe_tickers:
                df = data_dict[t]
                if date not in df.index:
                    continue
                sub = df.loc[:date]
                if len(sub) >= strat.lookback_days:
                    latest_px = sub["Close"].iloc[-1]
                    if pd.notna(latest_px) and latest_px >= strat.min_price:
                        avg_vol = sub["Volume"].tail(20).mean()
                        if pd.isna(avg_vol) or avg_vol >= strat.min_volume:
                            pit_slice[t] = sub
            expected_returns = strat.rank_universe(pit_slice)
            signals = strat.generate_signals(pit_slice, scores=expected_returns, use_top_n=True)
            pf.last_rebalance_month = month_key

        # Daily stop-loss check (FIFO open-lot entry prices)
        stops = pf.check_stop_losses(current_prices, STOP_LOSS_PCT)
        stop_tickers = {t for t, _, _, _ in stops}
        for t in stop_tickers:
            signals[t] = "SELL"

        # Emergency drawdown liquidation (if enabled)
        if use_drawdown_control and dd_ctrl.should_liquidate() and pf.holdings:
            for t, held in list(pf.holdings.items()):
                if signals.get(t) == "SELL":
                    continue
                trim = held // 2
                px = current_prices.get(t)
                if trim > 0 and px:
                    exec_px, _ = cost_model.calculate_execution_price("SELL", px, trim)
                    pf.record_trade(date_str, t, "SELL", exec_px, trim, current_prices, last_known)

        # Execute SELLs
        for t, action in list(signals.items()):
            if action == "SELL" and t in pf.holdings:
                px = current_prices.get(t)
                if not px:
                    continue
                shares = pf.holdings[t]
                exec_px, _ = cost_model.calculate_execution_price("SELL", px, shares)
                pf.record_trade(date_str, t, "SELL", exec_px, shares, current_prices, last_known)

        # Execute BUYs (only on rebalance day, respecting drawdown halt)
        if is_rebalance and pos_mult > 0.0:
            buy_candidates = sorted(
                [(t, expected_returns.get(t, 0.0)) for t, a in signals.items() if a == "BUY" and t not in stop_tickers],
                key=lambda x: x[1],
                reverse=True,
            )
            avail_cash = pf.cash - MIN_CASH_BUFFER
            portfolio_value = pf.get_portfolio_value(current_prices, last_known)
            target_equal_wt = portfolio_value / float(strat.n_stocks)

            for t, score in buy_candidates:
                if avail_cash <= 0:
                    break
                px = current_prices.get(t)
                if not px or px <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, 1)

                if use_risk_manager:
                    hist = data_dict[t].loc[:date]
                    shares, _ = risk_mgr.calculate_position_size(
                        ticker=t,
                        current_price=exec_px,
                        available_cash=avail_cash,
                        portfolio_value=portfolio_value,
                        historical_data=hist,
                        current_holdings=pf.holdings,
                        current_prices=current_prices,
                    )
                else:
                    existing_val = pf.holdings.get(t, 0) * px
                    rem_target = max(0.0, target_equal_wt - existing_val)
                    shares = int(min(avail_cash, rem_target) / exec_px)

                if pos_mult < 1.0 and shares > 0:
                    shares = int(shares * pos_mult)

                if shares <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, shares)

                if use_risk_manager:
                    ok, _ = risk_mgr.validate_trade(
                        t, "BUY", shares, exec_px, pf.holdings, current_prices, pf.cash, portfolio_value
                    )
                    if not ok:
                        continue

                if pf.record_trade(date_str, t, "BUY", exec_px, shares, current_prices, last_known, score=score):
                    avail_cash = pf.cash - MIN_CASH_BUFFER

        pf.record_eod_value(date_str, current_prices, last_known)

    return pf


def precompute_ml_features(data_dict: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Generate causal technical features ONCE per ticker (proven prefix-invariant)."""
    print("Precomputing causal ML features for universe...")
    feat_map = {}
    for t, df in data_dict.items():
        if t == "SPY" or len(df) < 250:
            continue
        f = generate_features(df, include_target=False, drop_na=False)
        for h in HORIZONS:
            f[f"Target_{h}"] = (f["Close"] / f["Close"].shift(h) - 1.0).shift(-h)
        f = f.replace([np.inf, -np.inf], np.nan)
        feat_map[t] = f
    print(f"  Precomputed ML features for {len(feat_map)} tickers")
    return feat_map


def train_pit_ml_ensemble(feat_map: Dict[str, pd.DataFrame], cutoff_date: pd.Timestamp) -> dict:
    """
    Train multi-horizon XGBoost ensemble strictly on data where BOTH features AND
    forward target are fully realized BEFORE cutoff_date (zero leakage).
    """
    ensemble = {"models": {}, "selected_features": {}, "weights": HORIZON_WEIGHTS}
    for h in HORIZONS:
        # Strict purge: target at t uses Close[t+h], so only include rows whose
        # t + h trading days is strictly < cutoff_date (conservative calendar buffer: h*2 + 2 days)
        rows = []
        for t, f in feat_map.items():
            sub = f.loc[f.index < cutoff_date]
            if len(sub) <= h + 5:
                continue
            # Drop last `h` trading bars before cutoff_date so forward target never peeks >= cutoff_date
            sub = sub.iloc[:-h]
            sub = sub.dropna(subset=FEATURE_COLUMNS + [f"Target_{h}"])
            if not sub.empty:
                rows.append(sub[FEATURE_COLUMNS + [f"Target_{h}"]])
        if not rows:
            continue
        full = pd.concat(rows).sort_index(kind="mergesort")
        X = full[FEATURE_COLUMNS].values
        y = full[f"Target_{h}"].values
        selected = select_features_better_than_noise(X, y, FEATURE_COLUMNS)
        sel_idx = [FEATURE_COLUMNS.index(c) for c in selected]
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        )
        model.fit(X[:, sel_idx], y)
        ensemble["models"][h] = model
        ensemble["selected_features"][h] = selected
    return ensemble


def score_ml_universe_on_date(ensemble: dict, feat_map: Dict[str, pd.DataFrame], date: pd.Timestamp) -> Dict[str, float]:
    tickers = []
    rows_by_h = {h: [] for h in ensemble["models"].keys()}
    valid_tickers_by_h = {h: [] for h in ensemble["models"].keys()}

    for t, f in feat_map.items():
        if date not in f.index:
            continue
        row = f.loc[date]
        for h, feats in ensemble["selected_features"].items():
            vals = row[feats].values.astype(float)
            if not np.isnan(vals).any() and not np.isinf(vals).any():
                rows_by_h[h].append(vals)
                valid_tickers_by_h[h].append(t)

    preds_by_ticker: Dict[str, Dict[int, float]] = {}
    for h, model in ensemble["models"].items():
        if not rows_by_h[h]:
            continue
        X_day = np.vstack(rows_by_h[h])
        raw_preds = model.predict(X_day)
        for t, p in zip(valid_tickers_by_h[h], raw_preds):
            clipped = max(float(p), -0.95)
            daily_p = float(np.clip((1.0 + clipped) ** (1.0 / float(h)) - 1.0, -0.20, 0.20))
            preds_by_ticker.setdefault(t, {})[h] = daily_p

    scores = {}
    for t, h_map in preds_by_ticker.items():
        tot_w = sum(ensemble["weights"][h] for h in h_map.keys())
        if tot_w > 0:
            scores[t] = sum(h_map[h] * (ensemble["weights"][h] / tot_w) for h in h_map.keys())
    return scores


def run_ml_v2(
    data_dict: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
) -> InMemoryLedgerPortfolio:
    print("\n=== Running ml_v2 (Strict PIT Quarterly-Retrained XGBoost Ensemble) ===")
    feat_map = precompute_ml_features(data_dict)
    pf = InMemoryLedgerPortfolio(strategy="ml_v2", start_cash=INITIAL_CASH)
    cost_model = TransactionCostModel()
    risk_mgr = RiskManager(
        RiskLimits(
            max_position_pct=0.15,
            max_sector_pct=0.30,
            min_cash_buffer=MIN_CASH_BUFFER,
            drawdown_warning=0.15,
            drawdown_halt=0.20,
            drawdown_liquidate=0.25,
        )
    )
    dd_ctrl = DrawdownController(warning_threshold=0.15, halt_threshold=0.20, liquidate_threshold=0.25)
    dd_ctrl.update(INITIAL_CASH)

    retrain_quarters = set()
    ensemble = None
    last_known: Dict[str, float] = {}
    universe_tickers = list(feat_map.keys())

    for date in trading_dates:
        date_str = date.strftime("%Y-%m-%d")
        q_key = f"{date.year}-Q{(date.month - 1) // 3 + 1}"
        if q_key not in retrain_quarters:
            print(f"  [ML V2] PIT training ensemble strictly < {date_str} ({q_key})...")
            ensemble = train_pit_ml_ensemble(feat_map, date)
            retrain_quarters.add(q_key)

        current_prices: Dict[str, float] = {}
        for t in universe_tickers:
            df = data_dict[t]
            if date in df.index:
                px = float(df.loc[date, "Close"])
                if pd.notna(px) and px > 0:
                    current_prices[t] = px
                    last_known[t] = px

        portfolio_value = pf.get_portfolio_value(current_prices, last_known)
        dd_ctrl.update(portfolio_value)
        pos_mult = dd_ctrl.get_position_multiplier()

        scores = score_ml_universe_on_date(ensemble, feat_map, date)
        if scores:
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            n = len(sorted_scores)
            n_buy = max(1, int(n * 0.10))
            n_sell = max(1, int(n * 0.10))
            buy_set = {t for t, _ in sorted_scores[:n_buy]}
            sell_set = {t for t, _ in sorted_scores[-n_sell:]}
            signals = {t: ("BUY" if t in buy_set else "SELL" if t in sell_set else "HOLD") for t in scores}
        else:
            signals = {}

        stops = pf.check_stop_losses(current_prices, STOP_LOSS_PCT)
        stop_tickers = {t for t, _, _, _ in stops}
        for t in stop_tickers:
            signals[t] = "SELL"

        if dd_ctrl.should_liquidate() and pf.holdings:
            for t, held in list(pf.holdings.items()):
                if signals.get(t) == "SELL":
                    continue
                trim = held // 2
                px = current_prices.get(t)
                if trim > 0 and px:
                    exec_px, _ = cost_model.calculate_execution_price("SELL", px, trim)
                    pf.record_trade(date_str, t, "SELL", exec_px, trim, current_prices, last_known)

        for t, action in list(signals.items()):
            if action == "SELL" and t in pf.holdings:
                px = current_prices.get(t)
                if px:
                    shares = pf.holdings[t]
                    exec_px, _ = cost_model.calculate_execution_price("SELL", px, shares)
                    pf.record_trade(date_str, t, "SELL", exec_px, shares, current_prices, last_known)

        if pos_mult > 0.0:
            buy_candidates = sorted(
                [(t, scores.get(t, 0.0)) for t, a in signals.items() if a == "BUY" and t not in stop_tickers],
                key=lambda x: x[1],
                reverse=True,
            )
            avail_cash = pf.cash - MIN_CASH_BUFFER
            portfolio_value = pf.get_portfolio_value(current_prices, last_known)
            for t, score in buy_candidates:
                if avail_cash <= 0:
                    break
                px = current_prices.get(t)
                if not px or px <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, 1)
                hist = data_dict[t].loc[:date]
                shares, _ = risk_mgr.calculate_position_size(
                    ticker=t,
                    current_price=exec_px,
                    available_cash=avail_cash,
                    portfolio_value=portfolio_value,
                    historical_data=hist,
                    current_holdings=pf.holdings,
                    current_prices=current_prices,
                )
                if pos_mult < 1.0 and shares > 0:
                    shares = int(shares * pos_mult)
                if shares <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, shares)
                ok, _ = risk_mgr.validate_trade(
                    t, "BUY", shares, exec_px, pf.holdings, current_prices, pf.cash, portfolio_value
                )
                if not ok:
                    continue
                if pf.record_trade(date_str, t, "BUY", exec_px, shares, current_prices, last_known, score=score):
                    avail_cash = pf.cash - MIN_CASH_BUFFER

        pf.record_eod_value(date_str, current_prices, last_known)

    return pf


def run_lstm_v2(
    data_dict: Dict[str, pd.DataFrame],
    trading_dates: List[pd.Timestamp],
    sequence_length: int = 60,
) -> InMemoryLedgerPortfolio:
    print("\n=== Running lstm_v2 (Strict PIT Chronological Non-Overlapping Threshold Model) ===")
    feat_map: Dict[str, pd.DataFrame] = {}
    target_map: Dict[str, pd.Series] = {}
    for t, df in data_dict.items():
        if t == "SPY" or len(df) < sequence_length + 120:
            continue
        f = generate_lstm_features(df)
        if len(f) < sequence_length + 10:
            continue
        feat_map[t] = f
        target_map[t] = create_pit_target(df, horizon=1, sigma_multiplier=2.0, lookback=60)
    print(f"  Precomputed LSTM features for {len(feat_map)} tickers")

    def _train_pit_threshold(cutoff_date: pd.Timestamp):
        X_all, y_all, d_all = [], [], []
        for t, f in feat_map.items():
            sub_f = f.loc[f.index < cutoff_date]
            if len(sub_f) < sequence_length + 2:
                continue
            # Exclude final bar before cutoff so 1-day forward label never touches cutoff_date
            sub_f = sub_f.iloc[:-1]
            X, y, seq_dates = create_sequences(
                sub_f, target_map[t], sequence_length=sequence_length, step_size=sequence_length, return_dates=True
            )
            if len(X) > 0:
                X_all.append(X)
                y_all.append(y)
                d_all.append(pd.to_datetime(seq_dates).values)
        X_all = np.concatenate(X_all, axis=0)
        y_all = np.concatenate(y_all, axis=0)
        d_all = np.concatenate(d_all, axis=0)
        order = np.argsort(d_all, kind="mergesort")
        X_all = X_all[order]
        y_all = y_all[order]

        X_flat = X_all.reshape(X_all.shape[0], -1)
        model = build_xgb_threshold_model()
        model.fit(X_flat, y_all, verbose=False)
        return model

    pf = InMemoryLedgerPortfolio(strategy="lstm_v2", start_cash=INITIAL_CASH)
    cost_model = TransactionCostModel()
    risk_mgr = RiskManager(
        RiskLimits(
            max_position_pct=0.15,
            max_sector_pct=0.30,
            min_cash_buffer=MIN_CASH_BUFFER,
            drawdown_warning=0.15,
            drawdown_halt=0.20,
            drawdown_liquidate=0.25,
        )
    )
    dd_ctrl = DrawdownController(warning_threshold=0.15, halt_threshold=0.20, liquidate_threshold=0.25)
    dd_ctrl.update(INITIAL_CASH)

    retrain_quarters = set()
    model = None
    last_known: Dict[str, float] = {}
    universe_tickers = list(feat_map.keys())

    # Pre-build date-position lookup for O(1) sequence extraction per ticker
    date_pos = {t: {dt: idx for idx, dt in enumerate(f.index)} for t, f in feat_map.items()}
    feat_vals = {t: f[LSTM_FEATURES].values for t, f in feat_map.items()}

    for date in trading_dates:
        date_str = date.strftime("%Y-%m-%d")
        q_key = f"{date.year}-Q{(date.month - 1) // 3 + 1}"
        if q_key not in retrain_quarters:
            print(f"  [LSTM V2] PIT training threshold model strictly < {date_str} ({q_key})...")
            model = _train_pit_threshold(date)
            retrain_quarters.add(q_key)

        current_prices: Dict[str, float] = {}
        day_seqs = []
        day_tickers = []
        for t in universe_tickers:
            df = data_dict[t]
            if date in df.index:
                px = float(df.loc[date, "Close"])
                if pd.notna(px) and px > 0:
                    current_prices[t] = px
                    last_known[t] = px
            pos = date_pos[t].get(date)
            if pos is not None and pos >= sequence_length - 1:
                seq = feat_vals[t][pos - sequence_length + 1 : pos + 1]
                if not np.isnan(seq).any():
                    day_seqs.append(seq.reshape(-1))
                    day_tickers.append(t)

        portfolio_value = pf.get_portfolio_value(current_prices, last_known)
        dd_ctrl.update(portfolio_value)
        pos_mult = dd_ctrl.get_position_multiplier()

        scores = {}
        if day_seqs:
            probs = model.predict_proba(np.vstack(day_seqs))[:, 1]
            for t, prob in zip(day_tickers, probs):
                p = float(prob)
                unc = 0.5 - abs(p - 0.5)
                scores[t] = p * max(0.0, 1.0 - unc)

        if scores:
            sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            n = len(sorted_scores)
            # Match LSTMStrategy.generate_signals default: top 2% / bottom 2% (~10 stocks)
            n_buy = max(1, int(n * 0.02))
            n_sell = max(1, int(n * 0.02))
            buy_set = {t for t, _ in sorted_scores[:n_buy]}
            sell_set = {t for t, _ in sorted_scores[-n_sell:]}
            signals = {t: ("BUY" if t in buy_set else "SELL" if t in sell_set else "HOLD") for t in scores}
        else:
            signals = {}

        stops = pf.check_stop_losses(current_prices, STOP_LOSS_PCT)
        stop_tickers = {t for t, _, _, _ in stops}
        for t in stop_tickers:
            signals[t] = "SELL"

        if dd_ctrl.should_liquidate() and pf.holdings:
            for t, held in list(pf.holdings.items()):
                if signals.get(t) == "SELL":
                    continue
                trim = held // 2
                px = current_prices.get(t)
                if trim > 0 and px:
                    exec_px, _ = cost_model.calculate_execution_price("SELL", px, trim)
                    pf.record_trade(date_str, t, "SELL", exec_px, trim, current_prices, last_known)

        for t, action in list(signals.items()):
            if action == "SELL" and t in pf.holdings:
                px = current_prices.get(t)
                if px:
                    shares = pf.holdings[t]
                    exec_px, _ = cost_model.calculate_execution_price("SELL", px, shares)
                    pf.record_trade(date_str, t, "SELL", exec_px, shares, current_prices, last_known)

        if pos_mult > 0.0:
            buy_candidates = sorted(
                [(t, scores.get(t, 0.0)) for t, a in signals.items() if a == "BUY" and t not in stop_tickers],
                key=lambda x: x[1],
                reverse=True,
            )
            avail_cash = pf.cash - MIN_CASH_BUFFER
            portfolio_value = pf.get_portfolio_value(current_prices, last_known)
            for t, score in buy_candidates:
                if avail_cash <= 0:
                    break
                px = current_prices.get(t)
                if not px or px <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, 1)
                hist = data_dict[t].loc[:date]
                shares, _ = risk_mgr.calculate_position_size(
                    ticker=t,
                    current_price=exec_px,
                    available_cash=avail_cash,
                    portfolio_value=portfolio_value,
                    historical_data=hist,
                    current_holdings=pf.holdings,
                    current_prices=current_prices,
                )
                if pos_mult < 1.0 and shares > 0:
                    shares = int(shares * pos_mult)
                if shares <= 0:
                    continue
                exec_px, _ = cost_model.calculate_execution_price("BUY", px, shares)
                ok, _ = risk_mgr.validate_trade(
                    t, "BUY", shares, exec_px, pf.holdings, current_prices, pf.cash, portfolio_value
                )
                if not ok:
                    continue
                if pf.record_trade(date_str, t, "BUY", exec_px, shares, current_prices, last_known, score=score):
                    avail_cash = pf.cash - MIN_CASH_BUFFER

        pf.record_eod_value(date_str, current_prices, last_known)

    return pf


def compute_ledger_scorecard(df: pd.DataFrame, label: str) -> dict:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    val_rows = df[(df["ticker"] == "PORTFOLIO") & (df["action"] == "VALUE")].sort_values("date", kind="mergesort")
    val_rows = val_rows.drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)

    series = val_rows.set_index("date")["total_value"].astype(float)
    start_val = INITIAL_CASH
    end_val = float(series.iloc[-1])
    total_ret = (end_val / start_val - 1.0) * 100.0
    days = (series.index[-1] - series.index[0]).days
    cagr = ((end_val / start_val) ** (365.25 / max(days, 1)) - 1.0) * 100.0

    daily_ret = series.pct_change().dropna()
    ann_vol = float(daily_ret.std() * np.sqrt(252) * 100.0) if len(daily_ret) > 1 else 0.0
    sharpe = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252)) if len(daily_ret) > 1 and daily_ret.std() > 0 else 0.0
    downside = daily_ret[daily_ret < 0]
    sortino = float((daily_ret.mean() / downside.std()) * np.sqrt(252)) if len(downside) > 1 and downside.std() > 0 else 0.0

    cummax = series.cummax()
    dd = (series - cummax) / cummax
    max_dd_pct = float(dd.min() * 100.0)
    peak_date = series.idxmax().strftime("%Y-%m-%d")
    peak_val = float(series.max())
    trough_after_peak = series.loc[series.idxmax():].min()
    dd_from_peak = float((trough_after_peak / peak_val - 1.0) * 100.0)

    # Sub-periods: Oct 2025 -> Jun 18 2026 vs Jun 18 2026 -> Dec 11 2026
    mid_ts = pd.Timestamp("2026-06-18")
    pre = series.loc[series.index <= mid_ts]
    mid_val = float(pre.iloc[-1]) if not pre.empty else start_val
    ret_phase1 = (mid_val / start_val - 1.0) * 100.0
    ret_phase2 = (end_val / mid_val - 1.0) * 100.0 if mid_val > 0 else 0.0

    holdings, cash = compute_cash_and_holdings_from_df(df, default_cash=INITIAL_CASH)
    trades = df[(df["ticker"] != "CASH") & (df["ticker"] != "PORTFOLIO") & (df["action"].isin(["BUY", "SELL"]))].sort_values("date", kind="mergesort")
    buys = int((trades["action"] == "BUY").sum())
    sells = int((trades["action"] == "SELL").sum())
    last_trade = trades["date"].iloc[-1].strftime("%Y-%m-%d") if not trades.empty else "None"

    # Monthly returns
    monthly = series.resample("ME").last()
    monthly_rets = {}
    prev_v = start_val
    for dt, mv in monthly.items():
        monthly_rets[dt.strftime("%Y-%m")] = round((float(mv) / prev_v - 1.0) * 100.0, 2)
        prev_v = float(mv)

    return {
        "label": label,
        "start_date": series.index[0].strftime("%Y-%m-%d"),
        "end_date": series.index[-1].strftime("%Y-%m-%d"),
        "final_value": round(end_val, 2),
        "total_return_pct": round(total_ret, 2),
        "cagr_pct": round(cagr, 2),
        "ann_vol_pct": round(ann_vol, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "peak_date": peak_date,
        "peak_value": round(peak_val, 2),
        "dd_from_peak_pct": round(dd_from_peak, 2),
        "mid_2026_06_18_value": round(mid_val, 2),
        "phase1_oct25_jun26_pct": round(ret_phase1, 2),
        "phase2_jun26_dec26_pct": round(ret_phase2, 2),
        "final_cash": round(float(cash), 2),
        "invested_pct": round(max(0.0, (1.0 - float(cash) / end_val) * 100.0), 1) if end_val > 0 else 0.0,
        "final_positions": len(holdings),
        "final_holdings": dict(sorted(holdings.items())),
        "total_trades": buys + sells,
        "buys": buys,
        "sells": sells,
        "last_trade_date": last_trade,
        "monthly_returns_pct": monthly_rets,
    }


def main():
    parser = argparse.ArgumentParser(description="Run V2 leak-free replay and compare against V1 ledgers")
    parser.add_argument("--db", required=True, help="Path to SQLite market.db")
    parser.add_argument("--out-dir", default="results/v2_comparison", help="Output directory for V2 ledgers and metrics")
    args = parser.parse_args()

    tickers_path = os.path.join(REPO_ROOT, "data", "sp500_tickers.txt")
    with open(tickers_path) as f:
        tickers = [line.strip() for line in f if line.strip()]

    data_dict = load_market_data(args.db, tickers, min_date="2018-01-01")
    # Derive market trading calendar from SPY if present, else AAPL / union of dates
    if "SPY" in data_dict:
        cal_index = data_dict["SPY"].index
    elif "AAPL" in data_dict:
        cal_index = data_dict["AAPL"].index
    else:
        cal_index = pd.DatetimeIndex(sorted(set().union(*(df.index for df in data_dict.values()))))
    trading_dates = list(cal_index[(cal_index >= START_DATE) & (cal_index <= END_DATE)])
    print(f"Replay window: {trading_dates[0].strftime('%Y-%m-%d')} to {trading_dates[-1].strftime('%Y-%m-%d')} ({len(trading_dates)} trading days)")

    ledgers_out = os.path.join(args.out_dir, "ledgers_v2")
    os.makedirs(ledgers_out, exist_ok=True)

    # 1. Run V2 Momentum (production RiskManager + persisted DrawdownController + monthly Top-10 + daily stop-loss)
    mom_v2 = run_momentum_v2(data_dict, trading_dates, use_drawdown_control=True, use_risk_manager=True, strategy_label="momentum_v2")
    mom_v2.save_csv(os.path.join(ledgers_out, "ledger_momentum_v2.csv"))

    # 1b. Run V2 Momentum Attribution Variant (Equal-weight Top-10 + daily 15% stop-loss, no DrawdownController halt)
    mom_v2_eq = run_momentum_v2(data_dict, trading_dates, use_drawdown_control=False, use_risk_manager=False, strategy_label="momentum_v2_equal_wt")
    mom_v2_eq.save_csv(os.path.join(ledgers_out, "ledger_momentum_v2_equal_wt.csv"))

    # 2. Run V2 ML (Strict PIT quarterly-retrained XGBoost ensemble + fixed cash/risk/drawdown)
    ml_v2 = run_ml_v2(data_dict, trading_dates)
    ml_v2.save_csv(os.path.join(ledgers_out, "ledger_ml_v2.csv"))

    # 3. Run V2 LSTM (Strict PIT chronological non-overlapping threshold model + fixed cash/risk/drawdown)
    lstm_v2 = run_lstm_v2(data_dict, trading_dates)
    lstm_v2.save_csv(os.path.join(ledgers_out, "ledger_lstm_v2.csv"))

    # 4. Score V1 untouched ledgers vs V2 ledgers vs SPY
    v1_ledgers = {
        "momentum_v1": os.path.join(REPO_ROOT, "data", "ledgers", "ledger_momentum.csv"),
        "ml_v1": os.path.join(REPO_ROOT, "data", "ledgers", "ledger_ml.csv"),
        "lstm_v1": os.path.join(REPO_ROOT, "data", "ledgers", "ledger_lstm.csv"),
    }

    report = {}
    for k, p in v1_ledgers.items():
        report[k] = compute_ledger_scorecard(pd.read_csv(p), k)

    report["momentum_v2"] = compute_ledger_scorecard(mom_v2.to_dataframe(), "momentum_v2")
    report["momentum_v2_equal_wt"] = compute_ledger_scorecard(mom_v2_eq.to_dataframe(), "momentum_v2_equal_wt")
    report["ml_v2"] = compute_ledger_scorecard(ml_v2.to_dataframe(), "ml_v2")
    report["lstm_v2"] = compute_ledger_scorecard(lstm_v2.to_dataframe(), "lstm_v2")

    # SPY benchmark over exact trading_dates (from market.db if present, else data/spy_benchmark.json)
    if "SPY" in data_dict:
        spy_sub = data_dict["SPY"].loc[trading_dates, "Adj Close"]
        spy_series = (spy_sub / spy_sub.iloc[0]) * INITIAL_CASH
    else:
        spy_json_path = os.path.join(REPO_ROOT, "data", "spy_benchmark.json")
        with open(spy_json_path) as f:
            spy_json = json.load(f)
        spy_hist = pd.DataFrame(spy_json["portfolio_history"], columns=["date", "value"])
        spy_hist["date"] = pd.to_datetime(spy_hist["date"])
        spy_hist = spy_hist.drop_duplicates(subset=["date"], keep="last").set_index("date").sort_index()
        spy_series = spy_hist["value"].reindex(trading_dates).ffill().dropna()
        if not spy_series.empty and spy_series.iloc[0] > 0:
            spy_series = (spy_series / spy_series.iloc[0]) * INITIAL_CASH
    spy_ret = spy_series.pct_change().dropna()
    spy_dd = ((spy_series - spy_series.cummax()) / spy_series.cummax()).min() * 100.0
    report["spy_benchmark"] = {
        "label": "SPY Benchmark",
        "final_value": round(float(spy_series.iloc[-1]), 2),
        "total_return_pct": round(float((spy_series.iloc[-1] / INITIAL_CASH - 1.0) * 100.0), 2),
        "sharpe": round(float((spy_ret.mean() / spy_ret.std()) * np.sqrt(252)), 2),
        "max_drawdown_pct": round(float(spy_dd), 2),
    }

    metrics_path = os.path.join(args.out_dir, "v1_vs_v2_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 90)
    print("V1 (LIVE UNTOUCHED) vs V2 (FIXED & LEAK-FREE) SUMMARY (2025-10-01 to 2026-12-11)")
    print("=" * 90)
    header = f"{'Strategy':<22} {'Final $':>10} {'Return':>9} {'Sharpe':>7} {'MaxDD':>8} {'Peak $':>10} {'Trades':>7} {'Cash $':>9} {'Pos':>4}"
    print(header)
    print("-" * len(header))
    for key in ["momentum_v1", "momentum_v2", "momentum_v2_equal_wt", "ml_v1", "ml_v2", "lstm_v1", "lstm_v2"]:
        m = report[key]
        print(
            f"{key:<22} ${m['final_value']:>9,.2f} {m['total_return_pct']:>+8.2f}% "
            f"{m['sharpe']:>7.2f} {m['max_drawdown_pct']:>7.1f}% ${m['peak_value']:>9,.2f} "
            f"{m['total_trades']:>7d} ${m['final_cash']:>8,.2f} {m['final_positions']:>4d}"
        )
    s = report["spy_benchmark"]
    print(f"{'SPY Benchmark':<22} ${s['final_value']:>9,.2f} {s['total_return_pct']:>+8.2f}% {s['sharpe']:>7.2f} {s['max_drawdown_pct']:>7.1f}%")
    print(f"\nSaved full metrics to {metrics_path}")


if __name__ == "__main__":
    main()
