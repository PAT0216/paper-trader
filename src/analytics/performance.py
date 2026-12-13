"""
Institutional Performance, Risk, and Statistical Attribution Analytics.

Pure NumPy/Pandas/stdlib implementation (zero SciPy dependency) so it runs
identically across Streamlit Cloud, GitHub Actions, AWS Lambda, and local dev.
"""

from collections import deque
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

RF_ANNUAL_DEFAULT = 0.04
TRADING_DAYS_PER_YEAR = 252.0


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _two_sided_t_pval(t_stat: float, df: int) -> float:
    """Accurate two-sided Student-t p-value using stdlib math only."""
    if not math.isfinite(t_stat):
        return 1.0
    a = abs(t_stat)
    if df <= 0:
        return 1.0
    if df >= 60:
        # Cornish-Fisher / Hill-style normal approximation is accurate to <1e-4 for df >= 60
        z = a * (1.0 - 1.0 / (4.0 * df)) / math.sqrt(1.0 + (a * a) / (2.0 * df))
        return max(0.0, min(1.0, math.erfc(z / math.sqrt(2.0))))
    # Direct numerical integration of Student-t PDF on [0, |t|] via composite Simpson's rule
    log_c = (
        math.lgamma(0.5 * (df + 1.0))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    c = math.exp(log_c)
    n_steps = 200
    h = a / n_steps
    if h == 0.0:
        return 1.0

    def pdf(x: float) -> float:
        return c * ((1.0 + (x * x) / df) ** (-0.5 * (df + 1.0)))

    total = pdf(0.0) + pdf(a)
    for i in range(1, n_steps):
        w = 4.0 if i % 2 == 1 else 2.0
        total += w * pdf(i * h)
    integral = total * h / 3.0
    return max(0.0, min(1.0, 1.0 - 2.0 * integral))


def extract_value_series(df: pd.DataFrame) -> pd.Series:
    """Extract chronologically sorted daily portfolio NAV series from a ledger DataFrame."""
    if df is None or df.empty or "date" not in df.columns:
        return pd.Series(dtype=float)

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work = work.dropna(subset=["date"])

    if "ticker" in work.columns and "action" in work.columns:
        val_rows = work[(work["ticker"] == "PORTFOLIO") & (work["action"] == "VALUE")]
        if not val_rows.empty:
            work = val_rows

    work = work.sort_values("date", kind="mergesort")
    work = work.drop_duplicates(subset=["date"], keep="last")
    series = pd.Series(
        work["total_value"].astype(float).values,
        index=pd.DatetimeIndex(work["date"].values),
        name="nav",
    )
    return series.dropna().sort_index()


def align_nav_frame(
    strategy_series: Dict[str, pd.Series],
    spy_series: Optional[pd.Series] = None,
    timeframe: str = "ALL",
) -> pd.DataFrame:
    """
    Align strategy NAV series (and optional SPY benchmark) on common dates
    and slice to the requested evaluation window.
    """
    cols: Dict[str, pd.Series] = {}
    for k, s in strategy_series.items():
        if s is not None and not s.empty:
            cols[k] = s.sort_index()

    if not cols:
        return pd.DataFrame()

    df = pd.DataFrame(cols).sort_index()
    # Forward-fill occasional single-day calendar gaps across strategies (never bfill)
    df = df.ffill().dropna()
    if df.empty:
        return df

    if spy_series is not None and not spy_series.empty:
        spy_clean = spy_series.sort_index()
        spy_clean = spy_clean[~spy_clean.index.duplicated(keep="last")]
        full_range = pd.date_range(
            start=min(df.index.min(), spy_clean.index.min()),
            end=df.index.max(),
            freq="D",
        )
        spy_aligned = spy_clean.reindex(full_range).ffill().reindex(df.index)
        df["SPY"] = spy_aligned
        df = df.dropna()

    if df.empty:
        return df

    end_dt = df.index.max()
    tf = (timeframe or "ALL").upper()
    if tf == "1M":
        start_dt = end_dt - pd.DateOffset(months=1)
    elif tf == "3M":
        start_dt = end_dt - pd.DateOffset(months=3)
    elif tf == "6M":
        start_dt = end_dt - pd.DateOffset(months=6)
    elif tf == "YTD":
        start_dt = pd.Timestamp(year=end_dt.year, month=1, day=1)
    elif tf == "1Y":
        start_dt = end_dt - pd.DateOffset(years=1)
    else:
        start_dt = df.index.min()

    sliced = df[df.index >= start_dt]
    if len(sliced) < 2:
        sliced = df
    return sliced


def newey_west_ols(
    y: np.ndarray, X: np.ndarray, max_lags: int = 5
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """OLS with Newey-West HAC covariance matrix (Bartlett kernel)."""
    n, k = X.shape
    if n <= k + 1:
        zeros = np.zeros(k, dtype=float)
        ones = np.ones(k, dtype=float)
        return zeros, zeros, zeros, ones, 0.0

    lags = min(max_lags, max(1, n // 5))
    XtX = X.T @ X
    try:
        XtX_inv = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        XtX_inv = np.linalg.pinv(XtX)

    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta

    Xu = X * resid[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        w = 1.0 - lag / (lags + 1.0)
        gamma = Xu[lag:].T @ Xu[:-lag]
        S += w * (gamma + gamma.T)

    cov_hac = (n / float(n - k)) * (XtX_inv @ S @ XtX_inv)
    diag = np.maximum(np.diag(cov_hac), 1e-18)
    se_hac = np.sqrt(diag)
    t_stats = beta / se_hac
    p_vals = np.array([_two_sided_t_pval(float(t), n - k) for t in t_stats], dtype=float)

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return beta, se_hac, t_stats, p_vals, r2


def _sample_skew_kurt(x: np.ndarray) -> Tuple[float, float]:
    """Sample skewness and Pearson kurtosis (normal = 3.0) without SciPy."""
    n = len(x)
    if n < 4:
        return 0.0, 3.0
    mu = float(np.mean(x))
    diff = x - mu
    m2 = float(np.mean(diff ** 2))
    if m2 <= 1e-18:
        return 0.0, 3.0
    m3 = float(np.mean(diff ** 3))
    m4 = float(np.mean(diff ** 4))
    skew = m3 / (m2 ** 1.5)
    kurt = m4 / (m2 ** 2)
    return skew, kurt


def compute_psr_and_mintrl(
    returns: np.ndarray,
    benchmark_sr_annual: float = 0.0,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> Tuple[float, float, float]:
    """
    Bailey & Lopez de Prado (2012) Probabilistic Sharpe Ratio (PSR)
    and Minimum Track Record Length (MinTRL in years) at 95% confidence.
    """
    n = len(returns)
    if n < 5:
        return 0.0, 0.5, float("inf")

    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    ex = returns - rf_daily
    sd = float(np.std(ex, ddof=1))
    if sd <= 1e-12:
        return 0.0, 0.5, float("inf")

    sr_daily = float(np.mean(ex)) / sd
    sr_annual = sr_daily * math.sqrt(TRADING_DAYS_PER_YEAR)
    sr_bench_daily = benchmark_sr_annual / math.sqrt(TRADING_DAYS_PER_YEAR)

    skew, kurt = _sample_skew_kurt(ex)
    denom_var = max(
        1e-12,
        1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2),
    )
    z = (sr_daily - sr_bench_daily) * math.sqrt(n - 1.0) / math.sqrt(denom_var)
    psr = _norm_cdf(z)

    if sr_daily <= sr_bench_daily:
        mintrl_years = float("inf")
    else:
        z_95 = 1.6448536269514722
        n_req = 1.0 + denom_var * ((z_95 / (sr_daily - sr_bench_daily)) ** 2)
        mintrl_years = n_req / TRADING_DAYS_PER_YEAR
    return sr_annual, psr, mintrl_years


def compute_drawdown_series(nav_series: pd.Series) -> pd.Series:
    """Compute underwater percentage drawdown series (<= 0)."""
    if nav_series is None or nav_series.empty:
        return pd.Series(dtype=float)
    peak = nav_series.cummax()
    dd = ((nav_series / peak) - 1.0) * 100.0
    return dd


def compute_strategy_metrics(
    nav_series: pd.Series,
    spy_series: Optional[pd.Series] = None,
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> dict:
    """Compute complete institutional tearsheet metrics for a single NAV series."""
    clean = nav_series.dropna().sort_index()
    if len(clean) < 2:
        return {}

    rets = clean.pct_change().dropna()
    r = rets.values.astype(float)
    n_days = len(r)
    years = n_days / TRADING_DAYS_PER_YEAR
    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR

    start_nav = float(clean.iloc[0])
    end_nav = float(clean.iloc[-1])
    cum_ret = (end_nav / start_nav - 1.0) if start_nav > 0 else 0.0
    cagr = ((end_nav / start_nav) ** (TRADING_DAYS_PER_YEAR / n_days) - 1.0) if (start_nav > 0 and n_days > 0) else 0.0

    ann_vol = float(np.std(r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR)) if n_days > 1 else 0.0
    ex = r - rf_daily
    sharpe = (float(np.mean(ex)) / float(np.std(ex, ddof=1)) * math.sqrt(TRADING_DAYS_PER_YEAR)) if (n_days > 1 and np.std(ex, ddof=1) > 1e-12) else 0.0

    downside = np.minimum(ex, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside ** 2))) * math.sqrt(TRADING_DAYS_PER_YEAR)
    sortino = (float(np.mean(ex)) * TRADING_DAYS_PER_YEAR / downside_dev) if downside_dev > 1e-12 else 0.0

    dd_series = compute_drawdown_series(clean)
    max_dd_pct = float(dd_series.min()) if not dd_series.empty else 0.0
    calmar = (cagr * 100.0 / abs(max_dd_pct)) if max_dd_pct < -1e-6 else 0.0

    out = {
        "start_date": clean.index[0].strftime("%Y-%m-%d"),
        "end_date": clean.index[-1].strftime("%Y-%m-%d"),
        "n_days": n_days,
        "years": round(years, 2),
        "cagr_is_annualized_reliable": n_days >= 180,
        "start_nav": round(start_nav, 2),
        "end_nav": round(end_nav, 2),
        "cum_return_pct": round(cum_ret * 100.0, 2),
        "cagr_pct": round(cagr * 100.0, 2),
        "ann_vol_pct": round(ann_vol * 100.0, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "calmar": round(calmar, 2),
        "capm_alpha_ann_pct": None,
        "capm_alpha_se_ann_pct": None,
        "capm_alpha_tstat": None,
        "capm_alpha_pval": None,
        "capm_beta": None,
        "capm_beta_se": None,
        "capm_r2": None,
        "corr_spy": None,
        "excess_cum_pct": None,
        "excess_cagr_pct": None,
        "tracking_error_pct": None,
        "info_ratio": None,
        "psr_vs_spy": None,
        "mintrl_years_vs_spy": None,
    }

    if spy_series is not None and not spy_series.empty:
        aligned = pd.DataFrame({"p": clean, "m": spy_series}).dropna()
        if len(aligned) >= 6:
            ar = aligned.pct_change().dropna()
            rp = ar["p"].values.astype(float)
            rm = ar["m"].values.astype(float)
            n_al = len(rp)

            spy_cum = (float(aligned["m"].iloc[-1]) / float(aligned["m"].iloc[0]) - 1.0) * 100.0
            spy_cagr = ((float(aligned["m"].iloc[-1]) / float(aligned["m"].iloc[0])) ** (TRADING_DAYS_PER_YEAR / n_al) - 1.0) * 100.0
            spy_sr, _, _ = compute_psr_and_mintrl(rm, 0.0, rf_annual=rf_annual)

            X = np.column_stack([np.ones(n_al), rm - rf_daily])
            beta, se, t_st, p_v, r2 = newey_west_ols(rp - rf_daily, X, max_lags=5)

            active = rp - rm
            te = float(np.std(active, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))
            ir = float((np.mean(active) * TRADING_DAYS_PER_YEAR) / te) if te > 1e-12 else 0.0
            corr = float(np.corrcoef(rp, rm)[0, 1]) if (np.std(rp) > 0 and np.std(rm) > 0) else 0.0

            _, psr_spy, mintrl_spy = compute_psr_and_mintrl(rp, spy_sr, rf_annual=rf_annual)

            out.update({
                "capm_alpha_ann_pct": round(float(beta[0] * TRADING_DAYS_PER_YEAR * 100.0), 2),
                "capm_alpha_se_ann_pct": round(float(se[0] * TRADING_DAYS_PER_YEAR * 100.0), 2),
                "capm_alpha_tstat": round(float(t_st[0]), 2),
                "capm_alpha_pval": round(float(p_v[0]), 4),
                "capm_beta": round(float(beta[1]), 2),
                "capm_beta_se": round(float(se[1]), 2),
                "capm_r2": round(float(r2), 3),
                "corr_spy": round(corr, 3),
                "excess_cum_pct": round(out["cum_return_pct"] - spy_cum, 2),
                "excess_cagr_pct": round(out["cagr_pct"] - spy_cagr, 2),
                "tracking_error_pct": round(te * 100.0, 2),
                "info_ratio": round(ir, 2),
                "psr_vs_spy": round(psr_spy * 100.0, 1),
                "mintrl_years_vs_spy": round(mintrl_spy, 1) if math.isfinite(mintrl_spy) else None,
            })

    return out


def compute_two_factor_attribution(
    nav_df: pd.DataFrame,
    target_col: str,
    spy_col: str = "SPY",
    mom_col: str = "momentum",
    rf_annual: float = RF_ANNUAL_DEFAULT,
) -> Optional[dict]:
    """Regress target strategy excess returns on SPY + Momentum excess returns."""
    if not {target_col, spy_col, mom_col}.issubset(nav_df.columns):
        return None
    rets = nav_df[[target_col, spy_col, mom_col]].pct_change().dropna()
    if len(rets) < 10:
        return None

    rf_daily = rf_annual / TRADING_DAYS_PER_YEAR
    y = rets[target_col].values.astype(float) - rf_daily
    x_spy = rets[spy_col].values.astype(float) - rf_daily
    x_mom = rets[mom_col].values.astype(float) - rf_daily
    X = np.column_stack([np.ones(len(y)), x_spy, x_mom])

    b, se, t_st, p_v, r2 = newey_west_ols(y, X, max_lags=5)
    corr_mom = float(np.corrcoef(rets[target_col].values, rets[mom_col].values)[0, 1])
    return {
        "alpha_ann_pct": round(float(b[0] * TRADING_DAYS_PER_YEAR * 100.0), 2),
        "alpha_tstat": round(float(t_st[0]), 2),
        "alpha_pval": round(float(p_v[0]), 4),
        "beta_spy": round(float(b[1]), 2),
        "beta_spy_tstat": round(float(t_st[1]), 2),
        "beta_mom": round(float(b[2]), 2),
        "beta_mom_tstat": round(float(t_st[2]), 2),
        "beta_mom_pval": round(float(p_v[2]), 4),
        "r2": round(float(r2), 3),
        "corr_momentum": round(corr_mom, 3),
    }


def compute_equal_weight_blend_series(
    nav_df: pd.DataFrame, strategy_cols: List[str], initial_nav: float = 10000.0
) -> pd.Series:
    """Daily rebalanced equal-weight composite NAV curve across selected strategies."""
    present = [c for c in strategy_cols if c in nav_df.columns]
    if len(present) < 2 or len(nav_df) < 2:
        return pd.Series(dtype=float)
    rets = nav_df[present].pct_change().dropna()
    blend_r = rets.mean(axis=1)
    nav = pd.Series(index=nav_df.index, dtype=float)
    nav.iloc[0] = initial_nav
    nav.iloc[1:] = initial_nav * (1.0 + blend_r).cumprod().values
    return nav


def compute_monthly_returns(nav_series: pd.Series) -> pd.DataFrame:
    """Return Year x Month percentage return table."""
    clean = nav_series.dropna().sort_index()
    if len(clean) < 2:
        return pd.DataFrame()

    # Month-end NAV plus initial baseline before first month
    monthly_end = clean.resample("ME").last().dropna()
    if monthly_end.empty:
        return pd.DataFrame()

    prev_vals = monthly_end.shift(1)
    prev_vals.iloc[0] = clean.iloc[0]
    m_rets = ((monthly_end / prev_vals) - 1.0) * 100.0

    rows = []
    for dt, val in m_rets.items():
        rows.append({"Year": dt.year, "Month": dt.month, "Ret": round(float(val), 2)})
    mdf = pd.DataFrame(rows)
    piv = mdf.pivot(index="Year", columns="Month", values="Ret")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    piv = piv.rename(columns=month_names)
    return piv


def compute_fifo_trade_analytics(
    ledger_df: pd.DataFrame, nav_series: Optional[pd.Series] = None
) -> dict:
    """
    Exact FIFO trade lot matching returning both closed-lot skill stats
    and open-lot cost basis per ticker.
    """
    if ledger_df is None or ledger_df.empty:
        return {"closed_lots": 0, "open_lots": {}}

    df = ledger_df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    trades = df[
        (df["ticker"] != "CASH")
        & (df["ticker"] != "PORTFOLIO")
        & (df["action"].isin(["BUY", "SELL"]))
    ].sort_values("date", kind="mergesort")

    lots: Dict[str, deque] = {}
    closed = []
    total_buy_vol = 0.0
    total_sell_vol = 0.0

    for _, row in trades.iterrows():
        t = str(row["ticker"])
        act = str(row["action"])
        sh = int(row["shares"])
        px = float(row["price"])
        dt = row["date"]
        amt = float(row["amount"]) if "amount" in row and pd.notna(row["amount"]) else sh * px

        if act == "BUY":
            total_buy_vol += abs(amt)
            lots.setdefault(t, deque()).append([sh, px, dt])
        elif act == "SELL":
            total_sell_vol += abs(amt)
            q = lots.get(t)
            rem = sh
            while q and rem > 0:
                lsh, lpx, ldt = q[0]
                matched = min(lsh, rem)
                pnl = (px - lpx) * matched
                ret = (px / lpx - 1.0) if lpx > 0 else 0.0
                hold_days = int((dt - ldt).days) if (pd.notna(dt) and pd.notna(ldt)) else 0
                closed.append({
                    "ticker": t,
                    "shares": matched,
                    "pnl": pnl,
                    "ret": ret,
                    "hold_days": hold_days,
                })
                if lsh <= rem:
                    rem -= lsh
                    q.popleft()
                else:
                    q[0][0] -= rem
                    rem = 0

    open_lots = {}
    for t, q in lots.items():
        tot_sh = sum(item[0] for item in q)
        if tot_sh > 0:
            tot_cost = sum(item[0] * item[1] for item in q)
            first_dt = q[0][2]
            open_lots[t] = {
                "shares": int(tot_sh),
                "avg_cost": round(tot_cost / tot_sh, 2),
                "cost_basis": round(tot_cost, 2),
                "entry_date": first_dt.strftime("%Y-%m-%d") if pd.notna(first_dt) else "",
            }

    avg_nav = float(nav_series.mean()) if (nav_series is not None and not nav_series.empty) else 10000.0
    n_days = max(1, len(nav_series) - 1) if (nav_series is not None and len(nav_series) > 1) else 252
    years = max(n_days / TRADING_DAYS_PER_YEAR, 1.0 / TRADING_DAYS_PER_YEAR)
    ann_turnover_x = ((total_buy_vol + total_sell_vol) / 2.0) / max(avg_nav, 1.0) / years

    result = {
        "total_executions": int(len(trades)),
        "closed_lots": len(closed),
        "ann_turnover_x": round(ann_turnover_x, 2),
        "est_cost_drag_5bps_pct": round(ann_turnover_x * 2.0 * 0.0005 * 100.0, 2),
        "est_cost_drag_20bps_pct": round(ann_turnover_x * 2.0 * 0.0020 * 100.0, 2),
        "open_lots": open_lots,
        "win_rate_pct": None,
        "mean_trade_ret_pct": None,
        "median_trade_ret_pct": None,
        "avg_win_pct": None,
        "avg_loss_pct": None,
        "payoff_ratio": None,
        "profit_factor": None,
        "median_hold_days": None,
    }

    if closed:
        cdf = pd.DataFrame(closed)
        wins = cdf[cdf["pnl"] > 0]
        losses = cdf[cdf["pnl"] <= 0]
        gross_win = float(wins["pnl"].sum())
        gross_loss = abs(float(losses["pnl"].sum()))
        avg_win = float(wins["ret"].mean() * 100.0) if len(wins) else 0.0
        avg_loss = float(losses["ret"].mean() * 100.0) if len(losses) else 0.0
        result.update({
            "win_rate_pct": round(len(wins) / len(cdf) * 100.0, 1),
            "mean_trade_ret_pct": round(float(cdf["ret"].mean() * 100.0), 2),
            "median_trade_ret_pct": round(float(cdf["ret"].median() * 100.0), 2),
            "avg_win_pct": round(avg_win, 1),
            "avg_loss_pct": round(avg_loss, 1),
            "payoff_ratio": round(abs(avg_win / avg_loss), 2) if avg_loss != 0 else None,
            "profit_factor": round(gross_win / gross_loss, 2) if gross_loss > 0 else None,
            "median_hold_days": round(float(cdf["hold_days"].median()), 0),
        })

    return result
