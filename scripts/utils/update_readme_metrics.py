"""
Auto-update the Live Performance table inside README.md from authoritative V2 ledgers.

Invoked automatically by .github/workflows/snapshot_update.yml after daily snapshots
so the README performance block never goes stale.
"""

import json
import os
import sys

import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.analytics.performance import (
    RF_ANNUAL_DEFAULT,
    align_nav_frame,
    compute_equal_weight_blend_series,
    compute_fifo_trade_analytics,
    compute_strategy_metrics,
    extract_value_series,
)

START_MARKER = "<!-- LIVE_METRICS_START -->"
END_MARKER = "<!-- LIVE_METRICS_END -->"


def _fmt_signed(val, suffix="%", decimals=2) -> str:
    if val is None:
        return "--"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}{suffix}"


def _fmt_num(val, decimals=2, suffix="") -> str:
    if val is None:
        return "--"
    return f"{val:.{decimals}f}{suffix}"


def build_live_metrics_markdown(repo_root: str = REPO_ROOT) -> str:
    """Compute live metrics from ledgers and render a Markdown table block."""
    ledgers = {}
    series = {}
    for pid in ["momentum", "ml", "lstm"]:
        path = os.path.join(repo_root, f"data/ledgers/ledger_{pid}.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            ledgers[pid] = df
            series[pid] = extract_value_series(df)

    spy_path = os.path.join(repo_root, "data/spy_benchmark.json")
    spy_series = pd.Series(dtype=float)
    if os.path.exists(spy_path):
        with open(spy_path, "r") as f:
            sb = json.load(f)
        if sb.get("portfolio_history"):
            sdf = pd.DataFrame(sb["portfolio_history"], columns=["date", "value"])
            sdf["date"] = pd.to_datetime(sdf["date"], errors="coerce")
            sdf = sdf.dropna().sort_values("date").drop_duplicates(subset=["date"], keep="last")
            spy_series = pd.Series(sdf["value"].astype(float).values, index=pd.DatetimeIndex(sdf["date"].values), name="SPY")

    nav = align_nav_frame(series, spy_series, timeframe="ALL")
    if nav.empty:
        raise RuntimeError("No aligned ledger data found to compute README metrics.")

    spy_col = nav["SPY"] if "SPY" in nav.columns else None
    metrics = {}
    for pid in ["momentum", "ml", "lstm"]:
        if pid in nav.columns:
            metrics[pid] = compute_strategy_metrics(nav[pid], spy_col, rf_annual=RF_ANNUAL_DEFAULT)
    if spy_col is not None:
        metrics["SPY"] = compute_strategy_metrics(spy_col, None, rf_annual=RF_ANNUAL_DEFAULT)

    blend = compute_equal_weight_blend_series(nav, [p for p in ["momentum", "ml", "lstm"] if p in nav.columns])
    if not blend.empty:
        metrics["blend"] = compute_strategy_metrics(blend, spy_col, rf_annual=RF_ANNUAL_DEFAULT)

    trades = {
        pid: compute_fifo_trade_analytics(ledgers[pid], series.get(pid))
        for pid in ["momentum", "ml", "lstm"]
        if pid in ledgers
    }

    start_fmt = nav.index[0].strftime("%b %d, %Y")
    end_fmt = nav.index[-1].strftime("%b %d, %Y")
    n_days = max(1, len(nav) - 1)
    years = n_days / 252.0

    def mval(k, field):
        return metrics.get(k, {}).get(field)

    def alpha_cell(k):
        a = mval(k, "capm_alpha_ann_pct")
        t = mval(k, "capm_alpha_tstat")
        if a is None or t is None:
            return "--"
        return f"{_fmt_signed(a)} (t={t:.2f})"

    lines = [
        f"### Live Performance ({start_fmt} - {end_fmt} | {n_days} trading days, {years:.2f} yrs)",
        "",
        "| Metric | Momentum (12-1M) | XGBoost ML | LSTM Net | Eq-Wt Blend | SPY Benchmark |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Annualized Return (CAGR)** | **{_fmt_signed(mval('momentum', 'cagr_pct'))}** | **{_fmt_signed(mval('ml', 'cagr_pct'))}** | **{_fmt_signed(mval('lstm', 'cagr_pct'))}** | **{_fmt_signed(mval('blend', 'cagr_pct'))}** | **{_fmt_signed(mval('SPY', 'cagr_pct'))}** |",
        f"| **Cumulative Return** | {_fmt_signed(mval('momentum', 'cum_return_pct'))} | {_fmt_signed(mval('ml', 'cum_return_pct'))} | {_fmt_signed(mval('lstm', 'cum_return_pct'))} | {_fmt_signed(mval('blend', 'cum_return_pct'))} | {_fmt_signed(mval('SPY', 'cum_return_pct'))} |",
        f"| **Excess CAGR vs SPY** | {_fmt_signed(mval('momentum', 'excess_cagr_pct'))} | {_fmt_signed(mval('ml', 'excess_cagr_pct'))} | {_fmt_signed(mval('lstm', 'excess_cagr_pct'))} | {_fmt_signed(mval('blend', 'excess_cagr_pct'))} | -- |",
        f"| **Annualized Volatility** | {_fmt_num(mval('momentum', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('ml', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('lstm', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('blend', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('SPY', 'ann_vol_pct'), 1, '%')} |",
        f"| **Sharpe Ratio (rf = {RF_ANNUAL_DEFAULT * 100:.1f}%)** | {_fmt_num(mval('momentum', 'sharpe'), 2)} | {_fmt_num(mval('ml', 'sharpe'), 2)} | {_fmt_num(mval('lstm', 'sharpe'), 2)} | {_fmt_num(mval('blend', 'sharpe'), 2)} | {_fmt_num(mval('SPY', 'sharpe'), 2)} |",
        f"| **Max Drawdown** | {_fmt_num(mval('momentum', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('ml', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('lstm', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('blend', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('SPY', 'max_drawdown_pct'), 1, '%')} |",
        f"| **CAPM Beta (vs SPY)** | {_fmt_num(mval('momentum', 'capm_beta'), 2)} | {_fmt_num(mval('ml', 'capm_beta'), 2)} | {_fmt_num(mval('lstm', 'capm_beta'), 2)} | {_fmt_num(mval('blend', 'capm_beta'), 2)} | 1.00 |",
        f"| **CAPM Alpha (Ann., HAC t)** | {alpha_cell('momentum')} | {alpha_cell('ml')} | {alpha_cell('lstm')} | {alpha_cell('blend')} | -- |",
        f"| **Annualized Turnover** | {trades['momentum']['ann_turnover_x']:.2f}x | {trades['ml']['ann_turnover_x']:.2f}x | {trades['lstm']['ann_turnover_x']:.2f}x | -- | 0.00x |",
        "",
        f"> *Auto-updated daily by `.github/workflows/snapshot_update.yml` directly from Git-tracked ledgers (`$10,000` initial NAV per book, `5 bps` modeled slippage per side, `rf = {RF_ANNUAL_DEFAULT * 100:.1f}%`, Newey-West HAC 5-lag standard errors).*",
    ]
    return "\n".join(lines)


def update_readme(readme_path: str = os.path.join(REPO_ROOT, "README.md")) -> bool:
    """Replace the marked live metrics block in README.md. Returns True if changed."""
    if not os.path.exists(readme_path):
        print(f"README not found at {readme_path}")
        return False

    with open(readme_path, "r") as f:
        content = f.read()

    if START_MARKER not in content or END_MARKER not in content:
        print("README markers not found; skipping update.")
        return False

    block = build_live_metrics_markdown(os.path.dirname(os.path.abspath(readme_path)))
    before = content.split(START_MARKER, 1)[0]
    after = content.split(END_MARKER, 1)[1]
    updated = f"{before}{START_MARKER}\n{block}\n{END_MARKER}{after}"

    if updated == content:
        print("README.md live metrics already up to date.")
        return False

    with open(readme_path, "w") as f:
        f.write(updated)
    print("Updated README.md live performance metrics.")
    return True


if __name__ == "__main__":
    update_readme()
