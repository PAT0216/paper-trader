"""
Auto-update the Live Performance table inside README.md AND regenerate the
vector live performance chart (docs/assets/live_performance_chart.svg)
directly from authoritative Git-tracked V2 ledgers.

Invoked automatically every weekday by .github/workflows/snapshot_update.yml
so both the README numbers and live chart never go stale.
"""

from xml.sax.saxutils import escape
import json
import math
import os
import sys

import numpy as np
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

SERIES_STYLES = [
    ("momentum", "Momentum", "#10b981", "2.2", ""),
    ("ml", "XGBoost ML", "#38bdf8", "2.2", ""),
    ("lstm", "LSTM Net", "#f59e0b", "2.2", ""),
    ("SPY", "SPY", "#64748b", "1.7", "4,4"),
]


def _fmt_signed(val, suffix="%", decimals=2) -> str:
    if val is None:
        return "--"
    sign = "+" if val >= 0 else ""
    return f"{sign}{val:.{decimals}f}{suffix}"


def _fmt_num(val, decimals=2, suffix="") -> str:
    if val is None:
        return "--"
    return f"{val:.{decimals}f}{suffix}"


def _load_aligned_data(repo_root: str = REPO_ROOT):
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
            spy_series = pd.Series(
                sdf["value"].astype(float).values,
                index=pd.DatetimeIndex(sdf["date"].values),
                name="SPY",
            )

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

    blend = compute_equal_weight_blend_series(
        nav, [p for p in ["momentum", "ml", "lstm"] if p in nav.columns]
    )
    if not blend.empty:
        metrics["blend"] = compute_strategy_metrics(blend, spy_col, rf_annual=RF_ANNUAL_DEFAULT)

    trades = {
        pid: compute_fifo_trade_analytics(ledgers[pid], series.get(pid))
        for pid in ["momentum", "ml", "lstm"]
        if pid in ledgers
    }
    return nav, metrics, trades


def generate_live_performance_svg(
    nav: pd.DataFrame,
    metrics: dict,
    out_path: str,
) -> bool:
    """
    Render a clean institutional dark-mode cumulative return SVG chart.
    Pure Python stdlib (zero matplotlib dependency, tiny text diff in Git).
    """
    width, height = 960, 400
    pad_l, pad_r, pad_t, pad_b = 64, 28, 76, 46
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b

    # Compute indexed cumulative % returns
    pct_df = pd.DataFrame(index=nav.index)
    for col, _, _, _, _ in SERIES_STYLES:
        if col in nav.columns:
            base = float(nav[col].iloc[0])
            if base > 0:
                pct_df[col] = ((nav[col] / base) - 1.0) * 100.0

    if pct_df.empty or len(pct_df) < 2:
        return False

    y_min_raw = float(pct_df.min().min())
    y_max_raw = float(pct_df.max().max())
    span = max(10.0, y_max_raw - y_min_raw)
    step = 10.0 if span <= 70 else (20.0 if span <= 140 else 25.0)
    y_min = math.floor((y_min_raw - 3.0) / step) * step
    y_max = math.ceil((y_max_raw + 3.0) / step) * step
    if y_max <= y_min:
        y_max = y_min + step

    n_pts = len(pct_df)

    def x_px(i: int) -> float:
        return pad_l + (i / float(n_pts - 1)) * plot_w

    def y_px(v: float) -> float:
        return pad_t + (1.0 - (v - y_min) / (y_max - y_min)) * plot_h

    start_fmt = pct_df.index[0].strftime("%b %d, %Y")
    end_fmt = pct_df.index[-1].strftime("%b %d, %Y")
    n_days = n_pts - 1
    years = n_days / 252.0

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        "<style>",
        "  .title { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Inter, sans-serif; font-size: 13px; font-weight: 600; fill: #f1f5f9; letter-spacing: 0.06em; }",
        "  .sub { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; fill: #64748b; }",
        "  .legend { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 11px; fill: #cbd5e1; }",
        "  .axis { font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace; font-size: 10.5px; fill: #64748b; }",
        "</style>",
        f'<rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0b0e14"/>',
        f'<rect x="1" y="1" width="{width - 2}" height="{height - 2}" rx="7" fill="#111622" stroke="#1e2636" stroke-width="1"/>',
        f'<text x="{pad_l}" y="29" class="title">LIVE CUMULATIVE PERFORMANCE (%)</text>',
        f'<text x="{pad_l}" y="47" class="sub">{escape(start_fmt)} - {escape(end_fmt)}  |  {n_days} trading days ({years:.2f} yrs)  |  Auto-updated daily</text>',
    ]

    # Inline legend with live CAGR values on top-right
    leg_x = pad_l
    leg_y = 66
    for col, label, color, _, dash in SERIES_STYLES:
        if col not in pct_df.columns:
            continue
        cagr = metrics.get(col, {}).get("cagr_pct")
        cagr_txt = f" ({_fmt_signed(cagr, '%/yr', 1)})" if cagr is not None else ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<line x1="{leg_x}" y1="{leg_y - 4}" x2="{leg_x + 16}" y2="{leg_y - 4}" stroke="{color}" stroke-width="2.2"{dash_attr}/>'
        )
        txt = f"{label}{cagr_txt}"
        parts.append(f'<text x="{leg_x + 22}" y="{leg_y}" class="legend">{escape(txt)}</text>')
        leg_x += 34 + int(len(txt) * 6.8)

    # Horizontal gridlines & Y ticks
    tick = y_min
    while tick <= y_max + 1e-9:
        yy = y_px(tick)
        is_zero = abs(tick) < 1e-6
        stroke = "#334155" if is_zero else "#1e2636"
        sw = "1.2" if is_zero else "1"
        parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width - pad_r}" y2="{yy:.1f}" stroke="{stroke}" stroke-width="{sw}"/>'
        )
        lbl = f"{tick:+.0f}%" if tick != 0 else "0%"
        parts.append(f'<text x="{pad_l - 10}" y="{yy + 3.5:.1f}" text-anchor="end" class="axis">{lbl}</text>')
        tick += step

    # X ticks (6 evenly spaced dates)
    n_xticks = min(6, n_pts)
    x_indices = np.linspace(0, n_pts - 1, n_xticks, dtype=int)
    for idx in x_indices:
        xx = x_px(int(idx))
        dt_lbl = pct_df.index[int(idx)].strftime("%b %Y")
        parts.append(
            f'<line x1="{xx:.1f}" y1="{pad_t}" x2="{xx:.1f}" y2="{pad_t + plot_h}" stroke="#192130" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{xx:.1f}" y="{height - 18}" text-anchor="middle" class="axis">{escape(dt_lbl)}</text>'
        )

    # Series polylines (draw SPY first so strategies stay crisp on top)
    draw_order = [s for s in SERIES_STYLES if s[0] == "SPY"] + [s for s in SERIES_STYLES if s[0] != "SPY"]
    for col, _, color, sw, dash in draw_order:
        if col not in pct_df.columns:
            continue
        vals = pct_df[col].values
        coords = " ".join(f"{x_px(i):.1f},{y_px(float(v)):.1f}" for i, v in enumerate(vals))
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{sw}" stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{coords}"/>'
        )
        last_x = x_px(n_pts - 1)
        last_y = y_px(float(vals[-1]))
        parts.append(f'<circle cx="{last_x:.1f}" cy="{last_y:.1f}" r="3.2" fill="{color}"/>')

    parts.append("</svg>")
    svg_text = "\n".join(parts) + "\n"

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    prev = None
    if os.path.exists(out_path):
        with open(out_path, "r") as f:
            prev = f.read()
    if prev == svg_text:
        return False
    with open(out_path, "w") as f:
        f.write(svg_text)
    return True


def build_live_metrics_markdown(repo_root: str = REPO_ROOT) -> str:
    """Compute live metrics from ledgers, update SVG chart, and render Markdown block."""
    nav, metrics, trades = _load_aligned_data(repo_root)

    svg_rel = "docs/assets/live_performance_chart.svg"
    generate_live_performance_svg(nav, metrics, os.path.join(repo_root, svg_rel))

    start_fmt = nav.index[0].strftime("%b %d, %Y")
    end_fmt = nav.index[-1].strftime("%b %d, %Y")
    n_days = max(1, len(nav) - 1)
    years = n_days / 252.0

    def mval(k, field):
        return metrics.get(k, {}).get(field)

    lines = [
        f"### Live Performance ({start_fmt} - {end_fmt} | {n_days} trading days, {years:.2f} yrs)",
        "",
        f"![Live Cumulative Performance Chart]({svg_rel})",
        "",
        "| Metric | Momentum (12-1M) | XGBoost ML | LSTM Net | Eq-Wt Blend | SPY Benchmark |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
        f"| **Annualized Return (CAGR)** | **{_fmt_signed(mval('momentum', 'cagr_pct'))}** | **{_fmt_signed(mval('ml', 'cagr_pct'))}** | **{_fmt_signed(mval('lstm', 'cagr_pct'))}** | **{_fmt_signed(mval('blend', 'cagr_pct'))}** | **{_fmt_signed(mval('SPY', 'cagr_pct'))}** |",
        f"| **Cumulative Return** | {_fmt_signed(mval('momentum', 'cum_return_pct'))} | {_fmt_signed(mval('ml', 'cum_return_pct'))} | {_fmt_signed(mval('lstm', 'cum_return_pct'))} | {_fmt_signed(mval('blend', 'cum_return_pct'))} | {_fmt_signed(mval('SPY', 'cum_return_pct'))} |",
        f"| **Excess CAGR vs SPY** | {_fmt_signed(mval('momentum', 'excess_cagr_pct'))} | {_fmt_signed(mval('ml', 'excess_cagr_pct'))} | {_fmt_signed(mval('lstm', 'excess_cagr_pct'))} | {_fmt_signed(mval('blend', 'excess_cagr_pct'))} | -- |",
        f"| **Annualized Volatility** | {_fmt_num(mval('momentum', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('ml', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('lstm', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('blend', 'ann_vol_pct'), 1, '%')} | {_fmt_num(mval('SPY', 'ann_vol_pct'), 1, '%')} |",
        f"| **Sharpe Ratio (rf = {RF_ANNUAL_DEFAULT * 100:.1f}%)** | {_fmt_num(mval('momentum', 'sharpe'), 2)} | {_fmt_num(mval('ml', 'sharpe'), 2)} | {_fmt_num(mval('lstm', 'sharpe'), 2)} | {_fmt_num(mval('blend', 'sharpe'), 2)} | {_fmt_num(mval('SPY', 'sharpe'), 2)} |",
        f"| **Max Drawdown** | {_fmt_num(mval('momentum', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('ml', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('lstm', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('blend', 'max_drawdown_pct'), 1, '%')} | {_fmt_num(mval('SPY', 'max_drawdown_pct'), 1, '%')} |",
        f"| **Beta (vs SPY)** | {_fmt_num(mval('momentum', 'capm_beta'), 2)} | {_fmt_num(mval('ml', 'capm_beta'), 2)} | {_fmt_num(mval('lstm', 'capm_beta'), 2)} | {_fmt_num(mval('blend', 'capm_beta'), 2)} | 1.00 |",
        f"| **Annualized Turnover** | {trades['momentum']['ann_turnover_x']:.2f}x | {trades['ml']['ann_turnover_x']:.2f}x | {trades['lstm']['ann_turnover_x']:.2f}x | -- | 0.00x |",
        "",
        f"> *Chart and table are regenerated automatically every weekday by `.github/workflows/snapshot_update.yml` from Git-tracked ledgers (`$10,000` initial NAV per book, `5 bps` modeled slippage per side, `rf = {RF_ANNUAL_DEFAULT * 100:.1f}%`).*",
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
    print("Updated README.md live performance metrics and SVG chart.")
    return True


if __name__ == "__main__":
    update_readme()
