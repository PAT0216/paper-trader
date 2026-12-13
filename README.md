# Paper Trader AI

![CI Tests](https://github.com/PAT0216/paper-trader/actions/workflows/ci_tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![AWS Lambda](https://img.shields.io/badge/compute-AWS%20Lambda-ff9900)
![License](https://img.shields.io/badge/license-MIT-slate)

**Three quantitative models. Same S&P 500 universe. Same $10,000 starting capital. Which one actually beats SPY?**

Paper Trader runs a classical **12-1 Month Momentum** factor portfolio, a **multi-horizon XGBoost ensemble**, and a **60-day sequence LSTM** head-to-head on live S&P 500 data. Every fill, cash balance, and daily mark-to-market NAV is committed to Git-tracked execution ledgers with modeled transaction costs (`5 bps` per side), portfolio drawdown controls, and automated statistical attribution.

**[Open Live Strategy Monitor (Streamlit)](https://paper-trader-ai.streamlit.app/)**

[![Systematic Strategy Monitor Overview](docs/assets/dashboard_overview.png)](https://paper-trader-ai.streamlit.app/)

---

<!-- LIVE_METRICS_START -->
### Live Performance (Oct 01, 2025 - Dec 11, 2026 | 301 trading days, 1.19 yrs)

| Metric | Momentum (12-1M) | XGBoost ML | LSTM Net | Eq-Wt Blend | SPY Benchmark |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Annualized Return (CAGR)** | **+17.08%** | **+17.78%** | **+6.31%** | **+15.09%** | **+5.54%** |
| **Cumulative Return** | +20.73% | +21.59% | +7.58% | +18.28% | +6.65% |
| **Excess CAGR vs SPY** | +11.54% | +12.24% | +0.77% | +9.55% | -- |
| **Annualized Volatility** | 26.0% | 29.0% | 13.8% | 17.5% | 15.1% |
| **Sharpe Ratio (rf = 4.0%)** | 0.58 | 0.57 | 0.22 | 0.66 | 0.17 |
| **Max Drawdown** | -23.8% | -19.8% | -10.8% | -12.0% | -11.5% |
| **CAPM Beta (vs SPY)** | 1.16 | 1.36 | 0.41 | 0.98 | 1.00 |
| **CAPM Alpha (Ann., HAC t)** | +12.24% (t=0.70) | +13.12% (t=0.75) | +2.04% (t=0.19) | +9.14% (t=0.97) | -- |
| **Annualized Turnover** | 1.34x | 12.22x | 4.11x | -- | 0.00x |

> *Auto-updated daily by `.github/workflows/snapshot_update.yml` directly from Git-tracked ledgers (`$10,000` initial NAV per book, `5 bps` modeled slippage per side, `rf = 4.0%`, Newey-West HAC 5-lag standard errors).*
<!-- LIVE_METRICS_END -->

### Statistical Reality Check

Headline returns over a 1-year window are easy to misread. The dashboard includes a dedicated **Statistical Attribution** tab that applies institutional significance diagnostics directly to the live ledgers:

- **Alpha is not yet statistically significant:** While Momentum and XGBoost show positive annualized point-estimate alpha, Newey-West HAC `t`-statistics remain below `1.0` (`p > 0.33`). At ~26–29% portfolio volatility, Bailey & Lopez de Prado's Minimum Track Record Length (`MinTRL`) requires roughly **11–17 years** to confirm excess Sharpe over SPY at 95% confidence.
- **ML and LSTM are not secretly copying Momentum:** Two-factor regressions (`SPY + Momentum`) show **negative** Momentum factor loadings for both XGBoost (`beta_mom = -0.14`) and LSTM (`beta_mom = -0.24`, `t = -7.36`). Combining all three into an equal-weight composite cuts volatility from `26–29%` down to `17.5%` and raises Sharpe to `0.66` (`beta = 0.98`).
- **Turnover matters:** Momentum turns over `~1.4x/yr`, whereas daily XGBoost rebalancing runs at `~12x/yr` — creating material real-world spread/tax drag beyond the modeled `5 bps` per-side slippage.

[![Statistical Attribution & Factor Diagnostics](docs/assets/dashboard_attribution.png)](https://paper-trader-ai.streamlit.app/)

---

## Competing Strategies

| Book | Signal Architecture | Rebalance Cadence | Risk Controls | Ledger |
| :--- | :--- | :--- | :--- | :--- |
| **Momentum** | Cross-sectional 12-1M return ranking (top 10 S&P 500) | Monthly (first trading day) | Daily 15% stop-loss, 15% position / 30% sector caps, DD halt | [`ledger_momentum.csv`](data/ledgers/ledger_momentum.csv) |
| **XGBoost ML** | Purged multi-horizon GBDT ensemble (1d 50%, 5d 30%, 20d 20%) | Daily (weekdays) | Cross-sectional top/bottom decile ranking, stop-loss, DD halt | [`ledger_ml.csv`](data/ledgers/ledger_ml.csv) |
| **LSTM Net** | 60-day OHLCV sequence classifier (`LSTM(64) -> Dense(32)`) | Daily (weekdays) | Calibrated probability threshold, position sizing, DD halt | [`ledger_lstm.csv`](data/ledgers/ledger_lstm.csv) |

### Leakage & Accounting Invariants (V2 Audit)

All active ledgers and models run on the audited V2 pipeline (original V1 ledgers are archived under [`data/ledgers_v1_archive/`](data/ledgers_v1_archive/)):

- **Strict temporal separation:** Chronological purged splits across the panel for XGBoost; global date-based train/val/test split and lagged return thresholds for LSTM (no lookahead leakage).
- **Authoritative ledger accounting:** Open positions, FIFO cost basis, peak high-water mark, and cash balances are computed deterministically from chronological transaction replay (`src/trading/ledger_utils.py`).
- **Automated regression guards:** Verified by a 97+ test suite (`tests/test_audit_invariants.py`) enforced in GitHub Actions CI.

---

## Serverless Execution Pipeline

```
1:00 PM PT  GitHub Actions (cache_refresh.yml)  -> Refresh S&P 500 OHLCV -> SQLite cache -> S3
1:50 PM PT  AWS Lambda (EventBridge)            -> Run ML / LSTM / Momentum -> Commit ledger CSVs
2:10 PM PT  GitHub Actions (snapshot_update.yml)-> Recompute snapshots + README table -> Trigger Streamlit redeploy
```

| Component | Infrastructure | Role |
| :--- | :--- | :--- |
| **Execution Engine** | AWS Lambda (`Python 3.12` container on ECR, 2048 MB) | Daily/monthly inference, risk checks, and Git ledger commits |
| **Market Cache** | SQLite (`market.db`, 500+ tickers) synced via Amazon S3 | Shared historical OHLCV store for Lambda & CI |
| **Automation & CI** | GitHub Actions | Daily cache refresh, snapshot & README sync, monthly retrain, ECR deploy, pytest CI |
| **Analytics UI** | Streamlit Cloud (`dashboard/app.py`) | Tearsheet, underwater drawdowns, CAPM/2-factor attribution, FIFO execution audit |

![System Architecture](docs/system_architecture_v2.png)

---

## Quick Start

```bash
git clone https://github.com/PAT0216/paper-trader.git
cd paper-trader
pip install -r requirements.txt

# Launch the quantitative monitor locally
streamlit run dashboard/app.py

# Run a single strategy dry-run / execution
python main.py --strategy momentum --portfolio momentum
python main.py --strategy ml --portfolio ml
python main.py --strategy lstm --portfolio lstm

# Run the full test suite
pytest tests/ -v
```

### Docker

```bash
docker compose build
docker run --rm -p 8501:8501 -v $(pwd):/app paper-trader \
  conda run -n paper-trader streamlit run dashboard/app.py --server.address 0.0.0.0
```

---

## Repository Layout

```
paper-trader/
├── main.py                         # Strategy execution & retraining entry point
├── lambda_handler.py               # AWS Lambda serverless handler
├── Dockerfile.lambda               # Python 3.12 AL2023 Lambda container image
├── config/                         # Strategy, risk, and backtest YAML configs
├── src/
│   ├── analytics/                  # Institutional performance, HAC attribution & FIFO metrics
│   ├── strategies/                 # Momentum, XGBoost ML, LSTM, and registry
│   ├── models/                     # Walk-forward trainers & sequence pipelines
│   ├── trading/                    # Ledger accounting, risk manager, drawdown control
│   ├── features/                   # Cross-sectional & technical indicators
│   ├── data/                       # SQLite cache, S3 sync, universe loader
│   └── backtesting/                # Event-driven backtest engine
├── dashboard/
│   ├── app.py                      # Streamlit quantitative strategy monitor
│   └── _data_version.py            # Auto-updated deploy trigger
├── scripts/utils/
│   ├── compute_portfolio_snapshot.py
│   └── update_readme_metrics.py    # Daily README Live Performance updater
├── data/
│   ├── ledgers/                    # Live V2 Git-tracked execution ledgers
│   ├── ledgers_v1_archive/         # Archived pre-audit V1 ledgers
│   ├── snapshots/                  # Per-strategy JSON snapshots
│   └── spy_benchmark.json          # Synchronized SPY benchmark history
├── docs/                           # Architecture, guides, and dashboard screenshots
└── tests/                          # Unit and anti-leakage invariant tests
```

---

## Documentation

- [COMPLETE_PROJECT_GUIDE.md](docs/COMPLETE_PROJECT_GUIDE.md) — End-to-end architecture and operational guide
- [MANUAL.md](docs/MANUAL.md) — Module and function technical reference
- [MOMENTUM_STRATEGY.md](docs/MOMENTUM_STRATEGY.md) — 12-1M cross-sectional momentum specification
- [ML_STRATEGY.md](docs/ML_STRATEGY.md) — Multi-horizon XGBoost feature and training design

---

## Disclaimer

Paper Trader is an educational quantitative research and paper-trading sandbox. All results reflect simulated execution on historical and live closing data and do not represent live brokerage returns or investment advice.

## License

MIT License — see [LICENSE](LICENSE).
