# Paper Trader AI

![CI Tests](https://github.com/PAT0216/paper-trader/actions/workflows/ci_tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Docker](https://img.shields.io/badge/docker-ready-blue)
![AWS Lambda](https://img.shields.io/badge/compute-AWS%20Lambda-ff9900)
![Strategy](https://img.shields.io/badge/strategy-triple--portfolio-orange)
![License](https://img.shields.io/badge/license-MIT-slate)

**Three quantitative models. Same S&P 500 universe. Same $10,000 starting capital. Which one actually beats SPY?**

Paper Trader runs a classical **12-1 Month Momentum** factor portfolio, a **multi-horizon XGBoost ensemble**, and a **60-day sequence LSTM** head-to-head on live S&P 500 market data. Every fill, cash balance, and daily mark-to-market NAV is committed to Git-tracked execution ledgers with modeled transaction costs (`5 bps` per side) and automated portfolio risk controls.

### [Open Live Strategy Monitor (Streamlit)](https://paper-trader-ai.streamlit.app/)
> Live portfolio NAVs, annualized returns (CAGR), monthly return matrices, open holdings, and execution history updated daily.

[![Systematic Strategy Monitor Interface](docs/assets/dashboard_overview.png)](https://paper-trader-ai.streamlit.app/)

---

## Contents

- [Live Performance](#live-performance)
- [Triple Portfolio System](#triple-portfolio-system)
- [Quick Start](#quick-start)
- [Docker Setup](#docker-setup)
- [Features & Risk Controls](#features--risk-controls)
- [Strategy Deep Dive](#strategy-deep-dive)
- [AWS Lambda Deployment](#aws-lambda-deployment)
- [MLOps System Architecture](#mlops-system-architecture)
- [GitHub Actions Workflows](#github-actions-workflows)
- [Project Structure](#project-structure)
- [Documentation](#documentation)
- [Testing](#testing)

---

## Live Performance

<!-- LIVE_METRICS_START -->
**Window: Oct 01, 2025 - Dec 18, 2026** (`305` trading days, `1.21 yrs`)

![Live Cumulative Performance Chart](docs/assets/live_performance_chart.svg)

| Metric | Momentum (12-1M) | XGBoost ML | LSTM Net | Eq-Wt Blend | SPY Benchmark |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Annualized Return (CAGR)** | **+18.28%** | **+23.72%** | **+6.09%** | **+17.31%** | **+7.17%** |
| **Cumulative Return** | +22.53% | +29.38% | +7.41% | +21.31% | +8.74% |
| **Excess CAGR vs SPY** | +11.11% | +16.55% | -1.08% | +10.14% | -- |
| **Annualized Volatility** | 25.9% | 29.2% | 13.9% | 17.7% | 15.4% |
| **Sharpe Ratio (rf = 4.0%)** | 0.62 | 0.74 | 0.21 | 0.77 | 0.27 |
| **Max Drawdown** | -23.8% | -19.8% | -10.8% | -12.0% | -11.6% |
| **Beta (vs SPY)** | 1.12 | 1.35 | 0.41 | 0.96 | 1.00 |
| **Annualized Turnover** | 1.33x | 12.37x | 4.06x | -- | 0.00x |

> *Chart and table are regenerated automatically every weekday by `.github/workflows/snapshot_update.yml` from Git-tracked ledgers (`$10,000` initial NAV per book, `5 bps` modeled slippage per side, `rf = 4.0%`).*
<!-- LIVE_METRICS_END -->

---

## Triple Portfolio System

| Portfolio | Strategy | Rebalance Schedule | Risk Controls | Ledger |
| :--- | :--- | :--- | :--- | :--- |
| **Momentum** | 12-1 month cross-sectional momentum (top 10 S&P 500) | Monthly (1st trading day) | Daily 15% stop-loss, position/sector caps, DD halt | [`data/ledgers/ledger_momentum.csv`](data/ledgers/ledger_momentum.csv) |
| **XGBoost ML** | Multi-horizon GBDT ensemble (1d / 5d / 20d) | Daily (weekdays) | Cross-sectional decile ranking, stop-loss, DD halt | [`data/ledgers/ledger_ml.csv`](data/ledgers/ledger_ml.csv) |
| **LSTM Net** | 60-day OHLCV sequence neural network | Daily (weekdays) | Calibrated probability threshold, sizing limits, DD halt | [`data/ledgers/ledger_lstm.csv`](data/ledgers/ledger_lstm.csv) |

---

## Quick Start

### Prerequisites
- Python 3.10+ (3.12 used in Lambda production)
- Conda or `venv`

### Local Setup & Replication

```bash
# 1. Clone the repository
git clone https://github.com/PAT0216/paper-trader.git
cd paper-trader

# 2. Create environment and install dependencies
conda env create -f environment.yml && conda activate paper-trader
# Or using pip:
pip install -r requirements.txt

# 3. Run individual strategies
python main.py --strategy momentum --portfolio momentum
python main.py --strategy ml --portfolio ml
python main.py --strategy lstm --portfolio lstm

# 4. Retrain ML or LSTM models locally (optional)
python main.py --mode train --strategy ml
python main.py --mode train --strategy lstm

# 5. Launch the Streamlit strategy monitor locally
streamlit run dashboard/app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Docker Setup

Run Paper Trader in a containerized environment for consistent, reproducible execution.

### Prerequisites
- [Docker](https://docs.docker.com/get-docker/) installed
- [Docker Compose](https://docs.docker.com/compose/install/) (included with Docker Desktop)

### Build the Image

```bash
# Build the Docker image
docker build -t paper-trader .

# Or use Docker Compose
docker compose build
```

### Run with Docker Compose

```bash
# Start the trading bot (runs main.py by default)
docker compose up

# Run in background
docker compose up -d

# Stop containers
docker compose down
```

### Run Specific Strategies in Docker

```bash
# Run momentum strategy
docker run --rm -v $(pwd):/app paper-trader \
  conda run -n paper-trader python main.py --strategy momentum --portfolio momentum

# Run ML strategy
docker run --rm -v $(pwd):/app paper-trader \
  conda run -n paper-trader python main.py --strategy ml --portfolio ml

# Run LSTM strategy
docker run --rm -v $(pwd):/app paper-trader \
  conda run -n paper-trader python main.py --strategy lstm --portfolio lstm
```

### Run Tests in Docker

```bash
docker run --rm -v $(pwd):/app paper-trader \
  conda run -n paper-trader pytest tests/ -v
```

### Launch Dashboard in Docker

```bash
docker run --rm -p 8501:8501 -v $(pwd):/app paper-trader \
  conda run -n paper-trader streamlit run dashboard/app.py --server.address 0.0.0.0
```
Then open [http://localhost:8501](http://localhost:8501) in your browser.

---

## Features & Risk Controls

### Modular Strategy Architecture
- **`BaseStrategy`** abstract base class enforcing a uniform signal/ranking interface
- **`StrategyRegistry`** factory pattern so new strategies can be added without modifying `main.py`:
  ```python
  from src.strategies import get_strategy

  strategy = get_strategy("momentum")  # "momentum", "ml", or "lstm"
  ```

### Momentum Strategy
- **12-1 month momentum factor** following classical Jegadeesh & Titman / Fama-French methodology (skipping the most recent month to avoid short-term reversal)
- **Monthly rebalancing** on the first trading day of each month
- **15% daily stop-loss** checked on live marks for downside protection
- Equal-weighted top 10 stocks selected from the S&P 500 universe

### XGBoost ML Strategy
- **Multi-horizon XGBoost Regressor ensemble** combining 1-day (50%), 5-day (30%), and 20-day (20%) return models
- **Purged panel cross-validation** with strict chronological separation across dates
- **Noise-based feature selection** (retaining only indicators that outperform random noise baselines)
- Daily cross-sectional ranking across S&P 500 tickers

### LSTM Neural Network Strategy
- **60-day OHLCV sequence classifier** (`LSTM(64) -> Dropout(20%) -> Dense(32) -> Sigmoid`)
- Global chronological train/validation/test split with causal target thresholds (zero lookahead leakage)
- Monthly retraining pipeline with versioned model artifacts

### Transaction Costs & Accounting Integrity
- **5 basis points slippage per side** on all BUY and SELL executions via `TransactionCostModel`
- **Deterministic transaction-replay accounting** (`src/trading/ledger_utils.py`): open positions, FIFO cost basis, peak high-water marks, and cash balances are derived chronologically from Git-tracked ledgers
- Pre-audit V1 ledgers are preserved for reference in [`data/ledgers_v1_archive/`](data/ledgers_v1_archive/)

### Risk Management
- **Position & sector limits:** Max 15% per single stock, max 30% per GICS sector, no pyramiding
- **Position stop-loss:** 15% drawdown from FIFO entry cost
- **Portfolio drawdown controller:** Warning at `-15%`, trading halt at `-20%`, liquidation guard at `-25%` from persisted ledger high-water mark

### Infrastructure
- **SQLite market cache:** 4.3M+ daily OHLCV rows across 500+ S&P 500 tickers synced via Amazon S3
- **Serverless execution:** AWS Lambda (`Python 3.12` AL2023 container on ECR) triggered by EventBridge
- **3-Stage Daily Pipeline:** Cache refresh -> Lambda execution -> Snapshot, README & dashboard sync
- **Streamlit Dashboard:** Dark institutional tearsheet with interactive timeframes, monthly return matrix, open holdings, and execution tape

---

## Strategy Deep Dive

### Momentum Strategy Flow (Monthly)

```mermaid
flowchart LR
    A[S&P 500 Tickers] --> B[Fetch 12-Month Prices]
    B --> C[Compute 12-1M Returns]
    C --> D[Cross-Sectional Rank]
    D --> E[Select Top 10]
    E --> F[Apply Risk Limits]
    F --> G[Execute Trades<br/>5 bps Slippage]
    G --> H[Daily 15% Stop-Loss<br/>& DD Monitor]
```

### XGBoost ML Ensemble Flow (Daily)

```mermaid
flowchart LR
    A[OHLCV Data] --> B[Generate Technical<br/>Features]
    B --> C1[1-Day Model<br/>50% Weight]
    B --> C2[5-Day Model<br/>30% Weight]
    B --> C3[20-Day Model<br/>20% Weight]
    C1 --> D[Weighted<br/>Ensemble]
    C2 --> D
    C3 --> D
    D --> E[Cross-Sectional<br/>Ranking]
    E --> F[Top 10% Buy<br/>Bottom 10% Sell]
    F --> G[Execute Trades<br/>5 bps Slippage]
```

### LSTM Neural Network Flow (Daily)

```mermaid
flowchart LR
    A[Market Data] --> B[Generate 60-Day<br/>Sequences]
    B --> C{LSTM Model}
    C -->|Input| D[LSTM Layer<br/>64 Units]
    D --> E[Dropout 20%]
    E --> F[Dense Layer<br/>32 Units]
    F --> G[Sigmoid Output]
    G --> H{Prob > Threshold?}
    H -->|Yes| I[Buy / Hold Signal]
    H -->|No| J[Exit / Cash]
```

---

## AWS Lambda Deployment

The live trading engine runs serverlessly on AWS Lambda using a Docker container image pushed to Amazon ECR.

### Architecture

| Component | Service | Configuration |
| :--- | :--- | :--- |
| **Compute** | AWS Lambda | Python 3.12 container (`AL2023`), 2048 MB, 15 min timeout |
| **Container Registry** | Amazon ECR | Automated `linux/amd64` builds with build-time smoke test |
| **Scheduler** | Amazon EventBridge | Weekday schedules for ML & LSTM; monthly for Momentum |
| **Storage** | Amazon S3 | Shared `market.db` cache + ledger archives |
| **CI/CD** | GitHub Actions | Automated pytest suite, ECR push, and Lambda function update |

### 3-Stage Daily Pipeline

| Stage | Time (PT) | Component | Action |
| :--- | :--- | :--- | :--- |
| 1 | 1:30 PM | `cache_refresh.yml` | Fetch daily S&P 500 OHLCV, update cache, upload `market.db` to S3 |
| 2 | 1:50 / 1:55 PM | Lambda (ML / LSTM) | Download `market.db`, run inference & risk checks, commit ledger CSVs |
| 3 | 2:10 PM | `snapshot_update.yml` | Recompute snapshots, update README table & live SVG chart, trigger Streamlit redeploy |
| Monthly | 1:50 PM (1st-3rd) | Lambda (Momentum) | Monthly 12-1M momentum rebalance (daily stop-loss checked weekdays) |

### Data Flow

```text
cache_refresh.yml   -> market.db -> Amazon S3 + Actions Cache
EventBridge         -> AWS Lambda -> Ledger commits to GitHub (data/ledgers/)
snapshot_update.yml -> Snapshots + README.md + live_performance_chart.svg + _data_version.py -> Streamlit Cloud redeploy
```

---

## MLOps System Architecture

![Paper Trader AI Architecture](docs/system_architecture_v2.png)

### 1. Data Layer
- **Sources:** `yfinance` (OHLCV), FRED (macroeconomic series with causal publication lags), S&P 500 constituent list
- **Processing:** Split/dividend adjustments, data quality validation (`src/data/validator.py`), point-in-time hygiene
- **Storage:** SQLite cache (`data/market.db`) mirrored to Amazon S3 with fallback download in CI

### 2. Strategy & Analytics Engine
- **Modular Strategies:** Momentum (`12-1M`), XGBoost (`Multi-Horizon`), and LSTM (`60d Sequence`) behind a unified `BaseStrategy` interface
- **Shared Analytics (`src/analytics/performance.py`):** Pure NumPy/Pandas computation of CAGR, Sharpe, Sortino, Max Drawdown, Beta, monthly matrices, and FIFO lot turnover shared across the dashboard and README updater

### 3. Execution & Deployment
- **Serverless Compute:** AWS Lambda handles daily/monthly inference with built-in container smoke testing on every build
- **Git-Based Ledger:** Every transaction and daily portfolio mark is committed to Git for full auditability
- **Zero-Staleness Reporting:** Daily cron automatically refreshes snapshots, `README.md`, `docs/assets/live_performance_chart.svg`, and the Streamlit deploy trigger

---

## GitHub Actions Workflows

| Workflow | Purpose | Schedule |
| :--- | :--- | :--- |
| **Cache Refresh** (`cache_refresh.yml`) | Fetch daily S&P 500 market data, upload `market.db` to S3 | Weekdays, 21:30 UTC |
| **Snapshot Update** (`snapshot_update.yml`) | Recompute snapshots (with S3 fallback), update README metrics & live SVG chart, trigger Streamlit redeploy | Weekdays, 22:10 UTC |
| **Universe Refresh** (`universe_refresh.yml`) | Sync S&P 500 ticker universe | 1st of month, 20:00 UTC |
| **Monthly Retrain** (`monthly_retrain.yml`) | Retrain ML & LSTM production models | 2nd of month, 22:00 UTC |
| **CI Tests** (`ci_tests.yml`) | Validate workflow YAML and run full pytest suite (102 tests) | On push / PR |
| **ECR Push** (`aws-ecr-push.yml`) | Build Lambda Docker image, run smoke test, push to ECR, update Lambda | On push to `main` |

> Live trading execution for ML, LSTM, and Momentum runs on AWS Lambda + EventBridge. You can also trigger any workflow manually under **Actions > Select workflow > Run workflow**.

---

## Project Structure

```text
paper-trader/
├── main.py                              # Core CLI entry point (trade & train)
├── lambda_handler.py                    # AWS Lambda serverless entry point
├── Dockerfile                           # Local development & dashboard container
├── Dockerfile.lambda                    # Python 3.12 AL2023 Lambda container image
├── docker-compose.yml                   # Local Docker Compose setup
├── environment.yml                      # Conda environment specification
├── requirements.txt                     # Python dependencies
├── config/
│   ├── settings.yaml                    # Main system configuration
│   ├── momentum_config.yaml             # Momentum strategy settings
│   └── backtest_settings.yaml           # Backtest & transaction cost parameters
├── src/
│   ├── analytics/
│   │   ├── performance.py               # Shared CAGR, risk, monthly & FIFO metrics
│   │   └── portfolio_comparison.py      # Multi-portfolio comparison utilities
│   ├── strategies/                      # Momentum, XGBoost ML, LSTM, BaseStrategy & Registry
│   ├── models/                          # Walk-forward trainers, LSTM pipeline & saved utilities
│   ├── trading/                         # Portfolio ledger replay, RiskManager, DrawdownController
│   ├── data/                            # SQLite cache, yfinance loader, validator, price utils
│   ├── features/                        # Technical, macro & cross-sectional indicators
│   ├── explainability/                  # SHAP / feature contribution diagnostics
│   └── backtesting/                     # Event-driven backtest & cost modeling engine
├── scripts/
│   ├── utils/
│   │   ├── compute_portfolio_snapshot.py # Daily snapshot & SPY benchmark updater
│   │   └── update_readme_metrics.py      # Daily README table & SVG chart generator
│   └── simulate_production.py           # End-to-end production simulation harness
├── dashboard/
│   ├── app.py                           # Streamlit Strategy Monitor UI
│   ├── _data_version.py                 # Auto-updated Streamlit Cloud deploy trigger
│   └── requirements.txt                 # Minimal Streamlit Cloud dependencies
├── data/
│   ├── ledgers/                         # Live V2 Git-tracked execution ledgers
│   ├── ledgers_v1_archive/              # Archived pre-audit V1 ledgers
│   ├── snapshots/                       # Per-strategy JSON snapshots
│   ├── portfolio_snapshot.json          # Consolidated daily snapshot
│   └── spy_benchmark.json               # Synchronized SPY benchmark series
├── docs/
│   ├── assets/                          # Dashboard screenshot & daily auto-updated SVG chart
│   └── system_architecture_v2.png       # MLOps architecture diagram
├── tests/                               # Unit, accounting & anti-leakage invariant tests (102 tests)
└── .github/workflows/                   # Automated CI/CD and daily data pipelines
```

---

## Documentation

| Document | Purpose |
| :--- | :--- |
| [COMPLETE_PROJECT_GUIDE.md](docs/COMPLETE_PROJECT_GUIDE.md) | Full system architecture and operational guide |
| [MANUAL.md](docs/MANUAL.md) | Technical reference with module and function details |
| [MOMENTUM_STRATEGY.md](docs/MOMENTUM_STRATEGY.md) | 12-1M momentum strategy specification |
| [ML_STRATEGY.md](docs/ML_STRATEGY.md) | Multi-horizon XGBoost feature and training design |
| [STRATEGY_FEATURES_GUIDE.md](docs/STRATEGY_FEATURES_GUIDE.md) | Feature engineering reference |
| [DEVELOPMENT.md](docs/DEVELOPMENT.md) | Local development and contribution workflow |

---

## Testing

```bash
# Run the full unit and anti-leakage invariant test suite
pytest tests/ -v

# Run only audit invariants (accounting, cash replay, zero-leakage checks)
pytest tests/test_audit_invariants.py -v

# Dry-run the README metrics & live SVG chart updater
python scripts/utils/update_readme_metrics.py
```

---

## Disclaimer

This is a **paper trading** and quantitative research sandbox for educational purposes. All performance figures reflect simulated execution on market closing prices with modeled slippage and do not represent live brokerage returns or financial advice.

## License

MIT License - See [LICENSE](LICENSE) for details.

---

*Built by [Prabuddha Tamhane](https://pat0216.github.io)*
