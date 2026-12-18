"""
Unit tests for intraday bar filtering, Lambda cache_refresh routing,
stale market.db guards, and downstream snapshot workflow dispatch.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.data.loader import _drop_incomplete_intraday_bar


def _import_lambda_handler():
    """Import lambda_handler cleanly even in CI environments without boto3."""
    if "boto3" not in sys.modules:
        try:
            import boto3  # noqa: F401
        except ImportError:
            sys.modules["boto3"] = MagicMock()
    import importlib
    import lambda_handler

    return importlib.reload(lambda_handler)


def test_drop_incomplete_intraday_bar_drops_midday_bar_before_close():
    ny = ZoneInfo("America/New_York")
    df = pd.DataFrame(
        {"Close": [100.0, 101.0, 102.5]},
        index=pd.to_datetime(["2026-12-11", "2026-12-14", "2026-12-15"]),
    )

    # Tuesday 10:34 AM ET: 2026-12-15 bar is incomplete and must be dropped
    midday = datetime(2026, 12, 15, 10, 34, tzinfo=ny)
    filtered = _drop_incomplete_intraday_bar(df, interval="1d", now_ny=midday)
    assert list(filtered.index.strftime("%Y-%m-%d")) == ["2026-12-11", "2026-12-14"]

    # Tuesday 3:59 PM ET: still before 16:05 ET buffer -> must be dropped
    pre_close = datetime(2026, 12, 15, 15, 59, tzinfo=ny)
    filtered_pre = _drop_incomplete_intraday_bar(df, interval="1d", now_ny=pre_close)
    assert list(filtered_pre.index.strftime("%Y-%m-%d")) == ["2026-12-11", "2026-12-14"]

    # Tuesday 4:05 PM ET: official close settled -> keep 2026-12-15 bar
    post_close = datetime(2026, 12, 15, 16, 5, tzinfo=ny)
    kept = _drop_incomplete_intraday_bar(df, interval="1d", now_ny=post_close)
    assert list(kept.index.strftime("%Y-%m-%d")) == ["2026-12-11", "2026-12-14", "2026-12-15"]


def test_drop_incomplete_intraday_bar_preserves_weekend_and_intraday_intervals():
    ny = ZoneInfo("America/New_York")
    df = pd.DataFrame(
        {"Close": [100.0, 101.0]},
        index=pd.to_datetime(["2026-12-11", "2026-12-14"]),
    )
    saturday = datetime(2026, 12, 12, 11, 0, tzinfo=ny)
    assert len(_drop_incomplete_intraday_bar(df, interval="1d", now_ny=saturday)) == 2
    # Non-daily intervals are untouched
    midday = datetime(2026, 12, 14, 11, 0, tzinfo=ny)
    assert len(_drop_incomplete_intraday_bar(df, interval="1h", now_ny=midday)) == 2


def test_stale_market_db_guard_detects_stale_and_fresh_dates(tmp_path):
    lh = _import_lambda_handler()

    db_path = tmp_path / "market.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE price_data (ticker TEXT, date TEXT, close REAL)")
        conn.execute("INSERT INTO price_data VALUES ('AAPL', '2026-12-11', 230.0)")
        conn.commit()

    ledger_path = tmp_path / "ledger_ml.csv"
    ledger_path.write_text(
        "date,ticker,action,price,shares,amount,cash_balance,total_value,strategy,momentum_score\n"
        "2026-12-11,PORTFOLIO,VALUE,1.0,0,0.0,216.29,12153.38,ml,\n"
    )

    db_dt = lh.get_latest_market_db_date(str(db_path))
    led_dt = lh.get_latest_ledger_value_date(str(ledger_path))
    assert db_dt == "2026-12-11"
    assert led_dt == "2026-12-11"

    stale, _ = lh.is_market_db_stale_for_ledger(db_dt, led_dt)
    assert stale is True

    # Add a fresh Dec 14 closing bar -> no longer stale
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT INTO price_data VALUES ('AAPL', '2026-12-14', 232.0)")
        conn.commit()

    db_dt_fresh = lh.get_latest_market_db_date(str(db_path))
    stale_after, _ = lh.is_market_db_stale_for_ledger(db_dt_fresh, led_dt)
    assert stale_after is False


def test_lambda_handler_routes_cache_refresh_and_skips_stale_trade(tmp_path):
    lh = _import_lambda_handler()

    # 1. cache_refresh routing
    with patch.object(lh, "handle_cache_refresh", return_value={"statusCode": 200, "body": '{"action":"cache_refresh"}'}) as mock_ref:
        resp = lh.handler({"action": "cache_refresh"}, None)
        assert resp["statusCode"] == 200
        mock_ref.assert_called_once()

    # 2. Stale DB skips trading cleanly without calling main.py
    with (
        patch.object(lh, "cleanup_tmp"),
        patch.object(lh, "setup_tmp_dirs"),
        patch.object(lh, "download_from_s3"),
        patch.object(lh, "download_from_github"),
        patch.object(lh, "get_latest_market_db_date", return_value="2026-12-11"),
        patch.object(lh, "get_latest_ledger_value_date", return_value="2026-12-11"),
    ):
        resp = lh.handler({"strategy": "ml"}, None)
        assert resp["statusCode"] == 200
        body = json.loads(resp["body"])
        assert body["skipped"] is True
        assert body["db_latest_date"] == "2026-12-11"


def test_trigger_snapshot_workflow_handles_success_and_error_gracefully():
    lh = _import_lambda_handler()

    with patch.object(lh, "GITHUB_PAT", "test-token"), patch.object(
        lh, "_github_api_request", return_value={"status": 204}
    ) as mock_req:
        assert lh.trigger_snapshot_workflow() is True
        assert mock_req.called

    with patch.object(lh, "GITHUB_PAT", "test-token"), patch.object(
        lh, "_github_api_request", side_effect=RuntimeError("HTTP 403 Forbidden")
    ):
        # Must fail gracefully (never raise) so fallback cron handles snapshot sync
        assert lh.trigger_snapshot_workflow() is False


def test_add_spy_benchmark_drops_nan_rows_and_writes_strict_json(tmp_path, monkeypatch):
    """Trailing NaN rows from yfinance must be filtered so strict JSON never contains NaN."""
    import numpy as np
    from scripts.utils import compute_portfolio_snapshot as cps

    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()

    fake_hist = pd.DataFrame(
        {"Close": [500.0, 510.0, np.nan]},
        index=pd.to_datetime(["2026-12-15", "2026-12-16", "2026-12-17"]),
    )
    fake_hist.index.name = "Date"

    fake_ticker = MagicMock()
    fake_ticker.history.return_value = fake_hist
    fake_yf = MagicMock()
    fake_yf.Ticker.return_value = fake_ticker

    snap = {"price_date": "2026-12-17", "portfolios": {}}
    with patch.dict(sys.modules, {"yfinance": fake_yf}):
        cps.add_spy_benchmark(snap)

    bench = snap["benchmark"]
    assert bench["end_date"] == "2026-12-16"
    assert bench["end_price"] == 510.0
    assert bench["return_pct"] == 2.0
    assert bench["value"] == 10200.0

    raw_text = (tmp_path / "data" / "spy_benchmark.json").read_text()
    assert "NaN" not in raw_text
    parsed = json.loads(raw_text)
    assert len(parsed["portfolio_history"]) == 2

