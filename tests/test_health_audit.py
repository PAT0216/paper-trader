"""Unit tests for the daily ledger & snapshot health audit script."""

from __future__ import annotations

import json
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.utils.health_audit import audit_ledger, run_health_audit


def test_audit_ledger_passes_clean_ledger(tmp_path):
    csv_path = tmp_path / "ledger_ml.csv"
    csv_path.write_text(
        "date,ticker,action,price,shares,amount,cash_balance,total_value,strategy,momentum_score\n"
        "2026-01-01,CASH,DEPOSIT,1.0,10000,10000.0,10000.0,10000.0,ml,\n"
        "2026-01-02,AAPL,BUY,100.0,10,1000.0,9000.0,10000.0,ml,\n"
        "2026-01-02,PORTFOLIO,VALUE,1.0,0,0.0,9000.0,10050.0,ml,\n"
    )
    rep = audit_ledger(str(csv_path))
    assert rep["status"] == "HEALTHY"
    assert rep["open_positions"] == 1
    assert rep["replayed_cash"] == 9000.0
    assert rep["cash_drift"] == 0.0
    assert rep["issues"] == []


def test_audit_ledger_flags_cash_wipeout_and_oversell(tmp_path):
    csv_path = tmp_path / "ledger_bad.csv"
    csv_path.write_text(
        "date,ticker,action,price,shares,amount,cash_balance,total_value,strategy,momentum_score\n"
        "2026-01-01,CASH,DEPOSIT,1.0,10000,10000.0,10000.0,10000.0,ml,\n"
        "2026-01-02,AAPL,BUY,100.0,10,1000.0,9000.0,10000.0,ml,\n"
        "2026-01-03,AAPL,SELL,105.0,15,1575.0,10575.0,10575.0,ml,\n"
        "2026-01-03,PORTFOLIO,VALUE,1.0,0,0.0,0.0,10575.0,ml,\n"
    )
    rep = audit_ledger(str(csv_path))
    assert rep["status"] == "ALERT"
    assert rep["oversells"] == 1
    assert rep["zero_cash_wipeouts"] == 1


def test_run_health_audit_on_live_repo_is_healthy():
    rep = run_health_audit(repo_root=REPO_ROOT, s3_db_bytes=554_000_000, s3_db_modified="2026-12-16T06:00:00Z")
    assert rep["overall_status"] == "HEALTHY"
    assert rep["s3_cache"]["status"] == "HEALTHY"
    assert rep["issues"] == []
    for pid in ("momentum", "ml", "lstm"):
        assert rep["strategies"][pid]["status"] == "HEALTHY"
        assert rep["strategies"][pid]["snapshot_nav_drift"] == 0.0
