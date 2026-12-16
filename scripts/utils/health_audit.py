"""
Daily Portfolio & Ledger Integrity Health Audit.

Pure Python standard-library verifier that replays all strategy ledgers,
checks cash/share/duplicate-date invariants, reconciles against
`data/portfolio_snapshot.json`, records S3 cache metadata, and writes
a compact telemetry report to `data/health_status.json`.

Strictly read-only with respect to ledgers, snapshots, models, and dashboard code.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

STRATEGIES = ("momentum", "ml", "lstm")


def audit_ledger(ledger_path: str) -> Dict[str, Any]:
    """Replay a single strategy ledger CSV and return accounting invariants."""
    if not os.path.exists(ledger_path):
        return {"exists": False, "status": "MISSING", "issues": ["ledger_missing"]}

    cash = 10000.0
    holdings: Dict[str, float] = {}
    val_dates: List[str] = []
    neg_cash_count = 0
    oversell_count = 0
    zero_cash_wipeouts = 0
    last_cb: Optional[float] = None
    last_val_date: Optional[str] = None
    last_val_nav: Optional[float] = None
    trade_count = 0
    row_count = 0

    with open(ledger_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            row_count += 1
            act = str(row.get("action", "")).strip().upper()
            tkr = str(row.get("ticker", "")).strip()
            dt = str(row.get("date", "")).strip()[:10]
            try:
                sh = float(row.get("shares") or 0.0)
            except ValueError:
                sh = 0.0
            try:
                amt = float(row.get("amount") or 0.0)
            except ValueError:
                amt = 0.0
            try:
                cb = float(row.get("cash_balance")) if row.get("cash_balance") not in (None, "") else None
            except ValueError:
                cb = None
            try:
                tv = float(row.get("total_value")) if row.get("total_value") not in (None, "") else None
            except ValueError:
                tv = None

            if cb is not None:
                last_cb = cb

            if tkr == "CASH" and act in ("DEPOSIT", "INIT"):
                cash = amt
            elif tkr == "PORTFOLIO" and act == "VALUE":
                val_dates.append(dt)
                last_val_date = dt
                last_val_nav = tv
                if cb is not None and abs(cb) < 1e-6 and cash > 1.0:
                    zero_cash_wipeouts += 1
            elif act == "BUY":
                trade_count += 1
                cash -= abs(amt)
                holdings[tkr] = holdings.get(tkr, 0.0) + sh
                if cash < -1e-2:
                    neg_cash_count += 1
            elif act == "SELL":
                trade_count += 1
                held = holdings.get(tkr, 0.0)
                if sh > held + 1e-6:
                    oversell_count += 1
                remaining = max(0.0, held - sh)
                if remaining <= 1e-9:
                    holdings.pop(tkr, None)
                else:
                    holdings[tkr] = remaining
                cash += abs(amt)

    dup_dates = [d for d, cnt in Counter(val_dates).items() if cnt > 1]
    cash_diff = round(abs(cash - last_cb), 2) if last_cb is not None else None

    issues: List[str] = []
    if zero_cash_wipeouts > 0:
        issues.append(f"zero_cash_wipeouts={zero_cash_wipeouts}")
    if neg_cash_count > 0:
        issues.append(f"negative_cash_rows={neg_cash_count}")
    if oversell_count > 0:
        issues.append(f"oversell_rows={oversell_count}")
    if dup_dates:
        issues.append(f"duplicate_value_dates={len(dup_dates)}")
    if cash_diff is not None and cash_diff > 0.05:
        issues.append(f"cash_replay_drift={cash_diff:.2f}")

    return {
        "exists": True,
        "status": "HEALTHY" if not issues else "ALERT",
        "rows": row_count,
        "trades": trade_count,
        "open_positions": len(holdings),
        "replayed_cash": round(cash, 2),
        "ledger_cash": round(last_cb, 2) if last_cb is not None else None,
        "cash_drift": cash_diff,
        "last_value_date": last_val_date,
        "last_nav": round(last_val_nav, 2) if last_val_nav is not None else None,
        "zero_cash_wipeouts": zero_cash_wipeouts,
        "oversells": oversell_count,
        "negative_cash_rows": neg_cash_count,
        "duplicate_value_dates": len(dup_dates),
        "issues": issues,
    }


def run_health_audit(
    repo_root: str = ".",
    s3_db_bytes: Optional[int] = None,
    s3_db_modified: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full read-only health audit across ledgers, snapshot, and S3 metadata."""
    snap_path = os.path.join(repo_root, "data", "portfolio_snapshot.json")
    snapshot: Dict[str, Any] = {}
    if os.path.exists(snap_path):
        with open(snap_path, "r") as f:
            snapshot = json.load(f)

    strategies_report: Dict[str, Any] = {}
    all_issues: List[str] = []

    for pid in STRATEGIES:
        lpath = os.path.join(repo_root, "data", "ledgers", f"ledger_{pid}.csv")
        rep = audit_ledger(lpath)
        snap_p = snapshot.get("portfolios", {}).get(pid, {})
        snap_val = snap_p.get("value")
        snap_cash = snap_p.get("cash")

        nav_drift = None
        if rep.get("last_nav") is not None and snap_val is not None:
            nav_drift = round(abs(float(rep["last_nav"]) - float(snap_val)), 2)
            if nav_drift > 0.05:
                rep["issues"].append(f"snapshot_nav_drift={nav_drift:.2f}")
                rep["status"] = "ALERT"

        snap_cash_drift = None
        if rep.get("replayed_cash") is not None and snap_cash is not None:
            snap_cash_drift = round(abs(float(rep["replayed_cash"]) - float(snap_cash)), 2)
            if snap_cash_drift > 0.05:
                rep["issues"].append(f"snapshot_cash_drift={snap_cash_drift:.2f}")
                rep["status"] = "ALERT"

        rep["snapshot_nav"] = round(float(snap_val), 2) if snap_val is not None else None
        rep["snapshot_nav_drift"] = nav_drift
        rep["snapshot_cash_drift"] = snap_cash_drift
        strategies_report[pid] = rep
        for issue in rep.get("issues", []):
            all_issues.append(f"{pid}:{issue}")

    s3_info: Dict[str, Any] = {
        "market_db_bytes": s3_db_bytes,
        "market_db_last_modified": s3_db_modified,
        "status": "UNKNOWN",
    }
    if s3_db_bytes is not None:
        if s3_db_bytes >= 100_000_000:
            s3_info["status"] = "HEALTHY"
        else:
            s3_info["status"] = "ALERT"
            all_issues.append(f"s3:market_db_small={s3_db_bytes}")

    now_utc = datetime.now(timezone.utc)
    return {
        "checked_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checked_date_utc": now_utc.strftime("%Y-%m-%d"),
        "overall_status": "HEALTHY" if not all_issues else "ALERT",
        "snapshot_price_date": snapshot.get("price_date"),
        "s3_cache": s3_info,
        "strategies": strategies_report,
        "issues": all_issues,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Daily ledger and snapshot integrity health audit")
    parser.add_argument("--repo-root", default=".")
    parser.add_argument("--output", default="data/health_status.json")
    parser.add_argument("--s3-db-bytes", type=int, default=None)
    parser.add_argument("--s3-db-modified", default=None)
    args = parser.parse_args()

    report = run_health_audit(
        repo_root=args.repo_root,
        s3_db_bytes=args.s3_db_bytes,
        s3_db_modified=args.s3_db_modified,
    )

    out_path = os.path.join(args.repo_root, args.output) if not os.path.isabs(args.output) else args.output
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print(
        f"Health Audit [{report['overall_status']}] @ {report['checked_at_utc']} | "
        f"price_date={report['snapshot_price_date']} | issues={len(report['issues'])}"
    )
    for pid, rep in report["strategies"].items():
        print(
            f"  {pid:9s}: {rep['status']} | NAV={rep.get('last_nav')} | "
            f"cash={rep.get('replayed_cash')} (drift={rep.get('cash_drift')}) | "
            f"pos={rep.get('open_positions')}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
