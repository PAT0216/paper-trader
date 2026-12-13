"""
Ledger Utilities - Functions for parsing and updating trade ledgers.

Extracted from compute_portfolio_snapshot.py for reusability.
"""

import os
import pandas as pd
from typing import Dict, Tuple
from datetime import datetime


def get_ledger_portfolio_value(ledger_path: str) -> Tuple[float, str]:
    """
    Get the latest PORTFOLIO,VALUE entry from the ledger.
    This is the authoritative source of truth for portfolio value.
    
    Args:
        ledger_path: Path to the ledger CSV file
        
    Returns:
        Tuple of (portfolio_value, date_str)
    """
    if not os.path.exists(ledger_path):
        return 0, ""
    
    df = pd.read_csv(ledger_path)
    if df.empty:
        return 0, ""
    
    # Filter to PORTFOLIO,VALUE rows only
    value_rows = df[(df['ticker'] == 'PORTFOLIO') & (df['action'] == 'VALUE')]
    
    if value_rows.empty:
        return 0, ""
    
    # Get the latest entry
    value_rows = value_rows.sort_values('date')
    latest = value_rows.iloc[-1]
    
    # The value is stored in 'total_value' or 'cash_balance' column
    value = latest.get('total_value', latest.get('cash_balance', 0))
    date_str = str(latest['date'])[:10]
    
    return float(value), date_str


def compute_cash_and_holdings_from_df(
    df: pd.DataFrame,
    default_cash: float = 0.0
) -> Tuple[Dict[str, int], float]:
    """
    Replay DEPOSIT, BUY, and SELL rows in chronological order (stable sort)
    to compute authoritative holdings and cash balance.

    PORTFOLIO,VALUE rows are ignored so daily snapshots never corrupt cash state.
    """
    if df is None or df.empty:
        return {}, float(default_cash)

    holdings: Dict[str, int] = {}
    cash = 0.0

    # Stable mergesort preserves file order for same-day trades
    ordered = df.sort_values('date', kind='mergesort')

    for _, row in ordered.iterrows():
        action = str(row.get('action', '')).strip().upper()
        ticker = str(row.get('ticker', '')).strip()
        if ticker == 'PORTFOLIO' or action == 'VALUE':
            continue

        amount = row.get('amount', 0.0)
        amount = 0.0 if pd.isna(amount) else float(amount)
        shares = row.get('shares', 0)
        shares = 0 if pd.isna(shares) else int(shares)

        if action == 'DEPOSIT':
            fallback_bal = row.get('cash_balance', 0.0)
            fallback_bal = 0.0 if pd.isna(fallback_bal) else float(fallback_bal)
            cash += amount if amount > 0 else fallback_bal
        elif action == 'BUY':
            if amount <= 0 and shares > 0:
                price = row.get('price', 0.0)
                price = 0.0 if pd.isna(price) else float(price)
                amount = price * shares
            cash -= amount
            holdings[ticker] = holdings.get(ticker, 0) + shares
        elif action == 'SELL':
            if amount <= 0 and shares > 0:
                price = row.get('price', 0.0)
                price = 0.0 if pd.isna(price) else float(price)
                amount = price * shares
            held = holdings.get(ticker, 0)
            if shares > held:
                print(f"  Warning: SELL {shares} {ticker} exceeds held {held}; clamping position to 0")
            cash += amount
            remaining = held - shares
            if remaining > 0:
                holdings[ticker] = remaining
            elif ticker in holdings:
                del holdings[ticker]

    return holdings, round(cash, 6)


def get_current_holdings_from_ledger(ledger_path: str) -> Tuple[Dict[str, int], float]:
    """
    Parse ledger to get current holdings and cash balance.

    IMPORTANT: Cash is calculated from transaction amounts, NOT from the
    cash_balance column (which may be incorrect in legacy ledgers).

    Args:
        ledger_path: Path to the ledger CSV file

    Returns:
        Tuple of (holdings_dict, cash_balance)
    """
    if not os.path.exists(ledger_path):
        return {}, 0.0

    df = pd.read_csv(ledger_path)
    if df.empty:
        return {}, 0.0

    return compute_cash_and_holdings_from_df(df, default_cash=0.0)


def append_portfolio_value_to_ledger(
    ledger_path: str, 
    value: float, 
    date_str: str, 
    strategy: str,
    cash_balance: float = None
) -> bool:
    """
    Append a PORTFOLIO,VALUE row to the ledger for the given date.
    
    This ensures the ledger has a daily record of portfolio value,
    which is used by the dashboard chart. Only appends if no entry
    exists for this date yet. Writes actual cash balance (never 0.0 sentinel)
    so downstream consumers never lose cash state.
    
    Args:
        ledger_path: Path to the ledger CSV file
        value: Portfolio value to record
        date_str: Date string (YYYY-MM-DD)
        strategy: Strategy name for logging
        cash_balance: Optional actual cash balance; computed from ledger if omitted
        
    Returns:
        True if appended, False if already exists or error
    """
    if not os.path.exists(ledger_path):
        return False
    
    try:
        df = pd.read_csv(ledger_path)
        
        # Check if we already have an entry for this date
        existing = df[(df['ticker'] == 'PORTFOLIO') & 
                      (df['action'] == 'VALUE') & 
                      (df['date'].astype(str).str[:10] == date_str)]
        
        if not existing.empty:
            print(f"  {strategy}: Already has entry for {date_str}")
            return False

        if cash_balance is None:
            _, cash_balance = compute_cash_and_holdings_from_df(df, default_cash=0.0)
        
        # Create new row matching ledger format
        new_row = pd.DataFrame([{
            'date': date_str,
            'ticker': 'PORTFOLIO',
            'action': 'VALUE',
            'price': 1.0,
            'shares': 0,
            'amount': 0.0,
            'cash_balance': round(float(cash_balance), 2),
            'total_value': round(value, 2),
            'strategy': strategy
        }])
        
        # Append to ledger
        df = pd.concat([df, new_row], ignore_index=True)
        df.to_csv(ledger_path, index=False)
        print(f"  {strategy}: Appended value ${value:,.2f} (cash ${cash_balance:,.2f}) for {date_str}")
        return True
        
    except Exception as e:
        print(f"  {strategy}: Error appending value - {e}")
        return False
