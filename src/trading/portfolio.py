import pandas as pd
import os
from collections import deque
from datetime import datetime
from typing import Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from src.trading.ledger_utils import compute_cash_and_holdings_from_df

DEFAULT_STOP_LOSS_PCT = 0.08  # 8% stop-loss from entry price
MARKET_TZ = ZoneInfo("America/New_York")


def _default_market_date() -> str:
    """Return current date in US Eastern market timezone."""
    return datetime.now(MARKET_TZ).strftime("%Y-%m-%d")


class Portfolio:
    """
    Portfolio manager with support for multiple isolated portfolios.
    
    Each portfolio has its own ledger file for independent tracking.
    """
    
    def __init__(self, portfolio_id: str = "default", start_cash: float = 100000.0):
        """
        Initialize portfolio.
        
        Args:
            portfolio_id: Unique identifier (e.g., 'momentum', 'ml')
            start_cash: Starting capital (default $100k)
        """
        self.portfolio_id = portfolio_id
        self.start_cash = start_cash
        
        # Each portfolio has its own ledger file
        if portfolio_id == "default":
            self.ledger_file = "data/ledgers/ledger.csv"
        else:
            self.ledger_file = f"data/ledgers/ledger_{portfolio_id}.csv"
        
        # Enhanced columns with strategy tracking
        self.columns = [
            "date", "ticker", "action", "price", "shares", "amount", 
            "cash_balance", "total_value", "strategy", "momentum_score"
        ]
        
        if os.path.exists(self.ledger_file):
            self.ledger = pd.read_csv(self.ledger_file)
            # Add new columns if missing (backwards compatibility)
            for col in ['strategy', 'momentum_score']:
                if col not in self.ledger.columns:
                    self.ledger[col] = ''
        else:
            # Define dtypes explicitly to avoid FutureWarning on concat
            self.ledger = pd.DataFrame({
                "date": pd.Series(dtype="str"),
                "ticker": pd.Series(dtype="str"),
                "action": pd.Series(dtype="str"),
                "price": pd.Series(dtype="float64"),
                "shares": pd.Series(dtype="int64"),
                "amount": pd.Series(dtype="float64"),
                "cash_balance": pd.Series(dtype="float64"),
                "total_value": pd.Series(dtype="float64"),
                "strategy": pd.Series(dtype="str"),
                "momentum_score": pd.Series(dtype="object")
            })
            # Initialize with starting cash
            self._add_entry(
                _default_market_date(), "CASH", "DEPOSIT", 
                1.0, start_cash, start_cash, start_cash, start_cash,
                strategy="", momentum_score=None
            )

    def _add_entry(self, date, ticker, action, price, shares, amount, 
                   cash_balance, total_value, strategy="momentum", momentum_score=None):
        new_entry = pd.DataFrame([{
            "date": date,
            "ticker": ticker,
            "action": action,
            "price": round(float(price), 4),
            "shares": int(shares),
            "amount": round(float(amount), 2),
            "cash_balance": round(float(cash_balance), 2),
            "total_value": round(float(total_value), 2),
            "strategy": strategy,
            "momentum_score": round(momentum_score, 4) if momentum_score is not None else ""
        }])
        self.ledger = pd.concat([self.ledger, new_entry], ignore_index=True)
        os.makedirs(os.path.dirname(self.ledger_file) or ".", exist_ok=True)
        self.ledger.to_csv(self.ledger_file, index=False)

    def get_last_balance(self) -> float:
        """
        Compute authoritative cash balance by replaying DEPOSIT, BUY, and SELL rows.
        Ignores PORTFOLIO,VALUE snapshot rows so cash state is never zeroed out.
        """
        if self.ledger.empty:
            return float(self.start_cash)
        _, cash = compute_cash_and_holdings_from_df(self.ledger, default_cash=self.start_cash)
        return float(cash)

    def get_holdings(self) -> Dict[str, int]:
        """
        Returns a dictionary of current holdings {ticker: shares}.
        """
        if self.ledger.empty:
            return {}
        holdings, _ = compute_cash_and_holdings_from_df(self.ledger, default_cash=self.start_cash)
        return holdings

    def get_peak_portfolio_value(self) -> float:
        """
        Return historical high-water mark of portfolio value across ledger history
        (DEPOSIT initial capital and PORTFOLIO,VALUE rows) for cross-run DrawdownController persistence.
        """
        if self.ledger.empty:
            return float(self.start_cash)

        candidates = []
        deposits = self.ledger[self.ledger["action"] == "DEPOSIT"]
        if not deposits.empty:
            dep_sum = pd.to_numeric(deposits["amount"], errors="coerce").dropna().sum()
            if dep_sum > 0:
                candidates.append(float(dep_sum))

        value_rows = self.ledger[
            (self.ledger["ticker"] == "PORTFOLIO") & (self.ledger["action"] == "VALUE")
        ]
        if not value_rows.empty:
            vals = pd.to_numeric(value_rows["total_value"], errors="coerce").dropna()
            if not vals.empty:
                candidates.append(float(vals.max()))

        return max(candidates) if candidates else float(self.start_cash)

    def get_last_trade_date(self) -> Optional[str]:
        """Return YYYY-MM-DD of the most recent BUY/SELL trade, or None."""
        if self.ledger.empty:
            return None
        trades = self.ledger[
            (self.ledger["ticker"] != "CASH")
            & (self.ledger["ticker"] != "PORTFOLIO")
            & (self.ledger["action"].isin(["BUY", "SELL"]))
        ]
        if trades.empty:
            return None
        dates = trades["date"].astype(str).str[:10]
        return str(dates.max())

    def get_last_buy_date(self) -> Optional[str]:
        """
        Return YYYY-MM-DD of the most recent BUY trade, or None.
        Used for monthly rebalance gating so daily stop-loss SELLs never block monthly rebalancing.
        """
        if self.ledger.empty:
            return None
        buys = self.ledger[
            (self.ledger["ticker"] != "CASH")
            & (self.ledger["ticker"] != "PORTFOLIO")
            & (self.ledger["action"] == "BUY")
        ]
        if buys.empty:
            return None
        dates = buys["date"].astype(str).str[:10]
        return str(dates.max())
    
    def get_entry_prices(self) -> Dict[str, float]:
        """
        Calculate weighted average entry price for currently OPEN lots using FIFO accounting.
        Closed lots are consumed chronologically so re-entering a previously sold ticker
        uses only the new open lot cost basis.
        
        Returns:
            Dict of {ticker: avg_entry_price}
        """
        if self.ledger.empty:
            return {}

        lots: Dict[str, deque] = {}
        ordered = self.ledger.sort_values("date", kind="mergesort")

        for _, row in ordered.iterrows():
            ticker = str(row.get("ticker", "")).strip()
            action = str(row.get("action", "")).strip().upper()
            if ticker in ("CASH", "PORTFOLIO") or action not in ("BUY", "SELL"):
                continue

            shares = row.get("shares", 0)
            shares = 0 if pd.isna(shares) else int(shares)
            price = row.get("price", 0.0)
            price = 0.0 if pd.isna(price) else float(price)
            if shares <= 0:
                continue

            if action == "BUY":
                lots.setdefault(ticker, deque()).append([shares, price])
            elif action == "SELL":
                q = lots.get(ticker)
                to_sell = shares
                while q and to_sell > 0:
                    lot_shares, _ = q[0]
                    if lot_shares <= to_sell:
                        to_sell -= lot_shares
                        q.popleft()
                    else:
                        q[0][0] -= to_sell
                        to_sell = 0
                if q is not None and not q:
                    del lots[ticker]

        entry_prices: Dict[str, float] = {}
        for ticker, q in lots.items():
            total_shares = sum(s for s, _ in q)
            total_cost = sum(s * p for s, p in q)
            if total_shares > 0:
                entry_prices[ticker] = total_cost / total_shares

        return entry_prices
    
    def check_stop_losses(
        self, 
        current_prices: Dict[str, float], 
        stop_loss_pct: float = DEFAULT_STOP_LOSS_PCT
    ) -> List[Tuple[str, float, float, float]]:
        """
        Check which positions have breached stop-loss threshold.
        
        Args:
            current_prices: Dict of {ticker: current_price}
            stop_loss_pct: Stop-loss threshold (default 8%)
            
        Returns:
            List of (ticker, current_price, entry_price, loss_pct) for triggered stops
        """
        triggered = []
        holdings = self.get_holdings()
        entry_prices = self.get_entry_prices()
        
        for ticker, shares in holdings.items():
            if ticker not in current_prices or ticker not in entry_prices:
                continue
            
            current = current_prices[ticker]
            entry = entry_prices[ticker]
            
            if entry <= 0:
                continue
            
            loss_pct = (entry - current) / entry
            
            if loss_pct >= stop_loss_pct:
                triggered.append((ticker, current, entry, loss_pct))
        
        return triggered
    
    def get_portfolio_value(self, current_prices):
        """
        Calculate total portfolio value (Cash + Holdings Value).
        current_prices: dict {ticker: price}
        """
        cash = self.get_last_balance()
        holdings_value = 0.0
        
        holdings = self.get_holdings()
        for t, shares in holdings.items():
            price = current_prices.get(t, 0.0)
            holdings_value += shares * price
                
        return cash + holdings_value

    def get_positions(self) -> Dict[str, Dict]:
        """
        Returns a dictionary of current positions with detailed info.
        Format: {ticker: {'ticker': t, 'shares': s, 'avg_price': p}}
        """
        positions = {}
        holdings = self.get_holdings()
        entry_prices = self.get_entry_prices()
        
        for ticker, shares in holdings.items():
            positions[ticker] = {
                'ticker': ticker,
                'shares': shares,
                'avg_price': entry_prices.get(ticker, 0.0)
            }
        return positions

    def has_traded_today(self, ticker, date=None):
        """
        Checks if a trade for the given ticker has already occurred on the given market date.
        """
        if date is None:
            date = _default_market_date()
        date = str(date)[:10]
            
        if self.ledger.empty:
            return False
            
        today_trades = self.ledger[
            (self.ledger["date"].astype(str).str[:10] == date) & 
            (self.ledger["ticker"] == ticker) &
            (self.ledger["action"].isin(["BUY", "SELL"]))
        ]
        return not today_trades.empty

    def record_trade(
        self,
        ticker,
        action,
        price,
        shares,
        strategy="momentum",
        momentum_score=None,
        trade_date: Optional[str] = None,
        current_prices: Optional[Dict[str, float]] = None,
    ):
        """
        Records a trade and updates the ledger.
        
        Args:
            ticker: Stock symbol
            action: 'BUY' or 'SELL'
            price: Trade price
            shares: Number of shares
            strategy: Strategy that generated this trade (default: 'momentum')
            momentum_score: Momentum score if applicable
            trade_date: Market bar date YYYY-MM-DD (defaults to US Eastern today)
            current_prices: Optional current market prices for mark-to-market total_value
        """
        date = str(trade_date)[:10] if trade_date else _default_market_date()
        shares = int(shares)
        if shares <= 0 or pd.isna(price) or price <= 0:
            return False
        
        # Safety: Idempotency Check
        if self.has_traded_today(ticker, date):
            print(f"Skipping {ticker}: Already traded on {date}.")
            return False

        current_cash = self.get_last_balance()
        holdings = self.get_holdings()
        amount = round(float(price) * shares, 2)
        
        if action == "BUY":
            if current_cash + 1e-6 < amount:
                print(f"Insufficient funds to buy {ticker} (need ${amount:.2f}, have ${current_cash:.2f})")
                return False
            new_cash = max(0.0, current_cash - amount)
            new_holdings = dict(holdings)
            new_holdings[ticker] = new_holdings.get(ticker, 0) + shares
        elif action == "SELL":
            held = holdings.get(ticker, 0)
            if shares > held:
                print(f"Cannot sell {shares} of {ticker}, only hold {held}")
                return False
            new_cash = current_cash + amount
            new_holdings = dict(holdings)
            remaining = held - shares
            if remaining > 0:
                new_holdings[ticker] = remaining
            else:
                new_holdings.pop(ticker, None)
        else:
            return False
        
        # Calculate mark-to-market portfolio value (fall back to entry prices if current_prices unavailable)
        entry_prices = self.get_entry_prices()
        price_lookup = dict(entry_prices)
        if current_prices:
            price_lookup.update(current_prices)
        price_lookup[ticker] = float(price)

        position_value = sum(
            qty * price_lookup.get(t, 0.0)
            for t, qty in new_holdings.items()
        )
        total_value = new_cash + position_value
            
        self._add_entry(
            date, ticker, action, price, shares, amount, new_cash, total_value,
            strategy=strategy, momentum_score=momentum_score
        ) 
        return True
