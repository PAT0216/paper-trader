import sys
import argparse
import time
from datetime import datetime
from src.utils.config import load_config
from src.data import loader
from src.data.validator import DataValidator
# Note: trainer and predictor are imported conditionally to avoid XGBoost issues
from src.trading import portfolio
from src.trading.risk_manager import RiskManager, RiskLimits, DrawdownController
from src.backtesting.costs import TransactionCostModel
from src.strategies import get_strategy, list_strategies
import numpy as np
import pandas as pd

def main():
    # Use registry for dynamic strategy choices
    available_strategies = list_strategies()
    
    parser = argparse.ArgumentParser(description="AI Paper Trader")
    parser.add_argument("--mode", choices=["trade", "train", "backtest"], default="trade", help="Mode of operation")
    parser.add_argument("--strategy", choices=available_strategies, default="momentum", help=f"Strategy: {', '.join(available_strategies)}")
    parser.add_argument("--portfolio", default="default", help="Portfolio ID (e.g., 'momentum', 'ml') for isolated ledgers")
    args = parser.parse_args()

    
    # 1. Load Configuration
    try:
        config = load_config()
        
        # Check for dynamic universe (S&P 500)
        universe_type = config.get('universe', {}).get('type', 'config')
        
        if universe_type == 'sp500':
            # First try cached tickers (fast, reliable)
            cached_tickers_file = 'data/sp500_tickers.txt'
            try:
                with open(cached_tickers_file, 'r') as f:
                    tickers = [line.strip() for line in f if line.strip()]
                print(f" Loaded {len(tickers)} S&P 500 stocks from cache")
            except FileNotFoundError:
                # Fallback to Wikipedia (slow, may fail)
                print(" Cache not found, fetching S&P 500 from Wikipedia...")
                from src.data.universe import fetch_sp500_tickers, get_mega_caps
                try:
                    tickers = fetch_sp500_tickers()
                    # Save to cache for next time
                    with open(cached_tickers_file, 'w') as f:
                        f.write('\n'.join(tickers))
                    print(f"   Loaded {len(tickers)} stocks and saved to cache")
                except Exception as e:
                    print(f"    S&P 500 fetch failed: {e}")
                    tickers = get_mega_caps()
        else:
            # Use tickers from config
            tickers = config['tickers']
        
        print(f"--- 🤖 AI Paper Trader | Mode: {args.mode.upper()} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ---")
        print(f"Universe: {len(tickers)} tickers")
    except Exception as e:
        print(f" Configuration Error: {e}")
        sys.exit(1)

    # 2. Fetch Data (always include currently held tickers so delisted/removed holdings stay priced & stop-lossed)
    pf = None
    held_tickers = []
    if args.mode == "trade":
        pf = portfolio.Portfolio(portfolio_id=args.portfolio, start_cash=config['portfolio']['initial_cash'])
        held_tickers = list(pf.get_holdings().keys())
        fetch_tickers = list(dict.fromkeys(list(tickers) + held_tickers))
    else:
        fetch_tickers = list(tickers)

    print("Fetching market data...")
    print(" Using CACHE-ONLY mode (cache refreshed daily by separate workflow)")
    data_dict = loader.fetch_from_cache_only(fetch_tickers)
    
    if len(data_dict) < 50:
        print(f"  Only {len(data_dict)} tickers in cache, falling back to API fetch...")
        data_dict = loader.fetch_data(fetch_tickers, period=config['model']['training_period'])
    
    if not data_dict:
        print(" Failed to fetch data.")
        sys.exit(1)

    # Preserve latest prices for all held tickers BEFORE candidate filtering
    raw_prices = {}
    for t in held_tickers:
        if t in data_dict and not data_dict[t].empty:
            px = data_dict[t]['Close'].iloc[-1]
            if pd.notna(px) and px > 0:
                raw_prices[t] = float(px)
    
    # 2a. Instantiate strategy BEFORE validation so strategy-specific rules apply
    strategy = get_strategy(args.strategy)

    # Validate Data Quality (DataValidator + strategy.validate_data)
    if args.strategy == "momentum":
        print("\n--- Data Validation (Momentum) ---")
        data_dict = strategy.validate_data(data_dict)
        print(f" {len(data_dict)} tickers passed Momentum validation ({strategy.lookback_days}+ days, liquidity filters)")
        if len(data_dict) < 50:
            print(f"  Warning: Only {len(data_dict)} tickers available, need at least 50")
    else:
        print(f"\n--- Validating Data Quality ({strategy.get_display_name()}) ---")
        validator = DataValidator()
        validation_results = validator.validate_data_dict(data_dict)
        
        invalid_tickers = [ticker for ticker, result in validation_results.items() if not result.is_valid]
        if invalid_tickers:
            print(f"  Removing {len(invalid_tickers)} invalid tickers: {invalid_tickers[:10]}{'...' if len(invalid_tickers) > 10 else ''}")
            for ticker in invalid_tickers:
                del data_dict[ticker]
        
        validator.print_validation_summary(validation_results)
        data_dict = strategy.validate_data(data_dict)
        print(f" {len(data_dict)} tickers passed strategy history requirements")
    
    if not data_dict:
        print(" No valid data after validation.")
        sys.exit(1)
        
    # Build current prices dict (merging preserved prices for existing holdings) and derive market bar date
    current_prices = dict(raw_prices)
    nan_price_tickers = []
    latest_dates = []
    for t, df in data_dict.items():
        price = df['Close'].iloc[-1]
        if pd.notna(price) and price > 0:
            current_prices[t] = float(price)
            if len(df.index) > 0:
                latest_dates.append(pd.to_datetime(df.index[-1]))
        else:
            nan_price_tickers.append(t)

    market_date = max(latest_dates).strftime("%Y-%m-%d") if latest_dates else datetime.now().strftime("%Y-%m-%d")
    print(f" Market bar date: {market_date}")
    
    if nan_price_tickers:
        print(f"  Warning: {len(nan_price_tickers)} tickers have invalid prices, skipping: {nan_price_tickers[:5]}{'...' if len(nan_price_tickers) > 5 else ''}")

    # 3. Operations based on Mode
    if args.mode == "train" or (args.mode == "trade" and config['model']['retrain_daily']):
        if strategy.needs_training():
            print(f" Training {strategy.get_display_name()} Model via strategy.train()...")
            strategy.train(data_dict)
        else:
            print(f" {strategy.get_display_name()} - no training required")
        
    if args.mode == "backtest":
        print("Use scripts/backtests/run_backtest.py or scripts/validation/v2_replay_comparison.py for backtesting.")
        sys.exit(1)

    if args.mode == "trade":
        print(f"\n--- Generating Signals (Strategy: {args.strategy.upper()}) ---")
        if pf is None:
            pf = portfolio.Portfolio(portfolio_id=args.portfolio, start_cash=config['portfolio']['initial_cash'])
        cost_model = TransactionCostModel()  # 5 bps slippage for realistic execution
        current_holdings = pf.get_holdings()

        # Check rebalance cadence using last BUY date so daily stop-loss SELLs never block monthly rebalance
        is_rebalance_day = True
        if hasattr(strategy, "should_rebalance"):
            last_rebalance_date = pf.get_last_buy_date()
            is_rebalance_day = strategy.should_rebalance(market_date, last_rebalance_date)
            print(f" Rebalance check ({args.strategy}): is_rebalance_day={is_rebalance_day} (market_date={market_date}, last_buy={last_rebalance_date})")

        signals = {}
        expected_returns = {}

        if is_rebalance_day:
            expected_returns = strategy.rank_universe(data_dict)
            if not expected_returns:
                print("No valid scores from strategy")
                sys.exit(1)

            if args.strategy == "momentum":
                signals = strategy.generate_signals(data_dict, scores=expected_returns, use_top_n=True)
            else:
                signals = strategy.generate_signals(data_dict, scores=expected_returns)

            sorted_preds = sorted(expected_returns.items(), key=lambda x: x[1], reverse=True)
            buy_count = sum(1 for a in signals.values() if a == "BUY")
            sell_count = sum(1 for a in signals.values() if a == "SELL")
            print(f"\n Cross-Sectional Ranking ({strategy.get_display_name()}):")
            print(f"   Universe: {len(sorted_preds)} stocks | BUY={buy_count}, SELL={sell_count}")
            if sorted_preds:
                print(f"   Score range: [{sorted_preds[-1][1]:.4f}, {sorted_preds[0][1]:.4f}]")

            # Strategy-aware model validation gate (only applies to return-prediction ML strategy)
            if args.strategy == "ml":
                EXTREME_THRESHOLD = 0.20
                extreme_count = sum(1 for r in expected_returns.values() if abs(r) > EXTREME_THRESHOLD)
                extreme_pct = extreme_count / max(len(expected_returns), 1)
                if extreme_pct > 0.50:
                    print(f"\n MODEL VALIDATION FAILURE: {extreme_count}/{len(expected_returns)} ({extreme_pct:.0%}) predictions exceed +/-{EXTREME_THRESHOLD:.0%}. Halting buys.")
                    signals = {t: ("HOLD" if a == "BUY" else a) for t, a in signals.items()}
                else:
                    print(f"\n Model validation passed: {extreme_pct:.1%} extreme predictions")
        else:
            print(" Non-rebalance day: skipping new signals (running daily stop-loss & drawdown checks only)")
            
        print("\n--- Executing Trades ---")
        
        # Load risk settings from config
        risk_config = config.get('risk', {})
        risk_limits = RiskLimits(
            max_position_pct=risk_config.get('max_position_pct', 0.15),
            max_sector_pct=risk_config.get('max_sector_pct', 0.30),
            min_cash_buffer=config['portfolio']['min_cash_buffer'],
            drawdown_warning=risk_config.get('drawdown_warning', 0.15),
            drawdown_halt=risk_config.get('drawdown_halt', 0.20),
            drawdown_liquidate=risk_config.get('drawdown_liquidate', 0.25)
        )
        risk_mgr = RiskManager(risk_limits=risk_limits)
        
        # Initialize drawdown controller seeded with persisted ledger peak equity
        drawdown_ctrl = DrawdownController(
            warning_threshold=risk_limits.drawdown_warning,
            halt_threshold=risk_limits.drawdown_halt,
            liquidate_threshold=risk_limits.drawdown_liquidate
        )
        historical_peak = pf.get_peak_portfolio_value()
        drawdown_ctrl.update(historical_peak)
        
        portfolio_value = pf.get_portfolio_value(current_prices)
        drawdown_ctrl.update(portfolio_value)
        print(f"\n Portfolio: ${portfolio_value:,.2f} (Peak: ${drawdown_ctrl.peak_value:,.2f}) | {drawdown_ctrl.get_status()}")
        
        # ==================== STOP-LOSS CHECK ====================
        stop_loss_pct = risk_config.get('stop_loss_pct', 0.15)
        stop_losses_triggered = pf.check_stop_losses(current_prices, stop_loss_pct)
        
        if stop_losses_triggered:
            print("\n STOP-LOSS TRIGGERED:")
            for ticker, current, entry, loss_pct in stop_losses_triggered:
                print(f"   {ticker}: {loss_pct:.1%} loss (entry=${entry:.2f}, now=${current:.2f})")
                signals[ticker] = "SELL"
        # ==================== END STOP-LOSS ====================

        # ==================== EMERGENCY DRAWDOWN LIQUIDATION ====================
        if drawdown_ctrl.should_liquidate() and current_holdings:
            print(f"\n EMERGENCY DRAWDOWN LIQUIDATION TRIGGERED ({drawdown_ctrl.current_drawdown:.1%}): trimming positions by 50%")
            for ticker, held_shares in list(current_holdings.items()):
                if signals.get(ticker) == "SELL":
                    continue  # Full exit already queued
                trim_shares = int(held_shares // 2)
                if trim_shares > 0 and ticker in current_prices:
                    raw_price = current_prices[ticker]
                    exec_price, _ = cost_model.calculate_execution_price('SELL', raw_price, trim_shares)
                    if pf.record_trade(
                        ticker, "SELL", exec_price, trim_shares,
                        strategy=args.strategy, trade_date=market_date, current_prices=current_prices
                    ):
                        print(f" LIQUIDATION TRIM: SOLD {trim_shares} of {ticker} at ${exec_price:.2f}")
            current_holdings = pf.get_holdings()
            portfolio_value = pf.get_portfolio_value(current_prices)
        # ==================== END EMERGENCY LIQUIDATION ====================
        
        # Check drawdown status
        position_multiplier = drawdown_ctrl.get_position_multiplier()
        if position_multiplier < 1.0:
            print(f" Position sizing reduced to {position_multiplier:.0%} due to drawdown")
        
        # Display current risk metrics
        if current_holdings:
            sector_exposure = risk_mgr.get_sector_exposure_summary(
                current_holdings, current_prices, portfolio_value
            )
            print("\n Current Sector Exposure:")
            for sector, pct in sorted(sector_exposure.items(), key=lambda x: x[1], reverse=True):
                print(f"   {sector}: {pct:.1%}")
        
        # Sells
        for ticker, action in signals.items():
            if action == "SELL" and ticker in current_holdings:
                if ticker not in current_prices:
                    print(f"  {ticker}: Skip SELL - No valid price data")
                    continue
                
                shares = current_holdings[ticker]
                raw_price = current_prices[ticker]
                exec_price, _ = cost_model.calculate_execution_price('SELL', raw_price, shares)
                
                is_valid, reason = risk_mgr.validate_trade(
                    ticker, "SELL", shares, exec_price,
                    current_holdings, current_prices,
                    pf.get_last_balance(), portfolio_value
                )
                
                if not is_valid:
                    print(f"  {ticker}: Trade rejected - {reason}")
                    continue
                
                if pf.record_trade(
                    ticker, "SELL", exec_price, shares,
                    strategy=args.strategy, trade_date=market_date, current_prices=current_prices
                ):
                    print(f" SOLD {shares} of {ticker} at ${exec_price:.2f} (mkt: ${raw_price:.2f})")

        # Buys with Risk-Adjusted Position Sizing
        buy_candidates = sorted(
            [(t, expected_returns.get(t, 0.0)) for t, a in signals.items() if a == "BUY"],
            key=lambda x: x[1],
            reverse=True
        )
        
        if position_multiplier == 0.0:
            print(" Buys halted due to drawdown - skipping all buy orders")
            buy_candidates = []
        
        if buy_candidates:
            current_holdings = pf.get_holdings()
            cash = pf.get_last_balance()
            portfolio_value = pf.get_portfolio_value(current_prices)
            available_cash = cash - config['portfolio']['min_cash_buffer']

            # Optional causal 21-day volatility risk model (graceful fallback to trailing vol)
            vol_risk_model = None
            try:
                import os as _os
                vol_model_path = "models/vol_risk_model.joblib"
                if _os.path.exists(vol_model_path):
                    from src.forecasting.volatility_model import VolatilityRiskModel
                    vol_risk_model = VolatilityRiskModel.load(vol_model_path)
                    print(f" Loaded causal volatility risk model ({vol_risk_model.model_type}) for position sizing")
            except Exception as _vol_err:
                print(f" Volatility risk model unavailable (using trailing vol): {_vol_err}")
                vol_risk_model = None
            
            if available_cash > 0:
                print(f"\n Available Cash for Buys: ${available_cash:.2f}")
                
                for ticker, exp_ret in buy_candidates:
                    if ticker not in current_prices:
                        print(f" {ticker}: Skip - No valid price data")
                        continue
                    
                    raw_price = current_prices[ticker]
                    exec_price, _ = cost_model.calculate_execution_price('BUY', raw_price, 1)

                    pred_vol = (
                        vol_risk_model.predict_latest_volatility(data_dict[ticker])
                        if vol_risk_model is not None
                        else None
                    )
                    
                    shares, sizing_reason = risk_mgr.calculate_position_size(
                        ticker=ticker,
                        current_price=exec_price,
                        available_cash=available_cash,
                        portfolio_value=portfolio_value,
                        historical_data=data_dict[ticker],
                        current_holdings=current_holdings,
                        current_prices=current_prices,
                        predicted_volatility=pred_vol,
                    )
                    
                    if position_multiplier < 1.0 and shares > 0:
                        original_shares = shares
                        shares = int(shares * position_multiplier)
                        if shares < original_shares:
                            sizing_reason += f", drawdown={position_multiplier:.0%}"
                    
                    if shares == 0:
                        print(f" {ticker}: Skip - {sizing_reason}")
                        continue
                    
                    exec_price, _ = cost_model.calculate_execution_price('BUY', raw_price, shares)
                    
                    is_valid, validation_reason = risk_mgr.validate_trade(
                        ticker, "BUY", shares, exec_price,
                        current_holdings, current_prices,
                        cash, portfolio_value
                    )
                    
                    if not is_valid:
                        print(f"  {ticker}: Trade rejected - {validation_reason}")
                        continue
                    
                    if pf.record_trade(
                        ticker, "BUY", exec_price, shares,
                        strategy=args.strategy,
                        momentum_score=exp_ret if args.strategy == "momentum" else None,
                        trade_date=market_date,
                        current_prices=current_prices
                    ):
                        print(f" BOUGHT {shares} of {ticker} at ${exec_price:.2f} (mkt: ${raw_price:.2f}) | {sizing_reason}")
                        current_holdings = pf.get_holdings()
                        cash = pf.get_last_balance()
                        available_cash = cash - config['portfolio']['min_cash_buffer']
            else:
                print(f"  Insufficient cash for new positions (need buffer of ${config['portfolio']['min_cash_buffer']:.2f})")
        
        # Final portfolio summary
        total_val = pf.get_portfolio_value(current_prices)
        print(f"\n Total Portfolio Value: ${total_val:.2f}")
        
        # Risk metrics
        print("\n Risk Metrics:")
        current_holdings = pf.get_holdings()
        if current_holdings:
            var = risk_mgr.calculate_portfolio_var(
                current_holdings, current_prices, data_dict, confidence=0.95
            )
            if var is not None:
                var_pct = (var / total_val) * 100 if total_val > 0 else 0
                print(f"   1-Day VaR (95%): ${var:.2f} ({var_pct:.2f}% of portfolio)")
            
            sector_exposure = risk_mgr.get_sector_exposure_summary(
                current_holdings, current_prices, total_val
            )
            if sector_exposure:
                print(f"   Largest Sector Exposure: {max(sector_exposure.items(), key=lambda x: x[1])[0]} ({max(sector_exposure.values()):.1%})")

if __name__ == "__main__":
    main()
