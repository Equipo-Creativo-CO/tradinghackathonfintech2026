"""CLI: python -m exchange.engine path/to/submission.tgz"""
import argparse, importlib.util, time, tarfile, tempfile, sys, json, os
import uuid
from pathlib import Path
import numpy as np
import pandas as pd

# --- Score helpers -------------------------------------------------------

MINUTES_PER_YEAR = 365 * 24 * 60
ANNUALIZATION_FACTOR = np.sqrt(MINUTES_PER_YEAR)
EPSILON = 1e-9


def _sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / MINUTES_PER_YEAR
    return float(ANNUALIZATION_FACTOR * excess.mean() / (excess.std(ddof=1) + EPSILON))


def _max_drawdown(equity: np.ndarray) -> float:
    cummax = np.maximum.accumulate(equity)
    return float(((equity - cummax) / cummax).min())


def compute_score(equity: np.ndarray, turnover: float) -> dict:
    rets = np.diff(equity) / equity[:-1]
    s = _sharpe(rets)
    dd = _max_drawdown(equity)
    sharpe_c = 0.7 * s
    dd_c = 0.2 * abs(dd)
    turnover_c = 0.1 * (turnover / 1e6)
    score = sharpe_c - dd_c - turnover_c
    return {
        "score": score,
        "sharpe": s,
        "max_drawdown": dd,
        "sharpe_contribution": sharpe_c,
        "drawdown_penalty": dd_c,
        "turnover_penalty": turnover_c,
    }

# --- Core Engine ---------------------------------------------------------

class Trader:
    """Trader supporting multiple trading pairs and currencies."""

    def __init__(self, balances, fee):
        # Initialize balances for each currency
        self.balances = balances
        self.fee = fee

        # Track market prices for each pair
        self.prices = {
            "token_1/fiat": None,
            "token_2/fiat": None,
            "token_1/token_2": None
        }

        # First and last prices for reporting
        self.first_prices = {
            "token_1/fiat": None,
            "token_2/fiat": None,
            "token_1/token_2": None
        }

        # Store the first update timestamp for each pair
        self.first_update = {
            "token_1/fiat": False,
            "token_2/fiat": False,
            "token_1/token_2": False
        }

        # Track portfolio value history
        self.equity_history = []
        self.turnover = 0.0
        self.trade_count = 0
        self.total_fees_paid = 0.0  # Track total fees paid

    def update_market(self, pair, price_data):
        """Update market prices for a specific trading pair"""
        # Store the updated price
        self.prices[pair] = price_data["close"]

        # Store first price for each pair (for reporting)
        if not self.first_update[pair]:
            self.first_prices[pair] = price_data["close"]
            self.first_update[pair] = True

        # Calculate total portfolio value (in fiat)
        equity = self.calculate_portfolio_value()
        self.equity_history.append(equity)

    def calculate_portfolio_value(self):
        """Calculate total portfolio value in fiat currency"""
        value = self.balances["fiat"]

        # Add token_1 value if we have price data
        if self.prices["token_1/fiat"] is not None:
            value += self.balances["token_1"] * self.prices["token_1/fiat"]

        # Add token_2 value if we have price data
        if self.prices["token_2/fiat"] is not None:
            value += self.balances["token_2"] * self.prices["token_2/fiat"]
        # If token_2/fiat price not available but token_1/fiat and token_1/token_2 are available
        elif self.prices["token_1/fiat"] is not None and self.prices["token_1/token_2"] is not None:
            token2_value_in_token1 = self.balances["token_2"] / self.prices["token_1/token_2"]
            value += token2_value_in_token1 * self.prices["token_1/fiat"]

        return value

    def execute(self, order):
        """Execute a trading order across any supported pair"""
        pair = order["pair"]  # e.g., "token_1/fiat"
        side = order["side"]  # "buy" or "sell"
        qty = float(order["qty"])

        # Split the pair into base and quote currencies
        base, quote = pair.split("/")

        # Get current price for the pair
        price = self.prices[pair]
        if price is None:
            return  # Can't trade without a price

        executed = False

        if side == "buy":
            # Calculate total cost including fee
            base_cost = qty * price
            fee_amount = base_cost * self.fee
            total_cost = base_cost + fee_amount

            # Check if we have enough of the quote currency
            if self.balances[quote] >= total_cost:
                # Deduct quote currency (e.g., fiat)
                self.balances[quote] -= total_cost

                # Add base currency (e.g., token_1)
                self.balances[base] += qty

                # Track turnover and fees
                self.turnover += total_cost
                self.total_fees_paid += fee_amount
                executed = True
                self.trade_count += 1

                # Log the trade
                print(f"  {'BUY' if side == 'buy' else 'SELL':4} | {pair:15} | Qty: {qty:12.6f} | Price: {price:12.6f} | Fee: {fee_amount:12.6f}")

        elif side == "sell":
            # Check if we have enough of the base currency
            if self.balances[base] >= qty:
                # Calculate proceeds after fee
                base_proceeds = qty * price
                fee_amount = base_proceeds * self.fee
                net_proceeds = base_proceeds - fee_amount

                # Add quote currency (e.g., fiat)
                self.balances[quote] += net_proceeds

                # Deduct base currency (e.g., token_1)
                self.balances[base] -= qty

                # Track turnover and fees
                self.turnover += base_proceeds
                self.total_fees_paid += fee_amount
                executed = True
                self.trade_count += 1

                # Log the trade
                print(f"  {'BUY' if side == 'buy' else 'SELL':4} | {pair:15} | Qty: {qty:12.6f} | Price: {price:12.6f} | Fee: {fee_amount:12.6f}")

    def get_balances(self):
        return self.balances.copy()

    def get_summary(self, final_prices):
        return {
            "balances": self.balances.copy(),
            "trade_count": self.trade_count,
            "turnover": self.turnover,
            "total_fees_paid": self.total_fees_paid,
            "final_prices": final_prices
        }

def run_backtest(submission_dir: Path, combined_data: pd.DataFrame, fee: float, balances: dict[str, float]) -> pd.DataFrame:
    """Run a backtest with multiple trading pairs.

    Args:
        submission_dir: Path to the strategy directory
        combined_data: DataFrame containing market data for multiple pairs
        fee: Trading fee (in basis points, e.g., 2 = 0.02%)
        balances: Dictionary of {pair: amount} containing initial balances
    """
    sys.path.insert(0, str(submission_dir))
    strat_mod = importlib.import_module("strategy.main")

    trader = Trader(balances, fee)

    # Record initial balances for display
    initial_balances = balances.copy()

    # Initialize prices with first data point for each pair
    combined_data.sort_values("timestamp", inplace=True)
    first_prices = {k: df.iloc[0]['close'] for k, df in combined_data.groupby("symbol")}

    # Calculate true initial portfolio value including all assets
    initial_portfolio_value = initial_balances["fiat"]
    if "token_1/fiat" in first_prices and initial_balances["token_1"] > 0:
        initial_portfolio_value += initial_balances["token_1"] * first_prices["token_1/fiat"]
    if "token_2/fiat" in first_prices and initial_balances["token_2"] > 0:
        initial_portfolio_value += initial_balances["token_2"] * first_prices["token_2/fiat"]

    trader.equity_history = [initial_portfolio_value]
    result = pd.DataFrame(
        columns=["id", "timestamp", "pair", "side", "qty"],
    )

    # Process data timestamp by timestamp
    for timestamp, group in combined_data.groupby('timestamp'):
        # Update prices for each pair in this timestamp
        market_data = {
            "fee": fee
        }
        for _, row in group.iterrows():
            pair = row['symbol']
            data_dict = row.to_dict()
            # Add fee information to market data so strategies can access it
            market_data[pair] = data_dict
            trader.update_market(pair, data_dict)

        # Get strategy decision based on all available market data and current balances
        current_balances = {
            "fiat": trader.balances["fiat"],
            "token_1": trader.balances["token_1"],
            "token_2": trader.balances["token_2"]
        }
        actions: list[dict] | None = strat_mod.on_data(market_data, current_balances)

        if actions is None:
            continue

        # Add action dictionary to result DataFrame
        for action in actions:
            trader.execute(action)
            action["timestamp"] = timestamp
            action["id"] = str(uuid.uuid4())
            result = pd.concat([result, pd.DataFrame([action])], ignore_index=True)

    return result, trader


# --- CLI --------------------------------------------------------------

def main(args: argparse.Namespace):
    if not os.path.exists(args.data):
        print(f"Error: {args.data} file doesn't exist.")
        sys.exit(1)

    data_df = pd.read_csv(args.data)

    initial_balances = {
        "fiat": args.fiat_balance,
        "token_1": args.token1_balance,
        "token_2": args.token2_balance,
    }

    print("\n" + "=" * 70)
    print("TRADING SUMMARY")
    print("=" * 70)
    print(f"\nInitial Balances:")
    print(f"  FIAT:    {initial_balances['fiat']:>15.2f}")
    print(f"  TOKEN_1: {initial_balances['token_1']:>15.6f}")
    print(f"  TOKEN_2: {initial_balances['token_2']:>15.6f}")

    print(f"\n{'ACTION':<5} | {'PAIR':^15} | {'QTY':>12} | {'PRICE':>12} | {'FEE':>12}")
    print("-" * 70)

    with tempfile.TemporaryDirectory() as td:
        with tarfile.open(args.submission) as tar:
            tar.extractall(path=td)

        # Run backtest
        res, trader = run_backtest(Path(td) / "submission", data_df, args.fee / 10000, initial_balances)

        # Save resulting trades to csv
        res.to_csv(args.output, index=False)

    final_balances = trader.get_balances()
    final_prices = trader.prices.copy()

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)
    print(f"\nFinal Balances:")
    print(f"  FIAT:    {final_balances['fiat']:>15.2f}")
    print(f"  TOKEN_1: {final_balances['token_1']:>15.6f}")
    print(f"  TOKEN_2: {final_balances['token_2']:>15.6f}")

    print(f"\nTrade Statistics:")
    print(f"  Total Trades:        {trader.trade_count:>10}")
    print(f"  Total Turnover:     {trader.turnover:>15.2f}")
    print(f"  Total Fees Paid:    {trader.total_fees_paid:>15.2f}")

    first_prices = trader.first_prices

    initial_value = initial_balances["fiat"]
    if first_prices["token_1/fiat"] and initial_balances["token_1"] > 0:
        initial_value += initial_balances["token_1"] * first_prices["token_1/fiat"]
    if first_prices["token_2/fiat"] and initial_balances["token_2"] > 0:
        initial_value += initial_balances["token_2"] * first_prices["token_2/fiat"]

    final_value = final_balances["fiat"]
    if final_prices["token_1/fiat"] and final_balances["token_1"] > 0:
        final_value += final_balances["token_1"] * final_prices["token_1/fiat"]
    if final_prices["token_2/fiat"] and final_balances["token_2"] > 0:
        final_value += final_balances["token_2"] * final_prices["token_2/fiat"]

    pnl = final_value - initial_value
    pnl_pct = (pnl / initial_value) * 100 if initial_value > 0 else 0

    print(f"\nPortfolio Value:")
    print(f"  Initial Value:      {initial_value:>15.2f}")
    print(f"  Final Value:        {final_value:>15.2f}")
    print(f"  PnL:                {pnl:>15.2f} ({pnl_pct:>+.2f}%)")

    print(f"\nInitial Prices:")
    for pair, price in first_prices.items():
        if price:
            print(f"  {pair:15}: {price:>15.6f}")

    print(f"\nFinal Prices:")
    for pair, price in final_prices.items():
        if price:
            print(f"  {pair:15}: {price:>15.6f}")

    # --- Score calculation ---
    equity_arr = np.array(trader.equity_history)
    sc = compute_score(equity_arr, trader.turnover)
    print(f"\nScore Breakdown:")
    print(f"  Sharpe:             {sc['sharpe']:>15.4f}")
    print(f"  Max Drawdown:       {sc['max_drawdown']:>15.4f}  ({sc['max_drawdown']*100:+.2f}%)")
    print(f"  Turnover:           {trader.turnover:>15.2f}")
    print(f"  0.7 * Sharpe:       {sc['sharpe_contribution']:>15.4f}")
    print(f"  0.2 * |MaxDD|:     {sc['drawdown_penalty']:>15.4f}")
    print(f"  0.1 * T/1M:        {sc['turnover_penalty']:>15.4f}")
    print(f"  SCORE:              {sc['score']:>15.4f}")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("submission", help="Path to submission file")
    p.add_argument("--data", help="Path to data file", default="test.csv")
    p.add_argument("--output", help="Path to output file", default="submission.csv")
    p.add_argument("--token1_balance", help="Initial token_1 balance", type=float, default=0.0)
    p.add_argument("--token2_balance", help="Initial token_2 balance", type=float, default=0.0)
    p.add_argument("--fiat_balance", help="Initial fiat balance", type=float, default=10000.0)
    p.add_argument("--fee", help="Trading fee (in basis points, e.g., 3 = 0.03% = 0.0003)", type=float, default=3.0)
    args = p.parse_args()

    main(args)