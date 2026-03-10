"""
estrategia02: HODL ETH puro
Baseline: convierte TODO a ETH en el primer tick y no hace nada más.
Lógica: si ETH sube más que BTC en el periodo, gana.
Ventaja: 0 turnover, máximo simple.
"""

DEFAULT_FEE = 0.0003

try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class HodlEthStrategy:
        """Buy all ETH with BTC on tick 1, then hold forever."""

        def __init__(self):
            self.done = False

        def on_data(self, market_data, balances):
            if self.done:
                return None

            if "token_1/token_2" not in market_data:
                return None

            cross_price = float(market_data["token_1/token_2"]["close"])
            fee = float(market_data.get("fee", DEFAULT_FEE))
            btc_qty = float(balances.get("token_2", 0))

            self.done = True

            if btc_qty > 1e-6 and cross_price > 1e-12:
                eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                return [{"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy}]
            return None

    strategy = HodlEthStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
