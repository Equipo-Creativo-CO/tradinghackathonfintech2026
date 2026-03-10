"""
estrategia01: HODL BTC puro
Baseline: convierte TODO a BTC en el primer tick disponible y no hace nada más.
Lógica: si BTC sube más que ETH en el periodo, gana. Si no, pierde.
Ventaja: 0 turnover, máximo simple.
"""

DEFAULT_FEE = 0.0003

try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class HodlBtcStrategy:
        """Sell all ETH for BTC on tick 1, then hold forever."""

        def __init__(self):
            self.done = False

        def on_data(self, market_data, balances):
            if self.done:
                return None

            if "token_1/token_2" not in market_data:
                return None

            cross_price = float(market_data["token_1/token_2"]["close"])
            fee = float(market_data.get("fee", DEFAULT_FEE))
            eth_qty = float(balances.get("token_1", 0))

            self.done = True

            if eth_qty > 1e-6:
                return [{"pair": "token_1/token_2", "side": "sell", "qty": eth_qty}]
            return None

    strategy = HodlBtcStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
