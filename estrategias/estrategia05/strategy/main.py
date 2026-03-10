"""
estrategia05: Bollinger Bands Breakout
Opera cuando el precio rompe las bandas de Bollinger (media ± 2σ).
- Precio ETH cruza banda superior → sobrecomprado → rotar a BTC
- Precio ETH cruza banda inferior → sobrevendido  → rotar a ETH
Re-evalúa cada 30 ticks (30min) para capturar breakouts más rápido.
Usa ventana de 120 periodos para las bandas.
"""

from collections import deque
import math

DEFAULT_FEE = 0.0003


def _bollinger(prices: list, period: int = 120, num_std: float = 2.0):
    """Returns (middle, upper, lower) Bollinger Bands."""
    if len(prices) < period:
        return None, None, None
    window = prices[-period:]
    mean = sum(window) / period
    variance = sum((p - mean) ** 2 for p in window) / period
    std = math.sqrt(variance)
    return mean, mean + num_std * std, mean - num_std * std


try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class BollingerBreakoutStrategy:
        """
        Bollinger Bands breakout rotation strategy.
        Rotates ETH <-> BTC based on ETH price breaking Bollinger bands.
        Period: 120 candles (2h), 2 standard deviations.
        Re-evaluates every 30 ticks.
        """

        PERIOD        = 120
        NUM_STD       = 2.0
        EVAL_INTERVAL = 30
        WARM_UP_TICKS = 130
        MIN_QTY       = 1e-6

        POS_ETH  = "eth"
        POS_BTC  = "btc"
        POS_NONE = "none"

        def __init__(self):
            self.tick = 0
            self.position = self.POS_NONE
            self.price_history_eth = deque(maxlen=self.PERIOD + 10)

        def on_data(self, market_data, balances):
            self.tick += 1

            if "token_1/fiat" not in market_data:
                return None
            if "token_1/token_2" not in market_data:
                return None

            price_eth   = float(market_data["token_1/fiat"]["close"])
            cross_price = float(market_data["token_1/token_2"]["close"])
            fee         = float(market_data.get("fee", DEFAULT_FEE))

            self.price_history_eth.append(price_eth)

            if self.tick < self.WARM_UP_TICKS:
                return None
            if self.tick % self.EVAL_INTERVAL != 0:
                return None

            mid, upper, lower = _bollinger(list(self.price_history_eth), self.PERIOD, self.NUM_STD)
            if mid is None:
                return None

            actions = []

            # Price above upper band → ETH overbought → rotate to BTC
            if price_eth >= upper and self.position != self.POS_BTC:
                eth_qty = float(balances.get("token_1", 0))
                if eth_qty > self.MIN_QTY:
                    actions.append({"pair": "token_1/token_2", "side": "sell", "qty": eth_qty})
                    self.position = self.POS_BTC

            # Price below lower band → ETH oversold → rotate to ETH
            elif price_eth <= lower and self.position != self.POS_ETH:
                btc_qty = float(balances.get("token_2", 0))
                if btc_qty > self.MIN_QTY and cross_price > 1e-12:
                    eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                    actions.append({"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy})
                    self.position = self.POS_ETH

            return actions if actions else None

    strategy = BollingerBreakoutStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
