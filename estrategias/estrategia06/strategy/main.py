"""
estrategia06: MACD Trend Following (versión optimizada con EMA incremental)
Usa el MACD (Moving Average Convergence Divergence) para seguir tendencias.
- MACD = EMA(12) - EMA(26)
- Signal = EMA(9) del MACD
- Actualiza EMA de forma incremental O(1) por tick
- Compara el MACD de ETH vs BTC para decidir cuál tiene mejor tendencia
Re-evalúa cada 60 ticks (1 hora).
"""

from collections import deque

DEFAULT_FEE = 0.0003


class IncrementalEMA:
    """Mantiene una EMA actualizable en O(1) por tick."""

    def __init__(self, period: int):
        self.period = period
        self.k      = 2.0 / (period + 1)
        self.value  = None
        self.count  = 0

    def update(self, price: float) -> float:
        self.count += 1
        if self.value is None:
            self.value = price
        else:
            self.value = price * self.k + self.value * (1.0 - self.k)
        return self.value

    @property
    def ready(self) -> bool:
        return self.count >= self.period


class IncrementalMACD:
    """MACD incremental: EMA(fast) - EMA(slow), con EMA(signal) de la línea MACD."""

    def __init__(self, fast: int = 12, slow: int = 26, signal: int = 9):
        self.ema_fast   = IncrementalEMA(fast)
        self.ema_slow   = IncrementalEMA(slow)
        self.ema_signal = IncrementalEMA(signal)
        self.slow       = slow
        self.signal_period = signal

    def update(self, price: float):
        self.ema_fast.update(price)
        self.ema_slow.update(price)
        if self.ema_slow.ready:
            macd_val = self.ema_fast.value - self.ema_slow.value
            self.ema_signal.update(macd_val)

    @property
    def ready(self) -> bool:
        return self.ema_slow.ready and self.ema_signal.ready

    @property
    def macd_line(self) -> float:
        if not self.ema_slow.ready:
            return 0.0
        return self.ema_fast.value - self.ema_slow.value

    @property
    def signal_line(self) -> float:
        return self.ema_signal.value or 0.0

    @property
    def histogram(self) -> float:
        """Positive = bullish momentum, negative = bearish."""
        return self.macd_line - self.signal_line


try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class MacdTrendStrategy:
        """
        MACD-based trend following strategy (efficient incremental implementation).
        ETH vs BTC MACD histogram comparison every 60 ticks.
        Rotates into whichever asset has a stronger bullish MACD histogram.
        """

        WARM_UP_TICKS  = 200
        EVAL_INTERVAL  = 60
        MIN_QTY        = 1e-6

        POS_ETH  = "eth"
        POS_BTC  = "btc"
        POS_NONE = "none"

        def __init__(self):
            self.tick      = 0
            self.position  = self.POS_NONE
            self.macd_eth  = IncrementalMACD(fast=12, slow=26, signal=9)
            self.macd_btc  = IncrementalMACD(fast=12, slow=26, signal=9)

        def on_data(self, market_data, balances):
            self.tick += 1

            if "token_1/fiat" not in market_data or "token_2/fiat" not in market_data:
                return None
            if "token_1/token_2" not in market_data:
                return None

            price_eth   = float(market_data["token_1/fiat"]["close"])
            price_btc   = float(market_data["token_2/fiat"]["close"])
            cross_price = float(market_data["token_1/token_2"]["close"])
            fee         = float(market_data.get("fee", DEFAULT_FEE))

            self.macd_eth.update(price_eth)
            self.macd_btc.update(price_btc)

            if self.tick < self.WARM_UP_TICKS:
                return None
            if not self.macd_eth.ready or not self.macd_btc.ready:
                return None
            if self.tick % self.EVAL_INTERVAL != 0:
                return None

            # Normalize histograms by price so they are comparable across assets
            eth_hist_norm = self.macd_eth.histogram / (price_eth + 1e-12)
            btc_hist_norm = self.macd_btc.histogram / (price_btc + 1e-12)

            actions = []

            if eth_hist_norm > btc_hist_norm and eth_hist_norm > 0 and self.position != self.POS_ETH:
                btc_qty = float(balances.get("token_2", 0))
                if btc_qty > self.MIN_QTY and cross_price > 1e-12:
                    eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                    actions.append({"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy})
                    self.position = self.POS_ETH

            elif btc_hist_norm > eth_hist_norm and btc_hist_norm > 0 and self.position != self.POS_BTC:
                eth_qty = float(balances.get("token_1", 0))
                if eth_qty > self.MIN_QTY:
                    actions.append({"pair": "token_1/token_2", "side": "sell", "qty": eth_qty})
                    self.position = self.POS_BTC

            return actions if actions else None

    strategy = MacdTrendStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
