"""
estrategia04: RSI + SMA Crossover híbrido (versión actual en producción)
Re-evalúa cada 60 ticks. SMA(20/60) + RSI(14).
Solo opera cuando ambas señales coinciden.
Referencia: la estrategia que obtuvo 0.3552 en la competición.
"""

from collections import deque

DEFAULT_FEE = 0.0003


def _compute_rsi(prices: list, period: int = 14) -> float:
    if len(prices) < period + 1:
        return 50.0
    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]
    gains  = [max(c, 0.0) for c in changes[-period:]]
    losses = [abs(min(c, 0.0)) for c in changes[-period:]]
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss < 1e-12:
        return 100.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def _sma(prices: list, period: int) -> float:
    if len(prices) < period:
        return prices[-1] if prices else 0.0
    return sum(prices[-period:]) / period


try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class HybridRsiSmaCrossStrategy:
        WARM_UP_TICKS  = 120
        EVAL_INTERVAL  = 60
        SMA_FAST       = 20
        SMA_SLOW       = 60
        RSI_PERIOD     = 14
        RSI_OVERSOLD   = 40
        RSI_OVERBOUGHT = 60
        POSITION_SIZE  = 1.0
        MIN_QTY        = 1e-6

        POS_ETH  = "eth"
        POS_BTC  = "btc"
        POS_NONE = "none"

        def __init__(self):
            self.tick = 0
            self.position = self.POS_NONE
            maxlen = self.SMA_SLOW + self.RSI_PERIOD + 10
            self.price_history_eth = deque(maxlen=maxlen)
            self.price_history_btc = deque(maxlen=maxlen)

        def _compute_signal(self) -> str:
            eth_prices = list(self.price_history_eth)
            btc_prices = list(self.price_history_btc)
            if len(eth_prices) < self.SMA_SLOW:
                return "hold"

            eth_fast = _sma(eth_prices, self.SMA_FAST)
            eth_slow = _sma(eth_prices, self.SMA_SLOW)
            eth_rsi  = _compute_rsi(eth_prices, self.RSI_PERIOD)
            btc_fast = _sma(btc_prices, self.SMA_FAST)
            btc_slow = _sma(btc_prices, self.SMA_SLOW)
            btc_rsi  = _compute_rsi(btc_prices, self.RSI_PERIOD)

            eth_score = (1 if eth_fast > eth_slow else -1)
            btc_score = (1 if btc_fast > btc_slow else -1)

            if eth_rsi < self.RSI_OVERSOLD:
                eth_score += 1
            elif eth_rsi > self.RSI_OVERBOUGHT:
                eth_score -= 1

            if btc_rsi < self.RSI_OVERSOLD:
                btc_score += 1
            elif btc_rsi > self.RSI_OVERBOUGHT:
                btc_score -= 1

            if eth_score > btc_score and eth_score > 0:
                return "eth"
            elif btc_score > eth_score and btc_score > 0:
                return "btc"
            return "hold"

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

            self.price_history_eth.append(price_eth)
            self.price_history_btc.append(price_btc)

            if self.tick < self.WARM_UP_TICKS:
                return None
            if self.tick % self.EVAL_INTERVAL != 0:
                return None

            signal = self._compute_signal()
            if signal == "hold" or signal == self.position:
                return None

            actions = []
            if signal == "eth" and self.position != self.POS_ETH:
                btc_qty = float(balances.get("token_2", 0)) * self.POSITION_SIZE
                if btc_qty > self.MIN_QTY and cross_price > 1e-12:
                    eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                    actions.append({"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy})
                    self.position = self.POS_ETH
            elif signal == "btc" and self.position != self.POS_BTC:
                eth_qty = float(balances.get("token_1", 0)) * self.POSITION_SIZE
                if eth_qty > self.MIN_QTY:
                    actions.append({"pair": "token_1/token_2", "side": "sell", "qty": eth_qty})
                    self.position = self.POS_BTC

            return actions if actions else None

    strategy = HybridRsiSmaCrossStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
