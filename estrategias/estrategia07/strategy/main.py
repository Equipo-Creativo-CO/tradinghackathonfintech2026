"""
estrategia07: Adaptive Momentum with Volatility Filter
Combina momentum relativo ETH/BTC con un filtro de volatilidad.
- En alta volatilidad: opera más agresivamente (señal más sensible)
- En baja volatilidad: solo opera con señal fuerte
- Re-evalúa cada 120 ticks (2h) — más conservador para minimizar drawdown
- Usa ATR (Average True Range) normalizado como medida de volatilidad
"""

from collections import deque
import math

DEFAULT_FEE = 0.0003


def _atr(prices: list, period: int = 14) -> float:
    """Approximate ATR using absolute returns (no high/low data available)."""
    if len(prices) < period + 1:
        return 0.0
    tr_values = [abs(prices[i] - prices[i - 1]) for i in range(1, len(prices))]
    return sum(tr_values[-period:]) / period


def _momentum(prices: list, lookback: int) -> float:
    """Simple price momentum: current / past - 1."""
    if len(prices) <= lookback:
        return 0.0
    return prices[-1] / prices[-(lookback + 1)] - 1.0


try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class AdaptiveMomentumStrategy:
        """
        Adaptive momentum strategy with volatility-adjusted thresholds.

        In HIGH volatility (ATR/price > vol_threshold):
          - Uses a tighter momentum differential threshold (0.3%)
          - Signals are more responsive to price changes

        In LOW volatility (ATR/price <= vol_threshold):
          - Uses a wider momentum differential threshold (1.0%)
          - Only acts on strong, confirmed momentum

        Lookbacks: 60, 240, 720 ticks (1h, 4h, 12h).
        Consensus: 2 of 3 must agree.
        Re-evaluates every 120 ticks (2h).
        """

        LOOKBACKS         = [60, 240, 720]
        CONSENSUS         = 2
        WARM_UP_TICKS     = 750
        EVAL_INTERVAL     = 120
        ATR_PERIOD        = 30
        VOL_THRESHOLD     = 0.003   # 0.3% ATR/price = high vol
        DIFF_HIGH_VOL     = 0.003   # threshold in high vol
        DIFF_LOW_VOL      = 0.010   # threshold in low vol
        MIN_QTY           = 1e-6

        POS_ETH  = "eth"
        POS_BTC  = "btc"
        POS_NONE = "none"

        def __init__(self):
            self.tick = 0
            self.position = self.POS_NONE
            maxlen = max(self.LOOKBACKS) + self.ATR_PERIOD + 10
            self.price_history_eth = deque(maxlen=maxlen)
            self.price_history_btc = deque(maxlen=maxlen)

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

            eth_prices = list(self.price_history_eth)
            btc_prices = list(self.price_history_btc)

            # Compute volatility (normalized ATR)
            eth_atr = _atr(eth_prices, self.ATR_PERIOD)
            eth_vol = eth_atr / (price_eth + 1e-12)
            high_vol = eth_vol > self.VOL_THRESHOLD

            # Adaptive threshold
            min_diff = self.DIFF_HIGH_VOL if high_vol else self.DIFF_LOW_VOL

            # Vote across lookbacks
            vote_eth = 0
            vote_btc = 0

            for lb in self.LOOKBACKS:
                mom_eth = _momentum(eth_prices, lb)
                mom_btc = _momentum(btc_prices, lb)
                diff = mom_eth - mom_btc  # positive = ETH outperforming

                if diff > min_diff:
                    vote_eth += 1
                elif diff < -min_diff:
                    vote_btc += 1

            actions = []

            if vote_eth >= self.CONSENSUS and self.position != self.POS_ETH:
                btc_qty = float(balances.get("token_2", 0))
                if btc_qty > self.MIN_QTY and cross_price > 1e-12:
                    eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                    actions.append({"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy})
                    self.position = self.POS_ETH

            elif vote_btc >= self.CONSENSUS and self.position != self.POS_BTC:
                eth_qty = float(balances.get("token_1", 0))
                if eth_qty > self.MIN_QTY:
                    actions.append({"pair": "token_1/token_2", "side": "sell", "qty": eth_qty})
                    self.position = self.POS_BTC

            return actions if actions else None

    strategy = AdaptiveMomentumStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
