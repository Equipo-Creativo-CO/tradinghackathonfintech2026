"""
estrategia03: Momentum multi-lookback (versión original mejorada)
Evalúa momentum ETH vs BTC en ventanas 60/120/240 ticks.
Decide UNA vez en el tick 240, luego HODL.
CONSENSO mínimo: 2 de 3 ventanas deben coincidir.
Más rápido que la original (tick 720), captura momentum de 4h.
"""

from collections import deque

DEFAULT_FEE = 0.0003

try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class MomentumFastStrategy:
        """
        Multi-lookback momentum, decisión única en tick 240.
        Ventanas: 60m (1h), 120m (2h), 240m (4h).
        Consenso: 2 de 3.
        """

        LOOKBACKS  = [60, 120, 240]
        MIN_DIFF   = 0.001   # 0.1% — más sensible que la original
        CONSENSUS  = 2
        WAIT_TICKS = 240

        def __init__(self):
            self.tick = 0
            self.decided = False
            self.price_history_eth = deque(maxlen=260)
            self.price_history_btc = deque(maxlen=260)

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

            if self.decided:
                return None
            if len(self.price_history_eth) < self.WAIT_TICKS:
                return None

            eth_buf = list(self.price_history_eth)
            btc_buf = list(self.price_history_btc)
            n = len(eth_buf)

            vote_btc = 0
            vote_eth = 0

            for lb in self.LOOKBACKS:
                if lb >= n:
                    continue
                eth_ago = eth_buf[-(lb + 1)]
                btc_ago = btc_buf[-(lb + 1)]
                mom_eth = price_eth / eth_ago - 1.0
                mom_btc = price_btc / btc_ago - 1.0
                diff = mom_btc - mom_eth

                if diff > self.MIN_DIFF:
                    vote_btc += 1
                elif diff < -self.MIN_DIFF:
                    vote_eth += 1

            self.decided = True
            actions = []

            if vote_btc >= self.CONSENSUS:
                eth_qty = float(balances.get("token_1", 0))
                if eth_qty > 1e-6:
                    actions.append({"pair": "token_1/token_2", "side": "sell", "qty": eth_qty})

            elif vote_eth >= self.CONSENSUS:
                btc_qty = float(balances.get("token_2", 0))
                if btc_qty > 1e-6 and cross_price > 1e-12:
                    eth_to_buy = btc_qty / (cross_price * (1.0 + fee))
                    actions.append({"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy})

            return actions if actions else None

    strategy = MomentumFastStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
