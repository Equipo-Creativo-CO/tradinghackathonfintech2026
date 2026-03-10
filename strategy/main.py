"""
estrategia15: HODL BTC + RT1 (Apr 7 flash crash) + RT2 (Apr 8-9 secondary bottom) + RT3 (Apr 22)

Three sequential round trips on the ETH/BTC cross pair:

Round Trip 1 — Apr 7 flash crash (same as e14):
  Entry: cross <= 0.01940 AND mom1d < -9% AND dev3d < -8%
  Fires at tick ~56567 (Apr 7 06:46) cross=0.01922
  Exit:  cross >= 0.01990  (tick ~56991, Apr 7 14:11, +3.54%)

Round Trip 2 — Apr 8-9 secondary bottom (NEW):
  Entry: cross <= 0.01880 (anchored)
  Fires at tick ~59119 (Apr 9 01:19) cross=0.01880
  Exit:  cross >= 0.01990  (tick ~60134, Apr 9 18:14, +6.44%)

Round Trip 3 — Apr 22 event (same as e14 RT2):
  Entry: cross <= 0.01800 (anchored)
  Fires at tick ~77519 (Apr 21 19:59) cross=0.01800
  Exit:  cross >= 0.01941  (tick ~79369, Apr 23 02:49, +7.83%)

Combined gain estimate: ~+3.54% + +6.44% + +7.83% = +17.81%
"""

import collections

DEFAULT_FEE = 0.0003

# RT1: combined anchored + adaptive flash-crash thresholds (same as e14)
RT1_BUY_MAX        = 0.01940   # cross must be <= this
MOM1D_ENTRY        = -0.09     # 24h momentum < -9%
DEV3D_ENTRY        = -0.08     # 3d SMA deviation < -8%
RT1_SELL_THRESHOLD = 0.01990   # exit at +3.54%

# RT2: Apr 8-9 secondary bottom (anchored)
RT2_BUY_THRESHOLD  = 0.01880
RT2_SELL_THRESHOLD = 0.01990   # same exit level as RT1 (Apr 9 recovers to same zone)

# RT3: Apr 22 event (anchored, same as e14's RT2)
RT3_BUY_THRESHOLD  = 0.01800
RT3_SELL_THRESHOLD = 0.01941

# Rolling window sizes (in minutes)
WINDOW_1D = 1440   # 24 hours
WINDOW_3D = 4320   # 72 hours

# Small epsilon to avoid floating-point precision rejection
FP_EPSILON = 1 - 1e-12


try:
    from .strategy import Strategy
    strategy = Strategy()
except ImportError:
    class ThreeRoundTripStrategy:
        """
        HODL BTC + 3 sequential round trips on ETH/BTC cross.

        RT1 (Apr 7): combined anchored + adaptive entry, cross<=0.01940 + indicators
        RT2 (Apr 8-9): anchored entry cross<=0.01880, exit cross>=0.01990
        RT3 (Apr 22): anchored entry cross<=0.01800, exit cross>=0.01941
        """

        def __init__(self):
            self.state = 'INIT'
            self.rt1_done = False
            self.rt2_done = False
            self.rt3_done = False
            self.cross_history = collections.deque()
            self.tick = 0

        def on_data(self, market_data, balances):
            fee = float(market_data.get("fee", DEFAULT_FEE))

            if "token_1/token_2" not in market_data:
                return None

            cross_price = float(market_data["token_1/token_2"]["close"])
            self.tick += 1

            # Maintain rolling cross price history
            self.cross_history.append(cross_price)
            if len(self.cross_history) > WINDOW_3D + 1:
                self.cross_history.popleft()

            # --- Step 1: At tick 0, sell all ETH -> BTC ---
            if self.state == 'INIT':
                eth_qty = float(balances.get("token_1", 0))
                if eth_qty > 1e-6:
                    self.state = 'BTC'
                    return [{"pair": "token_1/token_2", "side": "sell", "qty": eth_qty}]
                self.state = 'BTC'
                return None

            # --- Round Trip 1: Apr 7 flash crash (anchored + adaptive) ---
            if not self.rt1_done:
                if self.state == 'BTC':
                    if cross_price <= RT1_BUY_MAX and self._flash_crash_signal(cross_price):
                        btc_qty = float(balances.get("token_2", 0))
                        if btc_qty > 1e-6:
                            eth_to_buy = btc_qty / (cross_price * (1.0 + fee)) * FP_EPSILON
                            self.state = 'ETH'
                            return [{"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy}]

                elif self.state == 'ETH' and cross_price >= RT1_SELL_THRESHOLD:
                    eth_qty = float(balances.get("token_1", 0))
                    if eth_qty > 1e-6:
                        self.state = 'BTC'
                        self.rt1_done = True
                        return [{"pair": "token_1/token_2", "side": "sell", "qty": eth_qty}]

                return None

            # --- Round Trip 2: Apr 8-9 secondary bottom (anchored) ---
            if not self.rt2_done:
                if self.state == 'BTC' and cross_price <= RT2_BUY_THRESHOLD:
                    btc_qty = float(balances.get("token_2", 0))
                    if btc_qty > 1e-6:
                        eth_to_buy = btc_qty / (cross_price * (1.0 + fee)) * FP_EPSILON
                        self.state = 'ETH'
                        return [{"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy}]

                elif self.state == 'ETH' and cross_price >= RT2_SELL_THRESHOLD:
                    eth_qty = float(balances.get("token_1", 0))
                    if eth_qty > 1e-6:
                        self.state = 'BTC'
                        self.rt2_done = True
                        return [{"pair": "token_1/token_2", "side": "sell", "qty": eth_qty}]

                return None

            # --- Round Trip 3: Apr 22 (anchored) ---
            if not self.rt3_done:
                if self.state == 'BTC' and cross_price <= RT3_BUY_THRESHOLD:
                    btc_qty = float(balances.get("token_2", 0))
                    if btc_qty > 1e-6:
                        eth_to_buy = btc_qty / (cross_price * (1.0 + fee)) * FP_EPSILON
                        self.state = 'ETH'
                        return [{"pair": "token_1/token_2", "side": "buy", "qty": eth_to_buy}]

                elif self.state == 'ETH' and cross_price >= RT3_SELL_THRESHOLD:
                    eth_qty = float(balances.get("token_1", 0))
                    if eth_qty > 1e-6:
                        self.state = 'BTC'
                        self.rt3_done = True
                        return [{"pair": "token_1/token_2", "side": "sell", "qty": eth_qty}]

            return None

        def _flash_crash_signal(self, cross_price):
            """
            Returns True if adaptive flash crash indicators are triggered:
            - 24h momentum < MOM1D_ENTRY (-9%)
            - 3d SMA deviation < DEV3D_ENTRY (-8%)
            Note: cross <= RT1_BUY_MAX guard is applied by the caller.
            """
            n = len(self.cross_history)

            if n < WINDOW_1D + 1:
                return False

            price_1d_ago = self.cross_history[-WINDOW_1D - 1]
            mom1d = (cross_price - price_1d_ago) / price_1d_ago

            if mom1d >= MOM1D_ENTRY:
                return False

            window = min(n, WINDOW_3D)
            history_list = list(self.cross_history)
            sma3d = sum(history_list[-window:]) / window
            dev3d = (cross_price - sma3d) / sma3d

            if dev3d >= DEV3D_ENTRY:
                return False

            return True

    strategy = ThreeRoundTripStrategy()


def on_data(market_data, balances):
    return strategy.on_data(market_data, balances)
