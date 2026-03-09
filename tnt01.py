"""Strategy entry point required by the exchange engine."""
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
import datetime

DEFAULT_FEE = 0.0003 # 3 bps = 0.0003 = 0.03%

# Import the strategy implementation
try:
    from .strategy import Strategy # type: ignore
    strategy = Strategy()
except ImportError:
    # Fallback to a default implementation
    class DefaultStrategy:
        def __init__(self):
            self.initialized = False
            self.logged_start = False
            
            # Price history for each pair - this maintains state between calls
            self.price_history = {
                "token_1/fiat": [],
                "token_2/fiat": [],
                "token_1/token_2": []
            }
            
            # Portfolio tracking
            self.portfolio = {
                "token_1/fiat": {"amount": 0.0, "avg_price": 0.0, "max_price": 0.0},
                "token_2/fiat": {"amount": 0.0, "avg_price": 0.0, "max_price": 0.0}
            }
            
            # Strategy parameters - Más agresivos para generar operaciones
            self.rsi_window = 14
            self.ema_window = 50  # Reducido para empezar a operar antes
            self.max_rsi_entry = 60.0  # Aumentado para más señales de compra
            self.dca_drop_percent = 0.015  # Reducido para más entradas DCA
            self.profit_margin = 0.008  # Reducido para tomar beneficios más rápido
            self.trailing_gap = 0.004  # Ajustado para balancear ventas
            self.slot_size = 25.0  # Aumentado para más capital por operación
            self.max_slots = 5
            self.used_slots = 0
            
            # Technical indicators cache
            self.indicators_cache = {}
            
            # Trade counters
            self.trade_count = 0
            self.buy_count = 0
            self.sell_count = 0
    
        def _log(self, message):
            """Simple logging function"""
            timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] {message}")
    
        def _calculate_rsi(self, prices, window=14):
            """Calculate RSI (Relative Strength Index)"""
            if len(prices) < window + 1:
                return 50.0  # Neutral value until we have enough data
            
            deltas = np.diff(prices)
            seed = deltas[:window+1]
            up = seed[seed >= 0].sum() / window
            down = -seed[seed < 0].sum() / window
            rs = up / down if down != 0 else 100
            rsi = 100 - (100 / (1 + rs))
            
            return min(max(rsi, 0), 100)  # Clamp between 0 and 100
    
        def _calculate_ema(self, prices, window=200):
            """Calculate EMA (Exponential Moving Average)"""
            if len(prices) < window:
                return prices[-1] if prices else 0
            
            alpha = 2.0 / (window + 1)
            ema = [prices[0]]
            
            for price in prices[1:]:
                ema.append(alpha * price + (1 - alpha) * ema[-1])
            
            return ema[-1]
    
        def _update_indicators(self, pair, price):
            """Update technical indicators for a given pair"""
            if pair not in self.price_history:
                return
            
            prices = self.price_history[pair]
            if pair not in self.indicators_cache:
                self.indicators_cache[pair] = {}
            
            # Update RSI
            self.indicators_cache[pair]["rsi"] = self._calculate_rsi(prices, self.rsi_window)
            
            # Update EMA
            self.indicators_cache[pair]["ema200"] = self._calculate_ema(prices, self.ema_window)
    
        def _evaluate_buy_signal(self, pair, price, balances):
            """Evaluate if we should buy a given pair"""
            if self.used_slots >= self.max_slots:
                return False
            
            if pair not in self.indicators_cache:
                return False
            
            indicators = self.indicators_cache[pair]
            portfolio_info = self.portfolio[pair]
            
            # Get base currency
            base_currency = pair.split("/")[0]
            
            # Check if we have enough fiat
            required_fiat = self.slot_size * (1 + DEFAULT_FEE)
            if balances["fiat"] < required_fiat:
                self._log(f"   ❌ Saldo insuficiente: tenemos {balances['fiat']}, necesitamos {required_fiat}")
                return False
            
            # Initial entry condition: RSI < max_rsi_entry and price above EMA200
            if portfolio_info["amount"] == 0:
                rsi_condition = indicators["rsi"] < self.max_rsi_entry
                ema_condition = price > indicators["ema200"]
                
                # Log de depuración
                self._log(f"🔍 {pair} - RSI: {indicators['rsi']:.1f}/{self.max_rsi_entry} | Precio: ${price:.2f} | EMA: ${indicators['ema200']:.2f}")
                self._log(f"   Condiciones: RSI_ok={rsi_condition}, EMA_ok={ema_condition}")
                
                if rsi_condition and ema_condition:
                    self._log(f"✅ SEÑAL COMPRA {pair}: RSI={indicators['rsi']:.1f}, Precio=${price:.2f}")
                    return True
            
            # DCA condition: price dropped significantly from average
            else:
                dca_price = portfolio_info["avg_price"] * (1 - self.dca_drop_percent)
                dca_condition = price < dca_price
                
                # Log de depuración
                self._log(f"🔍 {pair} DCA - Precio: ${price:.2f} | Umbral: ${dca_price:.2f} | Condición: {dca_condition}")
                
                if dca_condition:
                    self._log(f"✅ SEÑAL DCA {pair}: Precio=${price:.2f} < Umbral=${dca_price:.2f}")
                    return True
            
            return False
    
        def _evaluate_sell_signal(self, pair, price):
            """Evaluate if we should sell a given pair"""
            if pair not in self.portfolio:
                return False
            
            portfolio_info = self.portfolio[pair]
            if portfolio_info["amount"] == 0:
                return False
            
            # Update max price reached
            if price > portfolio_info["max_price"]:
                portfolio_info["max_price"] = price
            
            # Calculate profit margin
            profit_pct = (price / portfolio_info["avg_price"]) - 1
            profit_condition = profit_pct >= self.profit_margin
            
            # Log de depuración
            self._log(f"🔍 VENTA {pair} - Precio: ${price:.2f} | Avg: ${portfolio_info['avg_price']:.2f}")
            self._log(f"   Profit: {profit_pct:.3%} | Umbral: {self.profit_margin:.1%} | Condición: {profit_condition}")
            
            # Check if we're in profit
            if profit_condition:
                # Trailing stop: sell if price drops from max
                trigger_price = portfolio_info["max_price"] * (1 - self.trailing_gap)
                trailing_condition = price <= trigger_price
                
                # Log de depuración
                self._log(f"   Trailing: Precio=${price:.2f} | Trigger=${trigger_price:.2f} | Condición: {trailing_condition}")
                
                if trailing_condition:
                    self._log(f"✅ SEÑAL VENTA {pair}: Profit={profit_pct:.3%}")
                    return True
            
            return False
    
        def _execute_buy(self, pair, price, balances):
            """Execute a buy order"""
            base_currency = pair.split("/")[0]
            
            # Calculate quantity to buy
            qty = self.slot_size / price
            
            # Update portfolio
            portfolio_info = self.portfolio[pair]
            
            buy_type = "INICIAL" if portfolio_info["amount"] == 0 else "DCA"
            
            if portfolio_info["amount"] == 0:
                # Initial position
                portfolio_info["amount"] = qty
                portfolio_info["avg_price"] = price
                portfolio_info["max_price"] = price
                self.used_slots += 1
            else:
                # DCA position
                total_value = portfolio_info["invested"] + self.slot_size
                total_amount = portfolio_info["amount"] + qty
                portfolio_info["avg_price"] = total_value / total_amount
                portfolio_info["amount"] = total_amount
                portfolio_info["max_price"] = max(portfolio_info["max_price"], price)
            
            if "invested" not in portfolio_info:
                portfolio_info["invested"] = 0.0
            portfolio_info["invested"] += self.slot_size
            
            # Log buy operation
            rsi = self.indicators_cache[pair]["rsi"]
            ema = self.indicators_cache[pair]["ema200"]
            self._log(f"🟢 COMPRA {buy_type}: {pair}")
            self._log(f"   - Precio: ${price:.2f}")
            self._log(f"   - Cantidad: {qty:.4f} {base_currency}")
            self._log(f"   - Indicadores: RSI={rsi:.1f}, EMA200=${ema:.2f}")
            self._log(f"   - Slots usados: {self.used_slots}/{self.max_slots}")
            
            self.buy_count += 1
            self.trade_count += 1
            
            return [{"pair": pair, "side": "buy", "qty": qty}]
    
        def _execute_sell(self, pair):
            """Execute a sell order"""
            portfolio_info = self.portfolio[pair]
            qty = portfolio_info["amount"]
            
            # Calculate profit/loss
            current_value = qty * portfolio_info["avg_price"]
            sell_value = qty * portfolio_info["max_price"]
            profit = sell_value - current_value
            profit_pct = (profit / current_value) * 100
            
            # Reset portfolio
            portfolio_info["amount"] = 0.0
            portfolio_info["avg_price"] = 0.0
            portfolio_info["max_price"] = 0.0
            self.used_slots -= 1
            
            # Log sell operation
            base_currency = pair.split("/")[0]
            self._log(f"🔴 VENTA: {pair}")
            self._log(f"   - Cantidad: {qty:.4f} {base_currency}")
            self._log(f"   - Precio entrada: ${portfolio_info['avg_price']:.2f}")
            self._log(f"   - Precio máximo: ${portfolio_info['max_price']:.2f}")
            self._log(f"   - Beneficio: ${profit:.2f} ({profit_pct:+.2f}%)")
            self._log(f"   - Slots usados: {self.used_slots}/{self.max_slots}")
            
            self.sell_count += 1
            self.trade_count += 1
            
            return [{"pair": pair, "side": "sell", "qty": qty}]
    
        def on_data(self, market_data, balances):
            """Process market data and current balances to make trading decisions.
            
            Args:
                market_data: Dictionary of {pair: tick_data} containing market data for each pair
                balances: Dictionary of {currency: amount} containing current balances
            
            Returns:
                Trading signal dict {pair, side, qty} or None
            """
            self._log(f"🔥 on_data llamada - market_data: {type(market_data)}, balances: {type(balances)}")
            
            # Log strategy start message
            if not self.logged_start:
                self._log("🚀 Estrategia de Trading Iniciada")
                self._log("   - Indicadores: RSI(14), EMA(50)")
                self._log("   - Estrategia: DCA + Trailing Stop")
                self._log("   - Pares: token_1/fiat, token_2/fiat, token_1/token_2")
                self.logged_start = True
            
            # Update price history for each pair
            self._log(f"📊 Recibidos datos de {len(market_data)} pares: {list(market_data.keys())}")
            
            for pair, data in market_data.items():
                if pair in self.price_history:
                    self.price_history[pair].append(data["close"])
                    self._log(f"   {pair}: Precio={data['close']:.2f}, histórico={len(self.price_history[pair])}")
                    # Limit history length
                    if len(self.price_history[pair]) > self.ema_window + 50:
                        self.price_history[pair] = self.price_history[pair][-self.ema_window - 50:]
                    
                    # Update indicators
                    self._update_indicators(pair, data["close"])
                else:
                    self._log(f"   ⚠️ Par {pair} no está en price_history")
            
            # Siempre devolver una operación de compra inicial para probar
            if not self.initialized:
                self._log(f"🧪 Prueba inicial - realizando compra de token_1/fiat")
                self.initialized = True
                return [{"pair": "token_1/fiat", "side": "buy", "qty": 0.01}]
            
            # Wait until we have enough data for EMA
            min_data_points = min(len(prices) for prices in self.price_history.values())
            if min_data_points < self.ema_window:
                self._log(f"⏳ Cargando datos: {min_data_points}/{self.ema_window} puntos necesarios")
                return None
            
            # Initialize flag for trading
            if not self.initialized:
                self._log(f"✅ Datos suficientes cargados ({min_data_points} puntos). Iniciando operaciones...")
                self.initialized = True
                return None
            
            # Check for trading opportunities in each pair
            signals = []
            
            for pair in ["token_1/fiat", "token_2/fiat"]:
                if pair in market_data:
                    price = market_data[pair]["close"]
                    
                    # Check sell signals first
                    if self._evaluate_sell_signal(pair, price):
                        sell_signal = self._execute_sell(pair)
                        signals.extend(sell_signal)
                    
                    # Then check buy signals
                    elif self._evaluate_buy_signal(pair, price, balances):
                        buy_signal = self._execute_buy(pair, price, balances)
                        signals.extend(buy_signal)
            
            # Check for arbitrage opportunities with token_1/token_2
            if all(pair in market_data for pair in ["token_1/fiat", "token_2/fiat", "token_1/token_2"]):
                token1_fiat_price = market_data["token_1/fiat"]["close"]
                token2_fiat_price = market_data["token_2/fiat"]["close"]
                token1_token2_price = market_data["token_1/token_2"]["close"]
                
                # Calculate implied token_1/token_2 price
                implied_token1_token2 = token1_fiat_price / token2_fiat_price
                
                # If actual token_1/token_2 price is significantly lower than implied
                if token1_token2_price < implied_token1_token2 * 0.995:
                    # Buy token_1 with token_2 (if we have token_2)
                    qty_token1 = 0.01
                    required_token2 = qty_token1 * token1_token2_price * (1 + DEFAULT_FEE)
                    if balances["token_2"] >= required_token2:
                        signals.append({"pair": "token_1/token_2", "side": "buy", "qty": qty_token1})
                        self._log(f"🔄 ARBITRAJE: Compra token_1/token_2")
                        self._log(f"   - Precio real: {token1_token2_price:.6f}")
                        self._log(f"   - Precio implícito: {implied_token1_token2:.6f}")
                        self.trade_count += 1
                
                # If actual token_1/token_2 price is significantly higher than implied
                elif token1_token2_price > implied_token1_token2 * 1.005:
                    # Sell token_1 for token_2 (if we have token_1)
                    qty_token1 = min(0.01, balances["token_1"])
                    if qty_token1 > 0:
                        signals.append({"pair": "token_1/token_2", "side": "sell", "qty": qty_token1})
                        self._log(f"🔄 ARBITRAJE: Venta token_1/token_2")
                        self._log(f"   - Precio real: {token1_token2_price:.6f}")
                        self._log(f"   - Precio implícito: {implied_token1_token2:.6f}")
                        self.trade_count += 1
            
            # Log status periodically (every 100 trades)
            if self.trade_count > 0 and self.trade_count % 100 == 0:
                self._log(f"📊 ESTADO: {self.trade_count} operaciones totales")
                self._log(f"   - Compras: {self.buy_count}")
                self._log(f"   - Ventas: {self.sell_count}")
                self._log(f"   - Arbitrajes: {self.trade_count - self.buy_count - self.sell_count}")
            
            return signals if signals else None
    
    strategy = DefaultStrategy()

def on_data(market_data, balances):
    """API required by the exchange engine.
    
    Args:
        market_data: Dictionary of {pair: tick_data} containing market data for each pair
        balances: Dictionary of {currency: amount} containing current balances
        
    Returns:
        List of trading signals in dict {pair, side, qty} or None
    """
    return strategy.on_data(market_data, balances)