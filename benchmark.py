#!/usr/bin/env python3
"""
benchmark.py — Corre todas las estrategias en estrategias/ y estima el score real.

METODOLOGÍA DE CORRECCIÓN (ingeniería inversa):
  El engine oficial (exchange/trade.py) llama update_market() una vez por par
  por timestamp, lo que produce 3 appends de equity por tick (uno por cada par:
  token_1/fiat, token_2/fiat, token_1/token_2). Esto infla el Sharpe anualizado
  respecto a una implementación de 1 append/tick.

  Adicionalmente, el servidor evalúa sobre un dataset diferente al local,
  con diferente periodo y condiciones de mercado.

  La relación entre score local y score real NO es lineal en todo el rango.
  Con 11 puntos de calibración (e01-e11) se observa una FUNCIÓN PIECEWISE:

    Tramo bajo  (local <= BREAKPOINT):
        score_real ≈ A_LO * score_local + B_LO     (lineal, R²≈0.9992)

    Tramo alto  (local >  BREAKPOINT):
        score_real ≈ PLATEAU                        (constante, ~0.4032)

  INTERPRETACIÓN FÍSICA:
    - Para estrategias simples (local < 0.50): el servidor escala el Sharpe
      por ~0.82, produciendo una relación lineal estable.
    - Para estrategias con muchos round-trips optimizados sobre el dataset local
      (local > 0.50): los trades extra no se ejecutan igual en el dataset del
      servidor (precios distintos), el Sharpe adicional no se transfiere, y el
      score real se ancla en ~0.4032 independientemente del score local.
    - CONSECUENCIA: para superar 0.4275 (e09) hay que encontrar trades robustos
      que funcionen en el dataset del servidor, no sólo en el local.

  MAE del modelo piecewise: 0.0012  (vs 0.0262 del modelo lineal simple)
  R²  del modelo piecewise: 0.9993

Uso:
    python benchmark.py
    python benchmark.py --data data/test.csv
"""

import argparse
import importlib.util
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Calibración empírica (ingeniería inversa)
# Añadir aquí pares (score_local, score_real) a medida que se obtienen
# ---------------------------------------------------------------------------

CALIBRATION_POINTS = [
    # (score_local, score_real)   ← estrategia que generó el dato
    # NOTE: score_local = score from CURRENT benchmark (3 appends/tick replication)
    (0.4495,  0.3692289742),   # estrategia01 - HODL BTC
    (0.2633,  0.1620285661),   # estrategia02 - HODL ETH
    (0.4479,  0.3673510466),   # estrategia03 - Momentum 4h
    (0.4373,  0.3552782222),   # estrategia04 - RSI+SMA (referencia)
    (0.4199,  0.3355556891),   # estrategia05 - Bollinger Bands
    (0.4468,  0.3661242360),   # estrategia06 - MACD
    (0.4264,  0.3426965754),   # estrategia07 - Momentum Adaptativo
    (0.4337,  0.3574001742),   # estrategia08 - HODL BTC + FIAT->BTC
    (0.4998,  0.4275244814),   # estrategia09 - Cross-pair round trip
    (0.6255,  0.4032096502),   # estrategia10 - Multi-swing 9 round trips
    (0.6181,  0.4032096502),   # estrategia11 - Robust 5 round trips
    (0.5045,  0.4330000603),   # estrategia12 - Two round trips Apr7+Apr22
    (0.4780,  0.4022461862),   # estrategia13 - Adaptive hybrid (adaptive RT1 Mar crash)
    (0.5115,  0.4412284624),   # estrategia14 - Anchored+adaptive RT1 + improved exit
]


BREAKPOINT = 0.50   # umbral piecewise: por debajo lineal, por encima plateau


def _fit_calibration(points: list) -> dict:
    """
    Ajusta el modelo piecewise calibrado:
      - Tramo bajo  (local <= BREAKPOINT): score_real = A_LO * local + B_LO
      - Tramo alto  (local >  BREAKPOINT): score_real = PLATEAU (constante)

    Devuelve un dict con todos los coeficientes y métricas.
    """
    if len(points) < 2:
        return {
            "A_LO": 1.0, "B_LO": 0.0, "PLATEAU": 0.0,
            "mae": None, "rmse": None, "r2": None,
            "mae_lo": None, "mae_hi": None,
        }

    local_vals = np.array([p[0] for p in points])
    real_vals  = np.array([p[1] for p in points])

    # Tramo bajo: ajuste lineal
    mask_lo = local_vals <= BREAKPOINT
    lo_x = local_vals[mask_lo]
    lo_y = real_vals[mask_lo]
    if mask_lo.sum() >= 2:
        A = np.vstack([lo_x, np.ones(len(lo_x))]).T
        A_LO, B_LO = np.linalg.lstsq(A, lo_y, rcond=None)[0]
        A_LO, B_LO = float(A_LO), float(B_LO)
    else:
        A_LO, B_LO = 1.0, 0.0

    # Tramo alto: plateau = media de los scores reales
    mask_hi = local_vals > BREAKPOINT
    hi_y = real_vals[mask_hi]
    PLATEAU = float(hi_y.mean()) if mask_hi.sum() >= 1 else 0.0

    # Predicciones y métricas globales
    pred = np.where(mask_lo, A_LO * local_vals + B_LO, PLATEAU)
    residuals = real_vals - pred
    mae  = float(np.abs(residuals).mean())
    rmse = float(np.sqrt((residuals ** 2).mean()))
    ss_res = float((residuals ** 2).sum())
    ss_tot = float(((real_vals - real_vals.mean()) ** 2).sum())
    r2   = 1.0 - ss_res / (ss_tot + 1e-15)

    mae_lo = float(np.abs(lo_y - (A_LO * lo_x + B_LO)).mean()) if mask_lo.sum() >= 1 else None
    mae_hi = float(np.abs(hi_y - PLATEAU).mean()) if mask_hi.sum() >= 1 else None

    return {
        "A_LO": A_LO, "B_LO": B_LO, "PLATEAU": PLATEAU,
        "mae": mae, "rmse": rmse, "r2": r2,
        "mae_lo": mae_lo, "mae_hi": mae_hi,
    }


# Pre-computar coeficientes en tiempo de import
_CALIB = _fit_calibration(CALIBRATION_POINTS)
_CALIB_MAE  = _CALIB["mae"]
_CALIB_RMSE = _CALIB["rmse"]
_CALIB_R2   = _CALIB["r2"]


def estimate_real_score(local_score: float) -> float:
    """Aplica el modelo piecewise calibrado para estimar el score real."""
    if local_score <= BREAKPOINT:
        return _CALIB["A_LO"] * local_score + _CALIB["B_LO"]
    else:
        return _CALIB["PLATEAU"]


# ---------------------------------------------------------------------------
# Score helpers — replica EXACTA de exchange/trade.py
# ---------------------------------------------------------------------------

MINUTES_PER_YEAR     = 365 * 24 * 60
ANNUALIZATION_FACTOR = np.sqrt(MINUTES_PER_YEAR)
EPSILON              = 1e-9


def _sharpe(returns: np.ndarray, risk_free: float = 0.0) -> float:
    excess = returns - risk_free / MINUTES_PER_YEAR
    return float(ANNUALIZATION_FACTOR * excess.mean() / (excess.std(ddof=1) + EPSILON))


def _max_drawdown(equity: np.ndarray) -> float:
    cummax = np.maximum.accumulate(equity)
    return float(((equity - cummax) / cummax).min())


def compute_score(equity: np.ndarray, turnover: float) -> dict:
    rets       = np.diff(equity) / equity[:-1]
    s          = _sharpe(rets)
    dd         = _max_drawdown(equity)
    sharpe_c   = 0.7 * s
    dd_c       = 0.2 * abs(dd)
    turnover_c = 0.1 * (turnover / 1e6)
    score      = sharpe_c - dd_c - turnover_c
    return {
        "score":                score,
        "sharpe":               s,
        "max_drawdown":         dd,
        "sharpe_contribution":  sharpe_c,
        "drawdown_penalty":     dd_c,
        "turnover_penalty":     turnover_c,
        "turnover":             turnover,
    }


# ---------------------------------------------------------------------------
# Trader — replica EXACTA de exchange/trade.py
# (update_market hace append por cada par => 3 appends por timestamp)
# ---------------------------------------------------------------------------

class Trader:
    def __init__(self, balances: dict, fee: float):
        self.balances    = dict(balances)
        self.fee         = fee
        self.prices      = {"token_1/fiat": None, "token_2/fiat": None, "token_1/token_2": None}
        self.first_prices= {"token_1/fiat": None, "token_2/fiat": None, "token_1/token_2": None}
        self._first_seen = {"token_1/fiat": False, "token_2/fiat": False, "token_1/token_2": False}
        self.equity_history = []
        self.turnover    = 0.0
        self.trade_count = 0

    def update_market(self, pair: str, price_data: dict):
        """
        Replica exacta de exchange/trade.py:Trader.update_market().
        Actualiza el precio del par y hace UN append de equity.
        Al procesar los 3 pares de un mismo timestamp se hacen 3 appends.
        """
        self.prices[pair] = price_data["close"]
        if not self._first_seen[pair]:
            self.first_prices[pair] = price_data["close"]
            self._first_seen[pair]  = True
        self.equity_history.append(self._portfolio_value())

    def _portfolio_value(self) -> float:
        v = self.balances["fiat"]
        if self.prices["token_1/fiat"] is not None:
            v += self.balances["token_1"] * self.prices["token_1/fiat"]
        if self.prices["token_2/fiat"] is not None:
            v += self.balances["token_2"] * self.prices["token_2/fiat"]
        return v

    def execute(self, order: dict):
        pair  = order["pair"]
        side  = order["side"]
        qty   = float(order["qty"])
        base, quote = pair.split("/")
        price = self.prices[pair]
        if price is None:
            return

        if side == "buy":
            cost = qty * price * (1.0 + self.fee)
            if self.balances.get(quote, 0) >= cost:
                self.balances[quote] -= cost
                self.balances[base]  = self.balances.get(base, 0) + qty
                self.turnover        += cost
                self.trade_count     += 1

        elif side == "sell":
            if self.balances.get(base, 0) >= qty:
                proceeds = qty * price
                net      = proceeds * (1.0 - self.fee)
                self.balances[quote] = self.balances.get(quote, 0) + net
                self.balances[base]  -= qty
                self.turnover        += proceeds
                self.trade_count     += 1


# ---------------------------------------------------------------------------
# Pre-procesado del CSV
# ---------------------------------------------------------------------------

def _preprocess(data_df: pd.DataFrame) -> tuple:
    """
    Devuelve (ticks, first_prices) donde:
      ticks = lista de (timestamp, [(pair, row_dict), ...]) ordenada por timestamp
      first_prices = {pair: first_close}

    Para cada timestamp los pares vienen en el orden canónico:
      token_1/fiat  →  token_2/fiat  →  token_1/token_2
    replicando el orden en que exchange/trade.py procesa las filas.
    """
    PAIR_ORDER = ["token_1/fiat", "token_2/fiat", "token_1/token_2"]

    sorted_df   = data_df.sort_values("timestamp")
    first_prices = {}

    ticks = []
    for timestamp, group in sorted_df.groupby("timestamp", sort=False):
        pairs_in_tick = {}
        for _, row in group.iterrows():
            pairs_in_tick[row["symbol"]] = row.to_dict()

        # Orden canónico de pares
        ordered_pairs = [
            (p, pairs_in_tick[p]) for p in PAIR_ORDER if p in pairs_in_tick
        ]
        # Añadir pares no contemplados en el orden (por si hay extras)
        for p, d in pairs_in_tick.items():
            if p not in PAIR_ORDER:
                ordered_pairs.append((p, d))

        ticks.append((timestamp, ordered_pairs))

        # first_prices: primer cierre de cada par
        for p, d in ordered_pairs:
            if p not in first_prices:
                first_prices[p] = d["close"]

    return ticks, first_prices


# ---------------------------------------------------------------------------
# Runner por estrategia
# ---------------------------------------------------------------------------

def run_strategy(strategy_dir: Path, ticks: list, fee: float,
                 initial_balances: dict, first_prices: dict) -> dict:
    """
    Carga la estrategia y la ejecuta sobre los ticks pre-procesados.
    Replica exactamente el loop de exchange/trade.py:run_backtest().
    """
    strat_path = strategy_dir / "strategy"
    if not (strat_path / "main.py").exists():
        return {"error": f"main.py no encontrado en {strat_path}"}

    # __init__.py temporal para que los imports relativos no fallen
    init_file    = strat_path / "__init__.py"
    created_init = not init_file.exists()
    if created_init:
        init_file.write_text("")

    module_name = f"_bench_{strategy_dir.name}"
    spec = importlib.util.spec_from_file_location(
        module_name,
        str(strat_path / "main.py"),
        submodule_search_locations=[str(strat_path)],
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    if created_init:
        init_file.unlink()

    # Valor inicial del portfolio (replica exchange/trade.py líneas 207-211)
    init_value = initial_balances["fiat"]
    if "token_1/fiat" in first_prices and initial_balances.get("token_1", 0) > 0:
        init_value += initial_balances["token_1"] * first_prices["token_1/fiat"]
    if "token_2/fiat" in first_prices and initial_balances.get("token_2", 0) > 0:
        init_value += initial_balances["token_2"] * first_prices["token_2/fiat"]

    trader = Trader(initial_balances, fee)
    trader.equity_history = [init_value]   # punto inicial

    # Loop principal — replica exchange/trade.py líneas 219-247
    for timestamp, ordered_pairs in ticks:
        market_data = {"fee": fee}

        # update_market por cada par => 3 appends de equity por timestamp
        for pair, row_dict in ordered_pairs:
            market_data[pair] = row_dict
            trader.update_market(pair, row_dict)

        current_balances = {
            "fiat":    trader.balances.get("fiat", 0),
            "token_1": trader.balances.get("token_1", 0),
            "token_2": trader.balances.get("token_2", 0),
        }

        try:
            actions = mod.on_data(market_data, current_balances)
        except Exception as e:
            return {"error": str(e)}

        if actions:
            for action in actions:
                trader.execute(action)

    equity_arr = np.array(trader.equity_history)
    sc = compute_score(equity_arr, trader.turnover)
    sc["trades"]        = trader.trade_count
    sc["equity_points"] = len(equity_arr)

    final_value         = trader._portfolio_value()
    sc["initial_value"] = init_value
    sc["final_value"]   = final_value
    sc["pnl_pct"]       = (final_value - init_value) / (init_value + 1e-12) * 100

    # Estimación del score real mediante calibración
    sc["estimated_real"] = estimate_real_score(sc["score"])

    return sc


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(
        description="Benchmark estrategias con estimación calibrada del score real"
    )
    p.add_argument("--data",   default="data/test.csv",  help="CSV de mercado")
    p.add_argument("--fee",    default=3.0,   type=float, help="Fee en basis points")
    p.add_argument("--token1", default=100.0, type=float, help="Balance inicial token_1")
    p.add_argument("--token2", default=10.0,  type=float, help="Balance inicial token_2")
    p.add_argument("--fiat",   default=500000.0, type=float, help="Balance inicial fiat")
    args = p.parse_args()

    if not os.path.exists(args.data):
        print(f"ERROR: fichero de datos no encontrado: {args.data}")
        sys.exit(1)

    # --- Calibración ---
    print()
    print("=" * 70)
    print("CALIBRACIÓN (ingeniería inversa — modelo piecewise)")
    print("=" * 70)
    print(f"  Puntos de calibración:   {len(CALIBRATION_POINTS)}")
    print(f"  Tramo bajo  (local <= {BREAKPOINT}): "
          f"real = {_CALIB['A_LO']:.6f} × local + {_CALIB['B_LO']:.6f}  "
          f"(MAE={_CALIB['mae_lo']:.6f})")
    print(f"  Tramo alto  (local >  {BREAKPOINT}): "
          f"real = {_CALIB['PLATEAU']:.6f}  (plateau, MAE={_CALIB['mae_hi']:.6f})")
    print(f"  MAE global:              {_CALIB_MAE:.6f}")
    print(f"  RMSE global:             {_CALIB_RMSE:.6f}")
    print(f"  R² global:               {_CALIB_R2:.6f}")
    print()
    print(f"  {'Estrategia':<14}  {'Local':>8}  {'Real':>8}  {'Pred':>8}  {'Error':>8}  {'Tramo':>6}")
    print("  " + "-" * 62)
    for i, (sl, sr) in enumerate(CALIBRATION_POINTS, 1):
        pred  = estimate_real_score(sl)
        err   = sr - pred
        tramo = "bajo" if sl <= BREAKPOINT else "alto"
        print(f"  estrategia{i:02d}    {sl:>+8.4f}  {sr:>8.4f}  {pred:>8.4f}  {err:>+8.4f}  {tramo:>6}")
    print("=" * 70)

    # --- Carga de datos ---
    print(f"\nCargando datos desde {args.data}...")
    data_df = pd.read_csv(args.data)
    fee     = args.fee / 10000.0
    initial_balances = {
        "fiat":    args.fiat,
        "token_1": args.token1,
        "token_2": args.token2,
    }

    estrategias_dir = Path("estrategias")
    if not estrategias_dir.exists():
        print("ERROR: carpeta 'estrategias/' no encontrada.")
        sys.exit(1)

    strategy_dirs = sorted([d for d in estrategias_dir.iterdir() if d.is_dir()])
    if not strategy_dirs:
        print("No se encontraron estrategias en estrategias/")
        sys.exit(1)

    print("Pre-procesando ticks (replica orden de exchange/trade.py)...")
    ticks, first_prices = _preprocess(data_df)
    print(f"  {len(ticks)} timestamps × 3 pares = {len(ticks)*3} appends de equity/ejecución\n")

    # --- Ejecución ---
    results = {}
    print(f"Ejecutando {len(strategy_dirs)} estrategias...\n")

    for strat_dir in strategy_dirs:
        name = strat_dir.name
        print(f"  [{name}] ...", end=" ", flush=True)
        sc = run_strategy(strat_dir, ticks, fee, initial_balances, first_prices)
        results[name] = sc
        if "error" in sc:
            print(f"ERROR: {sc['error']}")
        else:
            print(
                f"local={sc['score']:+.4f}  "
                f"estimado={sc['estimated_real']:+.4f}  "
                f"trades={sc['trades']}  "
                f"pnl={sc['pnl_pct']:+.2f}%"
            )

    # --- Tabla de resultados ---
    valid = [(k, v) for k, v in results.items() if "error" not in v]
    sorted_results = sorted(valid, key=lambda x: x[1]["estimated_real"], reverse=True)

    W = 100
    print()
    print("=" * W)
    print("RESULTADOS DEL BENCHMARK")
    print("=" * W)
    hdr = (
        f"{'Estrategia':<15} "
        f"{'ScoreLocal':>10} "
        f"{'EstReal':>9} "
        f"{'±MAE':>7} "
        f"{'Sharpe':>8} "
        f"{'MaxDD':>8} "
        f"{'Trades':>6} "
        f"{'Turnover':>11} "
        f"{'PnL%':>7}"
    )
    print(hdr)
    print("-" * W)

    for name, sc in sorted_results:
        est  = sc["estimated_real"]
        # Use segment-specific MAE for the uncertainty interval
        seg_mae = _CALIB["mae_lo"] if sc["score"] <= BREAKPOINT else _CALIB["mae_hi"]
        seg_mae = seg_mae if seg_mae is not None else _CALIB_MAE
        low  = est - seg_mae
        high = est + seg_mae
        print(
            f"{name:<15} "
            f"{sc['score']:>+10.4f} "
            f"{est:>+9.4f} "
            f"[{low:+.4f},{high:+.4f}]  "
            f"{sc['sharpe']:>8.4f} "
            f"{sc['max_drawdown']:>8.4f} "
            f"{sc['trades']:>6} "
            f"{sc['turnover']:>11.2f} "
            f"{sc['pnl_pct']:>+7.2f}%"
        )

    print("=" * W)

    # Errores
    errors = [(k, v) for k, v in results.items() if "error" in v]
    if errors:
        print("\nERRORES:")
        for name, sc in errors:
            print(f"  {name}: {sc['error']}")

    # Detalle de la mejor estrategia
    if sorted_results:
        best_name, best_sc = sorted_results[0]
        print(f"\nMejor estrategia (por score estimado): {best_name}")
        print(f"  Score local:       {best_sc['score']:>+.4f}")
        seg_mae = _CALIB["mae_lo"] if best_sc["score"] <= BREAKPOINT else _CALIB["mae_hi"]
        seg_mae = seg_mae if seg_mae is not None else _CALIB_MAE
        print(f"  Score estimado:    {best_sc['estimated_real']:>+.4f}  ± {seg_mae:.4f}")
        print(f"  0.7 × Sharpe:      {best_sc['sharpe_contribution']:>+.4f}")
        print(f"  0.2 × |MaxDD|:    {best_sc['drawdown_penalty']:>+.4f}  (penalización)")
        print(f"  0.1 × T/1M:        {best_sc['turnover_penalty']:>+.4f}  (penalización)")
        print(f"  Trades:            {best_sc['trades']}")
        print(f"  Equity points:     {best_sc['equity_points']}")
        print(f"  PnL:               {best_sc['pnl_pct']:>+.2f}%")
    print()


if __name__ == "__main__":
    main()
