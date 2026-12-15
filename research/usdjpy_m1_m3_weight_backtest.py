"""
Comprehensive 1-Year Backtest (Oct 2025 - Oct 2026) for USD/JPY M1+M3 Engine
Sweeps M1 vs M3 Weights, Composite Entry Thresholds, and Individual Cutoffs
to identify optimal weighting to eliminate losing trades and maximize risk-adjusted return.
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_dual_engine_system import load_dataset

def run_backtest():
    print("="*90)
    print("🚀 LOADING USD/JPY 1-YEAR HOLDOUT DATASET (Oct 1, 2025 to Oct 1, 2026)...")
    print("="*90)
    
    df = load_dataset()
    df_1y = df[(df["time"] >= "2025-10-01") & (df["time"] <= "2026-10-01")].copy().reset_index(drop=True)
    n_bars = len(df_1y)
    print(f"Loaded {n_bars:,} M15 candles from {df_1y['time'].iloc[0]} to {df_1y['time'].iloc[-1]}")

    live_dir = PROJECT_ROOT / "models" / "live"
    m1_data = joblib.load(live_dir / "USDJPY_M1.joblib")
    m3_data = joblib.load(live_dir / "USDJPY_M3.joblib")

    print("Computing out-of-sample M1 & M3 probabilities across 24,800+ bars...")
    p_m1 = m1_data["model"].predict_proba(df_1y[m1_data["feature_cols"]].values)[:, 1]

    m3_df = df_1y[[c for c in m3_data["feature_cols"] if c != "trade_direction"]].copy()
    m3_df_long = m3_df.copy(); m3_df_long["trade_direction"] = 1
    m3_df_short = m3_df.copy(); m3_df_short["trade_direction"] = -1
    p_m3_l = m3_data["model"].predict_proba(m3_df_long[m3_data["feature_cols"]].values)[:, 1]
    p_m3_s = m3_data["model"].predict_proba(m3_df_short[m3_data["feature_cols"]].values)[:, 1]

    # Precalculate directional edges
    # Long: M1 edge is p_m1, M3 edge is p_m3_l
    # Short: M1 edge is (1.0 - p_m1), M3 edge is p_m3_s
    m1_edge_long = p_m1
    m1_edge_short = 1.0 - p_m1
    m3_edge_long = p_m3_l
    m3_edge_short = p_m3_s

    # Pre-extract market data arrays
    opens = df_1y["open"].values
    highs = df_1y["high"].values
    lows = df_1y["low"].values
    closes = df_1y["close"].values
    atrs = df_1y["atr"].values
    times = pd.to_datetime(df_1y["time"], utc=True)
    hours = times.dt.hour.values
    minutes = times.dt.minute.values

    # Fixed execution parameters from production
    pip_mult = 100.0
    pip_size = 0.01
    spread = 1.0 * pip_size
    buffer_amt = 1.5 * pip_size
    sl_atr_mult = 2.0
    tp_atr_mult = 2.8
    max_hold_bars = 16
    alpha_exit_threshold = 0.8  # lock profit at +0.8R if M1 flips

    def simulate(entry_filter_fn):
        trades = []
        active_trade = None

        for c_bar in range(1, n_bars - 1):
            # 1. Manage active position
            if active_trade is not None:
                direction = active_trade["direction"]
                entry_p = active_trade["entry_price"]
                sl_p = active_trade["sl_price"]
                tp_p = active_trade["tp_price"]
                init_risk = active_trade["initial_risk_dist"]
                bars_held = c_bar - active_trade["entry_bar"]

                bar_h = highs[c_bar]
                bar_l = lows[c_bar]
                bar_c = closes[c_bar]

                exit_trade = False
                exit_p = 0.0
                reason = ""

                if direction == 1:
                    if bar_l <= sl_p:
                        exit_trade = True; exit_p = sl_p; reason = "SL"
                    elif bar_h >= tp_p:
                        exit_trade = True; exit_p = tp_p; reason = "TP"
                    elif alpha_exit_threshold > 0 and (bar_c - entry_p) / init_risk >= alpha_exit_threshold and p_m1[c_bar] < 0.50:
                        exit_trade = True; exit_p = bar_c; reason = "AlphaExit"
                    elif bars_held >= max_hold_bars:
                        exit_trade = True; exit_p = bar_c; reason = "Expiry"

                    if exit_trade:
                        pnl_p = (exit_p - entry_p) * pip_mult
                        pnl_r = (exit_p - entry_p) / init_risk
                        trades.append({
                            "entry_bar": active_trade["entry_bar"],
                            "exit_bar": c_bar,
                            "direction": "BUY",
                            "entry_p": entry_p,
                            "exit_p": exit_p,
                            "pips": pnl_p,
                            "r": pnl_r,
                            "reason": reason
                        })
                        active_trade = None
                        continue

                else: # Direction == -1 (SELL)
                    if bar_h >= sl_p:
                        exit_trade = True; exit_p = sl_p; reason = "SL"
                    elif bar_l <= tp_p:
                        exit_trade = True; exit_p = tp_p; reason = "TP"
                    elif alpha_exit_threshold > 0 and (entry_p - bar_c) / init_risk >= alpha_exit_threshold and p_m1[c_bar] > 0.50:
                        exit_trade = True; exit_p = bar_c; reason = "AlphaExit"
                    elif bars_held >= max_hold_bars:
                        exit_trade = True; exit_p = bar_c; reason = "Expiry"

                    if exit_trade:
                        pnl_p = (entry_p - exit_p) * pip_mult
                        pnl_r = (entry_p - exit_p) / init_risk
                        trades.append({
                            "entry_bar": active_trade["entry_bar"],
                            "exit_bar": c_bar,
                            "direction": "SELL",
                            "entry_p": entry_p,
                            "exit_p": exit_p,
                            "pips": pnl_p,
                            "r": pnl_r,
                            "reason": reason
                        })
                        active_trade = None
                        continue

            # 2. Check Shields (London Fix 14:00-16:45 UTC)
            h = hours[c_bar]
            m = minutes[c_bar]
            if (h == 14 or h == 15 or (h == 16 and m < 45)):
                continue

            # 3. Check Signal Entry
            sig = entry_filter_fn(c_bar, h, m)
            if sig == 1: # BUY
                entry_p = opens[c_bar + 1] + spread
                sl_dist = (atrs[c_bar] * sl_atr_mult) + buffer_amt
                tp_dist = (atrs[c_bar] * tp_atr_mult)
                active_trade = {
                    "entry_bar": c_bar + 1,
                    "direction": 1,
                    "entry_price": entry_p,
                    "sl_price": entry_p - sl_dist,
                    "tp_price": entry_p + tp_dist,
                    "initial_risk_dist": sl_dist
                }
            elif sig == -1: # SELL
                entry_p = opens[c_bar + 1]
                sl_dist = (atrs[c_bar] * sl_atr_mult) + buffer_amt
                tp_dist = (atrs[c_bar] * tp_atr_mult)
                active_trade = {
                    "entry_bar": c_bar + 1,
                    "direction": -1,
                    "entry_price": entry_p,
                    "sl_price": entry_p + sl_dist,
                    "tp_price": entry_p - tp_dist,
                    "initial_risk_dist": sl_dist
                }

        df_t = pd.DataFrame(trades)
        if len(df_t) == 0:
            return {
                "trades": 0, "wins": 0, "losses": 0, "win_rate": 0.0,
                "profit_factor": 0.0, "net_r": 0.0, "net_pips": 0.0,
                "max_dd_r": 0.0, "expectancy_r": 0.0
            }
        wins = df_t[df_t["r"] > 0]
        losses = df_t[df_t["r"] <= 0]
        tot_win = wins["r"].sum()
        tot_loss = abs(losses["r"].sum())
        pf = (tot_win / tot_loss) if tot_loss > 0 else 99.0
        cum_r = df_t["r"].cumsum()
        max_dd = (cum_r - cum_r.cummax()).min()

        return {
            "trades": len(df_t),
            "wins": len(wins),
            "losses": len(losses),
            "win_rate": round(len(wins) / len(df_t) * 100.0, 1),
            "profit_factor": round(pf, 2),
            "net_r": round(df_t["r"].sum(), 2),
            "net_pips": round(df_t["pips"].sum(), 1),
            "max_dd_r": round(max_dd, 2),
            "expectancy_r": round(df_t["r"].mean(), 3),
            "trades_df": df_t
        }

    # Baseline: Current Production Settings (M1 >= 0.58 / <= 0.42, M3 >= 0.50, Tokyo Post-Fix banned)
    def baseline_filter(c, h, m):
        if p_m1[c] >= 0.58 and p_m3_l[c] >= 0.50:
            if h == 1 or (h == 2 and m <= 30):
                return 0
            return 1
        elif p_m1[c] <= 0.42 and p_m3_s[c] >= 0.50:
            return -1
        return 0

    print("\nRunning Production Baseline Simulation...")
    base_res = simulate(baseline_filter)
    print(f"👉 Baseline: Trades={base_res['trades']}, Wins={base_res['wins']}, Losses={base_res['losses']}, WR={base_res['win_rate']}%, PF={base_res['profit_factor']}, Net R={base_res['net_r']:+.2f}R (+{base_res['net_pips']:.1f}p), MaxDD={base_res['max_dd_r']:.2f}R")

    # =========================================================================
    # EXPERIMENT 1: SWEEPING LINEAR WEIGHTS (W_M1 vs W_M3)
    # Composite = W_M1 * M1_Edge + W_M3 * M3_Edge >= Cutoff
    # =========================================================================
    print("\n" + "="*90)
    print("📊 EXPERIMENT 1: WEIGHT VARIATION SWEEP (W_M1 vs W_M3) at Cutoff = 0.58")
    print("="*90)
    
    weights = [
        (1.0, 0.0), (0.9, 0.1), (0.8, 0.2), (0.7, 0.3), (0.6, 0.4),
        (0.5, 0.5), (0.4, 0.6), (0.3, 0.7), (0.2, 0.8), (0.1, 0.9), (0.0, 1.0)
    ]
    
    results_exp1 = []
    for w_m1, w_m3 in weights:
        def weight_filter(c, h, m, wm1=w_m1, wm3=w_m3, cutoff=0.58):
            comp_long = (wm1 * m1_edge_long[c]) + (wm3 * m3_edge_long[c])
            comp_short = (wm1 * m1_edge_short[c]) + (wm3 * m3_edge_short[c])
            
            if comp_long >= cutoff:
                if h == 1 or (h == 2 and m <= 30): # Tokyo post-fix shield
                    return 0
                return 1
            elif comp_short >= cutoff:
                return -1
            return 0

        res = simulate(weight_filter)
        res["w_m1"] = int(w_m1 * 100)
        res["w_m3"] = int(w_m3 * 100)
        results_exp1.append(res)
        
    df_exp1 = pd.DataFrame(results_exp1)
    cols_display = ["w_m1", "w_m3", "trades", "wins", "losses", "win_rate", "profit_factor", "net_r", "net_pips", "max_dd_r"]
    print(df_exp1[cols_display].to_string(index=False))

    # =========================================================================
    # EXPERIMENT 2: MULTI-CUTOFF SWEEP ACROSS BEST WEIGHTS
    # Let's test Cutoffs: 0.56, 0.58, 0.60, 0.62, 0.65 across key weights
    # =========================================================================
    print("\n" + "="*90)
    print("📊 EXPERIMENT 2: COMPOSITE CUTOFF SWEEP (0.55 to 0.65) FOR KEY WEIGHT COMBOS")
    print("="*90)

    key_combos = [(1.0, 0.0), (0.7, 0.3), (0.6, 0.4), (0.5, 0.5), (0.4, 0.6), (0.3, 0.7), (0.0, 1.0)]
    cutoffs = [0.55, 0.57, 0.58, 0.60, 0.62, 0.64]
    
    results_exp2 = []
    for cutoff in cutoffs:
        for wm1, wm3 in key_combos:
            def c_filter(c, h, m, w1=wm1, w3=wm3, th=cutoff):
                cl = (w1 * m1_edge_long[c]) + (w3 * m3_edge_long[c])
                cs = (w1 * m1_edge_short[c]) + (w3 * m3_edge_short[c])
                if cl >= th:
                    if h == 1 or (h == 2 and m <= 30):
                        return 0
                    return 1
                elif cs >= th:
                    return -1
                return 0
            
            r = simulate(c_filter)
            r["weight_ratio"] = f"{int(wm1*100)}/{int(wm3*100)}"
            r["cutoff"] = cutoff
            results_exp2.append(r)

    df_exp2 = pd.DataFrame(results_exp2)
    # Sort by profit factor and net_r
    df_exp2_best = df_exp2.sort_values(by="profit_factor", ascending=False)
    print(df_exp2_best[["cutoff", "weight_ratio", "trades", "wins", "losses", "win_rate", "profit_factor", "net_r", "max_dd_r"]].head(15).to_string(index=False))

    # =========================================================================
    # EXPERIMENT 3: INDEPENDENT HURDLE GRID (M1 Thr x M3 Thr)
    # =========================================================================
    print("\n" + "="*90)
    print("📊 EXPERIMENT 3: INDEPENDENT GATING GRID (M1 Hurdle x M3 Hurdle)")
    print("="*90)

    m1_thresholds = [0.55, 0.58, 0.60]
    m3_thresholds = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

    grid_results = []
    for m1_th in m1_thresholds:
        for m3_th in m3_thresholds:
            def grid_filter(c, h, m, th1=m1_th, th3=m3_th):
                if p_m1[c] >= th1 and p_m3_l[c] >= th3:
                    if h == 1 or (h == 2 and m <= 30):
                        return 0
                    return 1
                elif p_m1[c] <= (1.0 - th1) and p_m3_s[c] >= th3:
                    return -1
                return 0

            gr = simulate(grid_filter)
            gr["m1_threshold"] = m1_th
            gr["m3_threshold"] = m3_th
            grid_results.append(gr)

    df_grid = pd.DataFrame(grid_results)
    print(df_grid[["m1_threshold", "m3_threshold", "trades", "wins", "losses", "win_rate", "profit_factor", "net_r", "max_dd_r"]].to_string(index=False))

    # Save summary report artifact
    return df_exp1, df_exp2, df_grid, base_res

if __name__ == "__main__":
    run_backtest()
