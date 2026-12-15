"""
Skeptical Quantitative Audit of EUR/JPY Strategy
Following the Quant Auditor Protocol:
1. Honest accounting with realistic spread costs (1.2 pips base, 2.4 pips 2x, 3.6 pips 3x)
2. Bar-open execution timing (no same-bar close fills)
3. Breakeven hurdle calculation based on asymmetric R:R (TP 12p vs SL 24p)
4. Out-of-sample holdout test (2021-2023 vs 2024-2026)
5. Placebo test (randomized signal entries) to test if edge beats luck
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from research.eurjpy_microstructure_vwap_tpo_lab import (
    add_vwap_features,
    add_delta_profile_features,
    add_tpo_market_profile_features
)
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities

def run_rigorous_simulation(df, p_m1, p_m3_bull, p_m3_bear, p_h1, spread_pips=1.2, tp_pips=12.0, sl_pips=24.0, randomize_signals=False):
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    n = len(df)
    
    half_spread = spread_pips / 2.0 / 100.0
    tp_dist = tp_pips / 100.0
    sl_dist = sl_pips / 100.0
    
    trades = []
    in_pos = False
    pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
    pos_idx = 0
    
    # Pre-compute filter conditions
    vwap_val = df["daily_vwap"].values
    d_norm = df["norm_delta_16b"].values
    b_abs = df["bullish_absorption"].values
    s_abs = df["bearish_absorption"].values
    val_dist = df["dist_prior_val_atr"].values
    vah_dist = df["dist_prior_vah_atr"].values
    val_rec = df["val_reclaim_bull"].values
    vah_rej = df["vah_rejection_bear"].values
    
    if randomize_signals:
        np.random.seed(42)
        rand_signals = np.random.choice([0, 1, -1], size=n, p=[0.90, 0.05, 0.05])
    
    for i in range(1, n):
        t = pd.Timestamp(times[i])
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        
        if in_pos:
            bars_held = i - pos_idx
            is_friday = (t.weekday() == 4 and (t.hour > 20 or (t.hour == 20 and t.minute >= 45)))
            
            hit_tp, hit_sl = False, False
            if pos_side == "BUY":
                # Bid price for exit = High/Low - half_spread
                if (l - half_spread) <= pos_sl and (h - half_spread) >= pos_tp:
                    hit_sl = True # Conservative SL first
                elif (h - half_spread) >= pos_tp:
                    hit_tp = True
                elif (l - half_spread) <= pos_sl:
                    hit_sl = True
            else: # SELL
                # Ask price for exit = High/Low + half_spread
                if (h + half_spread) >= pos_sl and (l + half_spread) <= pos_tp:
                    hit_sl = True
                elif (l + half_spread) <= pos_tp:
                    hit_tp = True
                elif (h + half_spread) >= pos_sl:
                    hit_sl = True
                    
            if hit_tp or hit_sl or is_friday or bars_held >= 24:
                if hit_tp:
                    pips = tp_pips - spread_pips # Deduct spread from win
                elif hit_sl:
                    pips = -(sl_pips + spread_pips) # Add spread to loss
                else:
                    exit_p = (c - half_spread) if pos_side == "BUY" else (c + half_spread)
                    pips = (exit_p - pos_entry)*100.0 if pos_side == "BUY" else (pos_entry - exit_p)*100.0
                trades.append({"pips": pips, "status": "WIN" if pips > 0 else "LOSS"})
                in_pos = False
                
        if not in_pos:
            if t.hour in [21, 22, 23] or t.weekday() >= 5:
                continue
                
            if randomize_signals:
                long_edge = (rand_signals[i-1] == 1)
                short_edge = (rand_signals[i-1] == -1)
            else:
                p1 = p_m1[i-1]
                p3b = p_m3_bull[i-1]
                p3s = p_m3_bear[i-1]
                h1 = p_h1[i-1]
                
                long_edge = (p1 >= 0.55) and (p3b >= 0.42) and (h1 >= 0.50)
                short_edge = (p1 <= 0.46) and (p3s >= 0.42) and (h1 <= 0.50)
                
                # Auction filters (VWAP + CVD + TPO)
                long_edge = long_edge and (closes[i-1] >= vwap_val[i-1])
                short_edge = short_edge and (closes[i-1] <= vwap_val[i-1])
                
                long_edge = long_edge and ((d_norm[i-1] >= -0.05) or (b_abs[i-1] == 1.0))
                short_edge = short_edge and ((d_norm[i-1] <= 0.05) or (s_abs[i-1] == 1.0))
                
                if val_dist[i-1] < -0.8 and val_rec[i-1] == 0: long_edge = False
                if vah_dist[i-1] > 0.8 and vah_rej[i-1] == 0: short_edge = False
                
            # EXECUTION TIMING: Trade fills at bar i OPEN with spread, NOT bar i-1 close
            if long_edge:
                in_pos = True
                pos_side = "BUY"
                pos_entry = o + half_spread # Buy at Ask
                pos_sl = pos_entry - sl_dist
                pos_tp = pos_entry + tp_dist
                pos_idx = i
            elif short_edge:
                in_pos = True
                pos_side = "SELL"
                pos_entry = o - half_spread # Sell at Bid
                pos_sl = pos_entry + sl_dist
                pos_tp = pos_entry - tp_dist
                pos_idx = i

    df_res = pd.DataFrame(trades)
    if df_res.empty:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_pips": 0.0, "max_dd": 0.0}
        
    wins = df_res[df_res["status"] == "WIN"]
    losses = df_res[df_res["status"] == "LOSS"]
    wr = len(wins) / len(df_res) * 100.0
    gp = wins["pips"].sum()
    gl = abs(losses["pips"].sum())
    pf = (gp / gl) if gl > 0 else 0.0
    net = df_res["pips"].sum()
    
    cum = df_res["pips"].cumsum()
    max_dd = (cum.cummax() - cum).max()
    
    return {
        "trades": len(df_res),
        "win_rate": round(wr, 1),
        "profit_factor": round(pf, 2),
        "net_pips": round(net, 1),
        "max_dd": round(max_dd, 1),
        "avg_trade": round(net / len(df_res), 2)
    }

def main():
    print("=" * 80)
    print("SKEPTICAL QUANT AUDIT: EUR/JPY STRATEGY")
    print("=" * 80)
    
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    table = pq.read_table(
        pq_path, 
        filters=[("time", ">=", pd.Timestamp("2023-01-01", tz="UTC"))]
    )
    df = table.to_pandas()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)
    
    # 1. 2025-2026 Evaluation Period (where parameters were tuned)
    mask_2025 = df["time"] >= "2025-01-01"
    df_2025 = df[mask_2025].reset_index(drop=True)
    
    p1_2025 = compute_ml_probabilities(df_2025, "EURJPY", "M15")
    p3b_2025 = compute_model3_probabilities(df_2025, "EURJPY", direction=1, timeframe="M15")
    p3s_2025 = compute_model3_probabilities(df_2025, "EURJPY", direction=-1, timeframe="M15")
    ph1_2025 = np.where(df_2025["close"].values >= df_2025["ema_50"].values, 0.55, 0.45)
    
    # 2. 2023-2024 Untouched Holdout Period
    mask_holdout = (df["time"] >= "2023-01-01") & (df["time"] < "2025-01-01")
    df_holdout = df[mask_holdout].reset_index(drop=True)
    
    p1_hold = compute_ml_probabilities(df_holdout, "EURJPY", "M15")
    p3b_hold = compute_model3_probabilities(df_holdout, "EURJPY", direction=1, timeframe="M15")
    p3s_hold = compute_model3_probabilities(df_holdout, "EURJPY", direction=-1, timeframe="M15")
    ph1_hold = np.where(df_holdout["close"].values >= df_holdout["ema_50"].values, 0.55, 0.45)

    print("\n--- TEST 1: COST SENSITIVITY (2025-2026 Tuned Sample) ---")
    print(f"Mathematical breakeven win rate for TP 12p / SL 24p at zero cost: {24/(12+24)*100:.1f}%")
    print(f"Mathematical breakeven win rate at 1.2p spread: {(24+1.2)/(12-1.2 + 24+1.2)*100:.1f}%")
    print(f"Mathematical breakeven win rate at 2.4p spread (2x): {(24+2.4)/(12-2.4 + 24+2.4)*100:.1f}%")
    
    for spread in [0.0, 1.2, 2.4, 3.6]:
        r = run_rigorous_simulation(df_2025, p1_2025, p3b_2025, p3s_2025, ph1_2025, spread_pips=spread)
        cost_lbl = "Zero Cost (Earlier Reported)" if spread == 0.0 else f"{spread:.1f}p Spread"
        print(f"Cost: {cost_lbl:<30} | Tr: {r['trades']} | WR: {r['win_rate']}% | PF: {r['profit_factor']} | Net: {r['net_pips']}p | MaxDD: {r['max_dd']}p | Avg: {r['avg_trade']}p")

    print("\n--- TEST 2: TRUE OUT-OF-SAMPLE HOLDOUT (2023-2024 Untouched Data) ---")
    for spread in [0.0, 1.2, 2.4]:
        r_hold = run_rigorous_simulation(df_holdout, p1_hold, p3b_hold, p3s_hold, ph1_hold, spread_pips=spread)
        print(f"2023-2024 Holdout ({spread:.1f}p spread)     | Tr: {r_hold['trades']} | WR: {r_hold['win_rate']}% | PF: {r_hold['profit_factor']} | Net: {r_hold['net_pips']}p | MaxDD: {r_hold['max_dd']}p | Avg: {r_hold['avg_trade']}p")

    print("\n--- TEST 3: PLACEBO TEST (Randomized Signals with 1.2p Spread) ---")
    r_placebo = run_rigorous_simulation(df_2025, p1_2025, p3b_2025, p3s_2025, ph1_2025, spread_pips=1.2, randomize_signals=True)
    print(f"Random Placebo (1.2p spread)         | Tr: {r_placebo['trades']} | WR: {r_placebo['win_rate']}% | PF: {r_placebo['profit_factor']} | Net: {r_placebo['net_pips']}p | MaxDD: {r_placebo['max_dd']}p")

if __name__ == "__main__":
    main()
