import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

def main():
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    print(f"Loading dataset with PyArrow pushdown filter: {pq_path}...")
    import pyarrow.parquet as pq
    table = pq.read_table(
        pq_path, 
        filters=[("time", ">=", pd.Timestamp("2024-01-01", tz="UTC"))]
    )
    df = table.to_pandas()
    del table
    import gc
    gc.collect()
    
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    print(f"Loaded 2024-2026 window: {len(df):,} bars ({df.memory_usage().sum() / 1e6:.1f} MB)")

    from research.eurjpy_microstructure_vwap_tpo_lab import (
        add_vwap_features,
        add_delta_profile_features,
        add_tpo_market_profile_features
    )
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)

    df_oos = df[df["time"] >= "2025-01-01"].reset_index(drop=True)

    from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
    from scripts.backtest_eurjpy_improvements import calculate_metrics

    p_m1 = compute_ml_probabilities(df_oos, "EURJPY", "M15")
    p_m3_bull = compute_model3_probabilities(df_oos, "EURJPY", direction=1, timeframe="M15")
    p_m3_bear = compute_model3_probabilities(df_oos, "EURJPY", direction=-1, timeframe="M15")

    # Auction signals
    above_vwap = (df_oos["close"] >= df_oos["daily_vwap"])
    below_vwap = (df_oos["close"] <= df_oos["daily_vwap"])
    delta_bull = (df_oos["norm_delta_16b"] >= 0.0) | (df_oos["bullish_absorption"] == 1.0)
    delta_bear = (df_oos["norm_delta_16b"] <= 0.0) | (df_oos["bearish_absorption"] == 1.0)
    tpo_buy_ok = ~((df_oos["dist_prior_val_atr"] < -0.8) & (df_oos["val_reclaim_bull"] == 0))
    tpo_sell_ok = ~((df_oos["dist_prior_vah_atr"] > 0.8) & (df_oos["vah_rejection_bear"] == 0))

    p_h1 = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)

    p3_b_filt = p_m3_bull.copy()
    p3_s_filt = p_m3_bear.copy()
    p3_b_filt[~(above_vwap & delta_bull & tpo_buy_ok)] = 0.0
    p3_s_filt[~(below_vwap & delta_bear & tpo_sell_ok)] = 0.0

    print(f"\n=== TARGET GRID OPTIMIZATION (OOS 2025-2026, {len(df_oos):,} bars) ===")
    print(f"{'TP':<5} | {'SL':<5} | {'Trades':<7} | {'Win Rate':<9} | {'Profit Factor':<13} | {'Net Pips':<12} | {'Max DD':<10} | {'Avg Pips':<10}")
    print("-" * 85)

    times = df_oos["time"].values
    highs = df_oos["high"].values
    lows = df_oos["low"].values
    closes = df_oos["close"].values
    pip_mult = 100.0

    for tp in [8, 10, 12, 14, 16, 18, 20]:
        for sl in [14, 18, 22, 26, 30]:
            trades = []
            in_pos = False
            pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
            pos_idx = 0
            
            for i in range(1, len(df_oos)):
                t = pd.Timestamp(times[i])
                h, l, c = highs[i], lows[i], closes[i]
                
                if in_pos:
                    bars_held = i - pos_idx
                    is_friday = (t.weekday() == 4 and (t.hour > 20 or (t.hour == 20 and t.minute >= 45)))
                    
                    hit_tp, hit_sl = False, False
                    if pos_side == "BUY":
                        if l <= pos_sl and h >= pos_tp: hit_sl = True
                        elif h >= pos_tp: hit_tp = True
                        elif l <= pos_sl: hit_sl = True
                    else:
                        if h >= pos_sl and l <= pos_tp: hit_sl = True
                        elif l <= pos_tp: hit_tp = True
                        elif h >= pos_sl: hit_sl = True
                        
                    if hit_tp or hit_sl or is_friday or bars_held >= 24:
                        if hit_tp: pips = tp
                        elif hit_sl: pips = -sl
                        else: pips = (c - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - c)*pip_mult
                        trades.append({"pips": pips, "status": "WIN" if pips > 0 else "LOSS"})
                        in_pos = False
                        
                if not in_pos:
                    if t.hour in [21, 22, 23] or t.weekday() >= 5:
                        continue
                    p1 = p_m1[i-1]
                    p3b = p3_b_filt[i-1]
                    p3s = p3_s_filt[i-1]
                    h1 = p_h1[i-1]
                    
                    long_edge = (p1 >= 0.55) and (p3b >= 0.42) and (h1 >= 0.50)
                    short_edge = (p1 <= 0.46) and (p3s >= 0.42) and (h1 <= 0.50)
                    
                    entry_p = closes[i-1]
                    if long_edge:
                        in_pos = True
                        pos_side = "BUY"
                        pos_entry = entry_p
                        pos_sl = entry_p - sl / pip_mult
                        pos_tp = entry_p + tp / pip_mult
                        pos_idx = i
                    elif short_edge:
                        in_pos = True
                        pos_side = "SELL"
                        pos_entry = entry_p
                        pos_sl = entry_p + sl / pip_mult
                        pos_tp = entry_p - tp / pip_mult
                        pos_idx = i
                        
            m = calculate_metrics(pd.DataFrame(trades))
            if m["trades"] >= 50:
                print(f"{tp:2d}p   | {sl:2d}p   | {m['trades']:<7} | {m['win_rate']:>6.1f}%   | {m['profit_factor']:>11.2f}   | {m['net_pips']:>+9.1f}p  | {m['max_drawdown_pips']:>7.1f}p  | {m['avg_trade_pips']:>+7.2f}p")

if __name__ == "__main__":
    main()
