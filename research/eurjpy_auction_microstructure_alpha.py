import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import pyarrow.parquet as pq

def main():
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    print(f"Loading dataset: {pq_path}...")
    table = pq.read_table(
        pq_path, 
        filters=[("time", ">=", pd.Timestamp("2024-01-01", tz="UTC"))]
    )
    df = table.to_pandas()
    del table
    
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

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
    p_h1 = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)

    times = df_oos["time"].values
    highs = df_oos["high"].values
    lows = df_oos["low"].values
    closes = df_oos["close"].values
    atrs = (df_oos["atr_15"].values if "atr_15" in df_oos.columns else df_oos["atr"].values) * 100.0
    pip_mult = 100.0

    # Let's test combinations of:
    # 1. Conviction thresholds: (M1 >= 0.55 or 0.57, M3 >= 0.42 or 0.45)
    # 2. Microstructure Auction filters:
    #    - Pure VWAP + Delta Trend: Close > VWAP & Delta > 0
    #    - Value Area Guard: Price not trapped below VAL unless reclaiming
    #    - Absorption confirmation
    
    print("\n" + "=" * 90)
    print("🔬 ADVANCED EUR/JPY MICROSTRUCTURE & AUCTION FILTER EXPLORATION (2025-2026 OOS)")
    print("=" * 90)

    configs = [
        {"name": "Standard Base (No Auction)", "m1_buy": 0.55, "m1_sell": 0.46, "m3": 0.42, "vwap": False, "delta": False, "tpo": False, "tp": 12, "sl": 24},
        {"name": "+ VWAP Directional Bias", "m1_buy": 0.55, "m1_sell": 0.46, "m3": 0.42, "vwap": True, "delta": False, "tpo": False, "tp": 12, "sl": 24},
        {"name": "+ VWAP + Delta Confirmation", "m1_buy": 0.55, "m1_sell": 0.46, "m3": 0.42, "vwap": True, "delta": True, "tpo": False, "tp": 12, "sl": 24},
        {"name": "+ VWAP + Delta + TPO Value Guard", "m1_buy": 0.55, "m1_sell": 0.46, "m3": 0.42, "vwap": True, "delta": True, "tpo": True, "tp": 12, "sl": 24},
        {"name": "High Conviction + Full Auction", "m1_buy": 0.57, "m1_sell": 0.44, "m3": 0.44, "vwap": True, "delta": True, "tpo": True, "tp": 12, "sl": 24},
        {"name": "High Conviction + Full Auction (TP 14 / SL 24)", "m1_buy": 0.57, "m1_sell": 0.44, "m3": 0.44, "vwap": True, "delta": True, "tpo": True, "tp": 14, "sl": 24},
        {"name": "High Conviction + Full Auction (TP 15 / SL 25)", "m1_buy": 0.57, "m1_sell": 0.44, "m3": 0.44, "vwap": True, "delta": True, "tpo": True, "tp": 15, "sl": 25},
        {"name": "High Conviction + Full Auction (TP 12 / SL 28)", "m1_buy": 0.57, "m1_sell": 0.44, "m3": 0.44, "vwap": True, "delta": True, "tpo": True, "tp": 12, "sl": 28},
        {"name": "Ultra-Conviction (M1>=0.58, M3>=0.45, TP 12 / SL 26)", "m1_buy": 0.58, "m1_sell": 0.43, "m3": 0.45, "vwap": True, "delta": True, "tpo": True, "tp": 12, "sl": 26},
    ]

    for cfg in configs:
        trades = []
        in_pos = False
        pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
        pos_idx = 0
        
        tp = cfg["tp"]
        sl = cfg["sl"]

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
                p3b = p_m3_bull[i-1]
                p3s = p_m3_bear[i-1]
                h1 = p_h1[i-1]
                
                long_edge = (p1 >= cfg["m1_buy"]) and (p3b >= cfg["m3"]) and (h1 >= 0.50)
                short_edge = (p1 <= cfg["m1_sell"]) and (p3s >= cfg["m3"]) and (h1 <= 0.50)

                # VWAP condition
                if cfg["vwap"]:
                    vwap_val = df_oos["daily_vwap"].values[i-1]
                    long_edge = long_edge and (closes[i-1] >= vwap_val)
                    short_edge = short_edge and (closes[i-1] <= vwap_val)

                # Delta condition
                if cfg["delta"]:
                    d_norm = df_oos["norm_delta_16b"].values[i-1]
                    b_abs = df_oos["bullish_absorption"].values[i-1]
                    s_abs = df_oos["bearish_absorption"].values[i-1]
                    long_edge = long_edge and ((d_norm >= 0.0) or (b_abs == 1.0))
                    short_edge = short_edge and ((d_norm <= 0.0) or (s_abs == 1.0))

                # TPO condition
                if cfg["tpo"]:
                    val_dist = df_oos["dist_prior_val_atr"].values[i-1]
                    vah_dist = df_oos["dist_prior_vah_atr"].values[i-1]
                    val_rec = df_oos["val_reclaim_bull"].values[i-1]
                    vah_rej = df_oos["vah_rejection_bear"].values[i-1]
                    
                    # Do not buy deep below VAL unless reclaiming
                    if val_dist < -0.8 and val_rec == 0:
                        long_edge = False
                    # Do not sell deep above VAH unless rejecting
                    if vah_dist > 0.8 and vah_rej == 0:
                        short_edge = False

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
        print(f"{cfg['name']:<52} | Tr: {m['trades']:<4} | WR: {m['win_rate']:>5.1f}% | PF: {m['profit_factor']:>4.2f} | Net: {m['net_pips']:>+7.1f}p | MaxDD: {m['max_drawdown_pips']:>5.1f}p")

if __name__ == "__main__":
    main()
