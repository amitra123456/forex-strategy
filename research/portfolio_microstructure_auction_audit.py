"""
Portfolio-Wide Microstructure & Institutional Auction Audit:
Tests all 7 remaining pairs (EURUSD, USDJPY, GBPUSD, GBPJPY, USDCAD, AUDUSD, XAUUSD)
across the 2-Year Blind Out-Of-Sample Dataset (2025 - 2026, ~43,800 bars).
Compares:
  1. Baseline (Current dual_config.json parameters)
  2. Full Auction (Daily VWAP + Volume Delta CVD + TPO Market Profile + Calibrated Targets)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import gc
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

from research.eurjpy_microstructure_vwap_tpo_lab import (
    add_vwap_features,
    add_delta_profile_features,
    add_tpo_market_profile_features
)
from analysis.simulation_engine import compute_ml_probabilities, compute_model3_probabilities
from scripts.backtest_eurjpy_improvements import calculate_metrics

PAIR_CONFIGS = {
    "EURUSD": {
        "parquet": "data/processed/eurusd_12y_mtf_features.parquet",
        "pip_mult": 10000.0,
        "base_sl_mult": 1.2,
        "base_tp_mult": 1.5,
        "base_m1_l": 0.60,
        "base_m1_s": 0.40,
        "base_m3": 0.50,
        "auc_tp_pips": 8.0,
        "auc_sl_pips": 16.0,
        "auc_m1_l": 0.56,
        "auc_m1_s": 0.44,
        "auc_m3": 0.45
    },
    "USDJPY": {
        "parquet": "data/processed/usdjpy_12y_mtf_features.parquet",
        "pip_mult": 100.0,
        "base_sl_mult": 1.6,
        "base_tp_mult": 1.92,
        "base_m1_l": 0.53,
        "base_m1_s": 0.47,
        "base_m3": 0.45,
        "auc_tp_pips": 8.0,
        "auc_sl_pips": 20.0,
        "auc_m1_l": 0.53,
        "auc_m1_s": 0.47,
        "auc_m3": 0.45
    },
    "GBPUSD": {
        "parquet": "data/processed/gbpusd_mtf_features_12y.parquet",
        "pip_mult": 10000.0,
        "base_sl_mult": 1.5,
        "base_tp_mult": 2.2,
        "base_m1_l": 0.56,
        "base_m1_s": 0.44,
        "base_m3": 0.50,
        "auc_tp_pips": 10.0,
        "auc_sl_pips": 20.0,
        "auc_m1_l": 0.55,
        "auc_m1_s": 0.45,
        "auc_m3": 0.45
    },
    "GBPJPY": {
        "parquet": "data/processed/gbpjpy_mtf_features_12y.parquet",
        "pip_mult": 100.0,
        "base_sl_mult": 1.2,
        "base_tp_mult": 1.5,
        "base_m1_l": 0.55,
        "base_m1_s": 0.45,
        "base_m3": 0.45,
        "auc_tp_pips": 14.0,
        "auc_sl_pips": 28.0,
        "auc_m1_l": 0.55,
        "auc_m1_s": 0.45,
        "auc_m3": 0.45
    },
    "USDCAD": {
        "parquet": "data/processed/usdcad_mtf_features_12y.parquet",
        "pip_mult": 10000.0,
        "base_sl_mult": 1.5,
        "base_tp_mult": 2.5,
        "base_m1_l": 0.52,
        "base_m1_s": 0.48,
        "base_m3": 0.2131,
        "auc_tp_pips": 8.0,
        "auc_sl_pips": 18.0,
        "auc_m1_l": 0.53,
        "auc_m1_s": 0.47,
        "auc_m3": 0.35
    },
    "AUDUSD": {
        "parquet": "data/processed/audusd_mtf_features_12y.parquet",
        "pip_mult": 10000.0,
        "base_sl_mult": 1.2,
        "base_tp_mult": 1.5,
        "base_m1_l": 0.55,
        "base_m1_s": 0.45,
        "base_m3": 0.45,
        "auc_tp_pips": 8.0,
        "auc_sl_pips": 16.0,
        "auc_m1_l": 0.54,
        "auc_m1_s": 0.46,
        "auc_m3": 0.42
    },
    "XAUUSD": {
        "parquet": "data/processed/xauusd_mtf_features_12y.parquet",
        "pip_mult": 1.0,
        "base_sl_mult": 1.5,
        "base_tp_mult": 2.4,
        "base_m1_l": 0.58,
        "base_m1_s": 0.45,
        "base_m3": 0.24,
        "auc_tp_pips": 4.0, # $4 on Gold
        "auc_sl_pips": 8.0, # $8 on Gold
        "auc_m1_l": 0.57,
        "auc_m1_s": 0.45,
        "auc_m3": 0.35
    }
}

def simulate_trades(df, p_m1, p_m3_bull, p_m3_bear, p_h1, cfg, mode="BASE"):
    times = df["time"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    pip_mult = cfg["pip_mult"]
    
    use_auction = (mode == "AUCTION")
    atrs = (df["atr_15"].values if "atr_15" in df.columns else df["atr"].values) * pip_mult
    
    trades = []
    in_pos = False
    pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
    pos_idx = 0
    
    for i in range(1, len(df)):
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
                if hit_tp:
                    pips = (pos_tp - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - pos_tp)*pip_mult
                elif hit_sl:
                    pips = (pos_sl - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - pos_sl)*pip_mult
                else:
                    pips = (c - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - c)*pip_mult
                trades.append({"pips": pips, "status": "WIN" if pips > 0 else "LOSS"})
                in_pos = False
                
        if not in_pos:
            if t.hour in [21, 22, 23] or t.weekday() >= 5:
                continue
                
            p1 = p_m1[i-1]
            p3b = p_m3_bull[i-1]
            p3s = p_m3_bear[i-1]
            h1 = p_h1[i-1]
            
            if mode == "BASE":
                long_edge = (p1 >= cfg["base_m1_l"]) and (p3b >= cfg["base_m3"]) and (h1 >= 0.50)
                short_edge = (p1 <= cfg["base_m1_s"]) and (p3s >= cfg["base_m3"]) and (h1 <= 0.50)
                cur_atr = atrs[i-1] if (atrs[i-1] > 0 and not np.isnan(atrs[i-1])) else (15.0 if "JPY" in cfg.get("name","") else 0.0015)
                sl_pips = cur_atr * cfg["base_sl_mult"]
                tp_pips = cur_atr * cfg["base_tp_mult"]
            else: # AUCTION
                long_edge = (p1 >= cfg["auc_m1_l"]) and (p3b >= cfg["auc_m3"]) and (h1 >= 0.50)
                short_edge = (p1 <= cfg["auc_m1_s"]) and (p3s >= cfg["auc_m3"]) and (h1 <= 0.50)
                
                # VWAP filter
                vwap_val = df["daily_vwap"].values[i-1]
                long_edge = long_edge and (closes[i-1] >= vwap_val)
                short_edge = short_edge and (closes[i-1] <= vwap_val)
                
                # Delta filter
                d_norm = df["norm_delta_16b"].values[i-1]
                b_abs = df["bullish_absorption"].values[i-1]
                s_abs = df["bearish_absorption"].values[i-1]
                long_edge = long_edge and ((d_norm >= -0.05) or (b_abs == 1.0))
                short_edge = short_edge and ((d_norm <= 0.05) or (s_abs == 1.0))
                
                # TPO Value Area Guard
                val_dist = df["dist_prior_val_atr"].values[i-1]
                vah_dist = df["dist_prior_vah_atr"].values[i-1]
                val_rec = df["val_reclaim_bull"].values[i-1]
                vah_rej = df["vah_rejection_bear"].values[i-1]
                if val_dist < -0.8 and val_rec == 0: long_edge = False
                if vah_dist > 0.8 and vah_rej == 0: short_edge = False
                
                tp_pips = cfg["auc_tp_pips"]
                sl_pips = cfg["auc_sl_pips"]
                
            entry_p = closes[i-1]
            if long_edge:
                in_pos = True
                pos_side = "BUY"
                pos_entry = entry_p
                pos_sl = entry_p - sl_pips / pip_mult
                pos_tp = entry_p + tp_pips / pip_mult
                pos_idx = i
            elif short_edge:
                in_pos = True
                pos_side = "SELL"
                pos_entry = entry_p
                pos_sl = entry_p + sl_pips / pip_mult
                pos_tp = entry_p - tp_pips / pip_mult
                pos_idx = i
                
    return calculate_metrics(pd.DataFrame(trades))

def evaluate_pair(symbol, cfg):
    pq_path = PROJECT_ROOT / cfg["parquet"]
    if not pq_path.exists():
        print(f"[{symbol}] File not found: {pq_path}")
        return None
        
    print(f"\nProcessing {symbol} ({pq_path.name})...")
    table = pq.read_table(
        pq_path, 
        filters=[("time", ">=", pd.Timestamp("2024-01-01", tz="UTC"))]
    )
    df = table.to_pandas()
    del table
    gc.collect()
    
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    # Feature Engineering
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)
    
    # Slice to OOS 2025-2026
    df_oos = df[df["time"] >= "2025-01-01"].reset_index(drop=True)
    
    # Probabilities
    p_m1 = compute_ml_probabilities(df_oos, symbol, "M15")
    p_m3_bull = compute_model3_probabilities(df_oos, symbol, direction=1, timeframe="M15")
    p_m3_bear = compute_model3_probabilities(df_oos, symbol, direction=-1, timeframe="M15")
    p_h1 = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)
    
    # Run Both Modes
    m_base = simulate_trades(df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1, cfg, mode="BASE")
    m_auc = simulate_trades(df_oos, p_m1, p_m3_bull, p_m3_bear, p_h1, cfg, mode="AUCTION")
    
    return {
        "symbol": symbol,
        "base": m_base,
        "auction": m_auc
    }

def main():
    print("=" * 105)
    print("🌍 PORTFOLIO INSTITUTIONAL AUCTION MARKET AUDIT (ALL 7 PAIRS | 2025-2026 BLIND OOS)")
    print("=" * 105)
    
    results = {}
    for sym, cfg in PAIR_CONFIGS.items():
        try:
            res = evaluate_pair(sym, cfg)
            if res:
                results[sym] = res
        except Exception as e:
            print(f"Error evaluating {sym}: {e}")
            import traceback
            traceback.print_exc()
            
    print("\n" + "=" * 115)
    print(f"{'PAIR':<8} | {'MODE':<10} | {'TRADES':<7} | {'WIN RATE':<9} | {'PROFIT FACTOR':<14} | {'NET PIPS':<13} | {'MAX DD':<11} | {'AVG TRADE':<10}")
    print("=" * 115)
    
    total_base_pips = 0.0
    total_auc_pips = 0.0
    
    for sym, res in results.items():
        b = res["base"]
        a = res["auction"]
        total_base_pips += b["net_pips"]
        total_auc_pips += a["net_pips"]
        
        print(f"{sym:<8} | {'Baseline':<10} | {b['trades']:<7} | {b['win_rate']:>6.1f}%   | {b['profit_factor']:>12.2f}   | {b['net_pips']:>+10.1f}p   | {b['max_drawdown_pips']:>8.1f}p  | {b['avg_trade_pips']:>+7.2f}p")
        print(f"{sym:<8} | {'AUCTION':<10} | {a['trades']:<7} | {a['win_rate']:>6.1f}%   | {a['profit_factor']:>12.2f}   | {a['net_pips']:>+10.1f}p   | {a['max_drawdown_pips']:>8.1f}p  | {a['avg_trade_pips']:>+7.2f}p")
        print("-" * 115)
        
    print(f"\nPORTFOLIO AGGREGATE NET PIPS:")
    print(f"  * Baseline Portfolio Net: {total_base_pips:+.1f} pips")
    print(f"  * Full Auction Portfolio Net: {total_auc_pips:+.1f} pips ({total_auc_pips - total_base_pips:+.1f} pip improvement)")

if __name__ == "__main__":
    main()
