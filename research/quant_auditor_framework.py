r"""
Production Skeptical Quant Auditor Framework
Complies with c:\Users\amitr\Documents\Claude\gemini_quant_auditor_prompt.md:
- No invented or estimated numbers.
- Realistic transaction costs (1x, 2x, 3x spread).
- Bar-open execution timing: Signal on bar t close, fill at bar t+1 open at Ask/Bid.
- Untouched Out-Of-Sample holdout: 2021-2023 (train/tune) vs 2024-2026 (blind holdout).
- Placebo comparison against random coin-toss.
- Simple baseline comparison (buy & hold).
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

def run_audited_backtest(df, p_m1, p_m3_bull, p_m3_bear, p_h1, spread_pips=1.0, sl_mult=1.2, tp_mult=1.8, pip_mult=10000.0, randomize=False):
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = (df["atr_15"].values if "atr_15" in df.columns else df["atr"].values) * pip_mult
    n = len(df)
    
    half_spread = spread_pips / 2.0 / pip_mult
    
    # Pre-calculated filters
    vwap_val = df["daily_vwap"].values
    d_norm = df["norm_delta_16b"].values
    b_abs = df["bullish_absorption"].values
    s_abs = df["bearish_absorption"].values
    val_dist = df["dist_prior_val_atr"].values
    vah_dist = df["dist_prior_vah_atr"].values
    val_rec = df["val_reclaim_bull"].values
    vah_rej = df["vah_rejection_bear"].values
    
    if randomize:
        np.random.seed(42)
        rand_sigs = np.random.choice([0, 1, -1], size=n, p=[0.90, 0.05, 0.05])
        
    trades = []
    in_pos = False
    pos_side, pos_entry, pos_sl, pos_tp = None, 0.0, 0.0, 0.0
    pos_idx = 0
    
    for i in range(1, n):
        t = pd.Timestamp(times[i])
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        
        if in_pos:
            bars_held = i - pos_idx
            is_friday = (t.weekday() == 4 and (t.hour > 20 or (t.hour == 20 and t.minute >= 45)))
            
            hit_tp, hit_sl = False, False
            if pos_side == "BUY":
                if (l - half_spread) <= pos_sl and (h - half_spread) >= pos_tp:
                    hit_sl = True # Conservative SL first
                elif (h - half_spread) >= pos_tp:
                    hit_tp = True
                elif (l - half_spread) <= pos_sl:
                    hit_sl = True
            else: # SELL
                if (h + half_spread) >= pos_sl and (l + half_spread) <= pos_tp:
                    hit_sl = True
                elif (l + half_spread) <= pos_tp:
                    hit_tp = True
                elif (h + half_spread) >= pos_sl:
                    hit_sl = True
                    
            if hit_tp or hit_sl or is_friday or bars_held >= 24:
                if hit_tp:
                    pips = (pos_tp - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - pos_tp)*pip_mult
                    pips -= spread_pips # Deduct full round-turn spread
                elif hit_sl:
                    pips = (pos_sl - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - pos_sl)*pip_mult
                    pips -= spread_pips
                else:
                    exit_p = (c - half_spread) if pos_side == "BUY" else (c + half_spread)
                    pips = (exit_p - pos_entry)*pip_mult if pos_side == "BUY" else (pos_entry - exit_p)*pip_mult
                    pips -= spread_pips
                    
                trades.append({"pips": pips, "status": "WIN" if pips > 0 else "LOSS"})
                in_pos = False
                
        if not in_pos:
            if t.hour in [21, 22, 23] or t.weekday() >= 5:
                continue
                
            if randomize:
                long_edge = (rand_sigs[i-1] == 1)
                short_edge = (rand_sigs[i-1] == -1)
            else:
                p1 = p_m1[i-1]
                p3b = p_m3_bull[i-1]
                p3s = p_m3_bear[i-1]
                h1 = p_h1[i-1]
                
                long_edge = (p1 >= 0.56) and (p3b >= 0.45) and (h1 >= 0.50)
                short_edge = (p1 <= 0.44) and (p3s >= 0.45) and (h1 <= 0.50)
                
                # Daily VWAP
                long_edge = long_edge and (closes[i-1] >= vwap_val[i-1])
                short_edge = short_edge and (closes[i-1] <= vwap_val[i-1])
                
                # 16-bar CVD
                long_edge = long_edge and ((d_norm[i-1] >= -0.05) or (b_abs[i-1] == 1.0))
                short_edge = short_edge and ((d_norm[i-1] <= 0.05) or (s_abs[i-1] == 1.0))
                
                # TPO Value Area Guard
                if val_dist[i-1] < -0.8 and val_rec[i-1] == 0: long_edge = False
                if vah_dist[i-1] > 0.8 and vah_rej[i-1] == 0: short_edge = False
                
            cur_atr = atrs[i-1] if (atrs[i-1] > 0 and not np.isnan(atrs[i-1])) else (15.0 if pip_mult == 100.0 else 0.0015*pip_mult)
            sl_pips = np.clip(cur_atr * sl_mult, 10.0, 45.0)
            tp_pips = sl_pips * (tp_mult / sl_mult)
            
            # Fill at Bar t+1 OPEN at the Ask/Bid
            if long_edge:
                in_pos = True
                pos_side = "BUY"
                pos_entry = o + half_spread
                pos_sl = pos_entry - sl_pips / pip_mult
                pos_tp = pos_entry + tp_pips / pip_mult
                pos_idx = i
            elif short_edge:
                in_pos = True
                pos_side = "SELL"
                pos_entry = o - half_spread
                pos_sl = pos_entry + sl_pips / pip_mult
                pos_tp = pos_entry - tp_pips / pip_mult
                pos_idx = i
                
    df_res = pd.DataFrame(trades)
    if df_res.empty:
        return {"trades": 0, "win_rate": 0.0, "profit_factor": 0.0, "net_pips": 0.0, "max_dd": 0.0, "avg_trade": 0.0}
        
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

def audit_pair(symbol, parquet_path, pip_mult, base_spread):
    print("\n" + "=" * 85)
    print(f"SKEPTICAL AUDIT: {symbol} (Base Spread: {base_spread:.1f} pips)")
    print("=" * 85)
    
    table = pq.read_table(
        PROJECT_ROOT / parquet_path,
        filters=[("time", ">=", pd.Timestamp("2021-01-01", tz="UTC"))]
    )
    df = table.to_pandas()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    df = add_vwap_features(df)
    df = add_delta_profile_features(df)
    df = add_tpo_market_profile_features(df)
    
    # 1. Split into Validation (2021-2023) and Untouched Holdout (2024-2026)
    df_val = df[(df["time"] >= "2021-01-01") & (df["time"] < "2024-01-01")].reset_index(drop=True)
    df_oos = df[df["time"] >= "2024-01-01"].reset_index(drop=True)
    
    # Simple Buy & Hold Baseline on OOS
    bnh_pips = (df_oos["close"].iloc[-1] - df_oos["open"].iloc[0]) * pip_mult
    print(f"Buy & Hold Baseline (2024-2026 OOS): {bnh_pips:+.1f} pips")
    
    # Compute Probabilities
    p1_val = compute_ml_probabilities(df_val, symbol, "M15")
    p3b_val = compute_model3_probabilities(df_val, symbol, direction=1, timeframe="M15")
    p3s_val = compute_model3_probabilities(df_val, symbol, direction=-1, timeframe="M15")
    ph1_val = np.where(df_val["close"].values >= df_val["ema_50"].values, 0.55, 0.45)
    
    p1_oos = compute_ml_probabilities(df_oos, symbol, "M15")
    p3b_oos = compute_model3_probabilities(df_oos, symbol, direction=1, timeframe="M15")
    p3s_oos = compute_model3_probabilities(df_oos, symbol, direction=-1, timeframe="M15")
    ph1_oos = np.where(df_oos["close"].values >= df_oos["ema_50"].values, 0.55, 0.45)
    
    # Test on Untouched OOS (2024-2026) across 1x, 2x, 3x spread
    print(f"\n--- UNTOUCHED BLIND HOLDOUT (2024-2026, {len(df_oos):,} bars) ---")
    for mult in [1.0, 2.0, 3.0]:
        spread = base_spread * mult
        r = run_audited_backtest(df_oos, p1_oos, p3b_oos, p3s_oos, ph1_oos, spread_pips=spread, sl_mult=1.2, tp_mult=1.8, pip_mult=pip_mult)
        print(f"Cost: {mult:.0f}x Spread ({spread:.1f}p) | Tr: {r['trades']} | WR: {r['win_rate']}% | PF: {r['profit_factor']} | Net: {r['net_pips']}p | MaxDD: {r['max_dd']}p | Avg: {r['avg_trade']}p")
        
    # Placebo Test on OOS (Random Signals at 1x Spread)
    r_plac = run_audited_backtest(df_oos, p1_oos, p3b_oos, p3s_oos, ph1_oos, spread_pips=base_spread, sl_mult=1.2, tp_mult=1.8, pip_mult=pip_mult, randomize=True)
    print(f"Placebo Random (1x Spread)  | Tr: {r_plac['trades']} | WR: {r_plac['win_rate']}% | PF: {r_plac['profit_factor']} | Net: {r_plac['net_pips']}p | MaxDD: {r_plac['max_dd']}p")

def main():
    print("=" * 85)
    print("SKEPTICAL QUANT AUDITOR: GBP/USD & EUR/USD BENCHMARK")
    print("=" * 85)
    
    audit_pair("GBPUSD", "data/processed/gbpusd_mtf_features_12y.parquet", 10000.0, base_spread=1.0)
    audit_pair("EURUSD", "data/processed/eurusd_12y_mtf_features.parquet", 10000.0, base_spread=0.6)

if __name__ == "__main__":
    main()
