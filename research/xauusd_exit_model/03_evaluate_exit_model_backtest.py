"""
Phase 3: Rigorous A/B Comparative Backtest of XAU/USD
Compares:
1. Traditional Static Brackets (TP 2.95x ATR, SL 2.0x ATR, Max Hold 12b)
2. Current Production Rule (Midpoint Alpha Lock 50% TP at Bar 6-10)
3. Challenger: LightGBM Dynamic Exit Model (Evaluates trade at each bar)
Evaluated across In-Sample, Out-of-Sample, and Full 4.25-Year Dataset.
"""
import sys
import os
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
import joblib

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from data.data_loader import load_candles, compute_atr
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    compute_ml_probabilities,
    compute_model3_probabilities
)

SYMBOL = "XAUUSD"
p = get_pair_parameters(SYMBOL)
pip_mult = get_pip_multiplier(SYMBOL)

# 1. Load full M15 history
df = load_candles(SYMBOL, "M15", date_range="All History")
n_total = len(df)
n_train = int(n_total * 0.8)

tri_session = [(3, 7), (11, 16), (17, 24), (0, 1)]

# Pre-compute indicators
close = df["close"].values
high = df["high"].values
low = df["low"].values
open_p = df["open"].values
vol = df["volume"].values
atr14 = compute_atr(df, pip_mult, 14).values

vol_series = pd.Series(vol)
vol_ma20 = (vol_series / (vol_series.rolling(20).mean() + 1e-5)).fillna(1.0).values
candle_range = (high - low) + 1e-6
body_size = np.abs(close - open_p)
candle_body_ratio = (body_size / candle_range)
upper_wick_ratio = (high - np.maximum(open_p, close)) / candle_range
lower_wick_ratio = (np.minimum(open_p, close) - low) / candle_range

m1_probs = compute_ml_probabilities(df, SYMBOL, timeframe="M15")
m3_long = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
m3_short = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")

# Load Exit Model
exit_artifact = joblib.load("models/lgbm_xauusd_exit_model.joblib")
exit_model = exit_artifact["model"]
exit_features = exit_artifact["features"]

# Session check helper
from config.sessions import is_in_session

def run_custom_simulation(exit_mode: str = "midpoint_rule", exit_thresh: float = 0.50):
    """
    Simulates trading XAU/USD bar-by-bar with identical entry signals,
    varying only the trade exit policy:
    - 'static_brackets': Only SL, TP, and Max Hold 12
    - 'midpoint_rule': Current production (50% TP lock in Bars 6-10)
    - 'ml_exit_model': Dynamic ML Exit Model evaluated on each bar
    """
    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_sl_pips = 0.0
    pos_tp_pips = 0.0
    mfe_so_far = 0.0
    m1_entry = 0.0
    m3_entry = 0.0
    atr_entry = 0.0
    
    long_thresh = float(p.get("long_thresh", 0.65))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_cutoff = float(p.get("model3_threshold", 0.85))
    max_hold_bars = int(p.get("max_hold_bars", 12))
    tp_mult = float(p.get("tp_atr_mult", 2.95))
    sl_mult = float(p.get("sl_atr_mult", 2.0))
    spread_pips = float(p.get("spread_pips", 1.0))
    
    for i in range(50, len(df)):
        cur_time = df["time"].iloc[i]
        hour = cur_time.hour
        in_sess = is_in_session(hour, "🌟 XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
        
        # 1. Manage Open Position
        if in_pos:
            bars_held = i - pos_entry_idx
            c_price = close[i]
            h_price = high[i]
            l_price = low[i]
            
            # Check hard SL / TP intrabar first
            hit_tp = False
            hit_sl = False
            
            if pos_dir == 1:
                if (h_price - pos_entry_price) * pip_mult >= pos_tp_pips:
                    hit_tp = True
                elif (pos_entry_price - l_price) * pip_mult >= pos_sl_pips:
                    hit_sl = True
            else:
                if (pos_entry_price - l_price) * pip_mult >= pos_tp_pips:
                    hit_tp = True
                elif (h_price - pos_entry_price) * pip_mult >= pos_sl_pips:
                    hit_sl = True
                    
            if hit_tp:
                trades.append({
                    "entry_idx": pos_entry_idx,
                    "exit_idx": i,
                    "direction": pos_dir,
                    "pips": pos_tp_pips - spread_pips,
                    "reason": "Take-Profit",
                    "bars_held": bars_held,
                    "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
            elif hit_sl:
                trades.append({
                    "entry_idx": pos_entry_idx,
                    "exit_idx": i,
                    "direction": pos_dir,
                    "pips": -pos_sl_pips - spread_pips,
                    "reason": "Stop-Loss",
                    "bars_held": bars_held,
                    "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
                
            # If not stopped out, evaluate bar close management
            cur_gain = (c_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - c_price) * pip_mult
            bar_best = (h_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - l_price) * pip_mult
            mfe_so_far = max(mfe_so_far, bar_best, cur_gain)
            profit_bleed = mfe_so_far - cur_gain
            
            # Policy A: Current Production Midpoint Lock
            if exit_mode == "midpoint_rule":
                mid_start = max(2, (max_hold_bars // 2) - 2)
                mid_end = min(max_hold_bars - 2, (max_hold_bars // 2) + 2)
                if (mid_start <= bars_held <= mid_end) and (cur_gain >= (pos_tp_pips * 0.50)):
                    trades.append({
                        "entry_idx": pos_entry_idx,
                        "exit_idx": i,
                        "direction": pos_dir,
                        "pips": cur_gain - spread_pips,
                        "reason": "Midpoint-Alpha-Exit",
                        "bars_held": bars_held,
                        "is_in_sample": int(pos_entry_idx < n_train)
                    })
                    in_pos = False
                    continue
                    
            # Policy B: ML Dynamic Exit Model
            elif exit_mode == "ml_exit_model":
                # Build feature vector for current bar
                m1_now = float(m1_probs[i])
                m3_now = float(m3_long[i]) if pos_dir == 1 else float(m3_short[i])
                m1_delta = (m1_now - m1_entry) if pos_dir == 1 else (m1_entry - m1_now)
                m3_delta = m3_now - m3_entry
                
                v_ratio = float(vol_ma20[i])
                c_body = float(candle_body_ratio[i])
                u_wick = float(upper_wick_ratio[i])
                l_wick = float(lower_wick_ratio[i])
                reversal_wick = u_wick if pos_dir == 1 else l_wick
                
                feat_dict = {
                    "bar_offset": bars_held,
                    "cur_gain_pips": cur_gain,
                    "cur_r_multiple": cur_gain / (pos_sl_pips + 1e-5),
                    "pct_of_tp": cur_gain / (pos_tp_pips + 1e-5),
                    "mfe_so_far": mfe_so_far,
                    "profit_bleed": profit_bleed,
                    "bleed_ratio": profit_bleed / (mfe_so_far + 1e-5),
                    "m1_prob": m1_now,
                    "m1_delta": m1_delta,
                    "m3_score": m3_now,
                    "m3_delta": m3_delta,
                    "vol_ratio": v_ratio,
                    "candle_body_ratio": c_body,
                    "reversal_wick_ratio": reversal_wick,
                    "atr_current": float(atr14[i]),
                    "atr_ratio": float(atr14[i]) / (atr_entry + 1e-5)
                }
                
                X_bar = pd.DataFrame([feat_dict])[exit_features]
                p_exit = float(exit_model.predict_proba(X_bar)[:, 1][0])
                
                # If model predicts exit and we are in profit, liquidate!
                if p_exit >= exit_thresh and cur_gain > 5.0:
                    trades.append({
                        "entry_idx": pos_entry_idx,
                        "exit_idx": i,
                        "direction": pos_dir,
                        "pips": cur_gain - spread_pips,
                        "reason": f"ML-Exit (P={p_exit:.2f})",
                        "bars_held": bars_held,
                        "is_in_sample": int(pos_entry_idx < n_train)
                    })
                    in_pos = False
                    continue
                    
            # Policy C: Max Hold Expiry
            if bars_held >= max_hold_bars:
                trades.append({
                    "entry_idx": pos_entry_idx,
                    "exit_idx": i,
                    "direction": pos_dir,
                    "pips": cur_gain - spread_pips,
                    "reason": "Max-Hold-Expiry",
                    "bars_held": bars_held,
                    "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
                
        # 2. Evaluate New Entry
        if not in_pos and in_sess:
            m1_p = m1_probs[i]
            sig = 0
            if m1_p >= long_thresh:
                sig = 1
            elif m1_p <= short_thresh:
                sig = -1
                
            if sig != 0:
                m3_p = float(m3_long[i]) if sig == 1 else float(m3_short[i])
                if m3_p >= m3_cutoff:
                    # Open position
                    in_pos = True
                    pos_dir = sig
                    pos_entry_price = close[i]
                    pos_entry_idx = i
                    cur_atr = atr14[i]
                    pos_sl_pips = cur_atr * sl_mult
                    pos_tp_pips = cur_atr * tp_mult
                    mfe_so_far = 0.0
                    m1_entry = m1_p
                    m3_entry = m3_p
                    atr_entry = cur_atr
                    
    tdf = pd.DataFrame(trades)
    return tdf

print("Simulating Setting 1: Static Brackets (No Midpoint Lock)...")
tdf_static = run_custom_simulation("static_brackets")

print("Simulating Setting 2: Current Production (Midpoint Alpha Lock 50% TP)...")
tdf_mid = run_custom_simulation("midpoint_rule")

print("Simulating Setting 3: Challenger (LightGBM Dynamic Exit Model)...")
tdf_ml = run_custom_simulation("ml_exit_model", exit_thresh=0.55)

def analyze_policy(tdf: pd.DataFrame, name: str):
    is_df = tdf[tdf["is_in_sample"] == 1]
    oos_df = tdf[tdf["is_in_sample"] == 0]
    
    def get_stats(sub: pd.DataFrame):
        t = len(sub)
        if t == 0:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0
        w = len(sub[sub["pips"] > 0])
        wr = (w / t) * 100.0
        tot_pips = sub["pips"].sum()
        avg_pip = tot_pips / t
        gp = sub[sub["pips"] > 0]["pips"].sum()
        gl = abs(sub[sub["pips"] <= 0]["pips"].sum())
        pf = (gp / gl) if gl > 0 else 99.0
        avg_hold = sub["bars_held"].mean()
        return t, wr, pf, tot_pips, avg_pip, avg_hold

    t_all, wr_all, pf_all, pips_all, ap_all, hold_all = get_stats(tdf)
    t_is, wr_is, pf_is, pips_is, ap_is, hold_is = get_stats(is_df)
    t_oos, wr_oos, pf_oos, pips_oos, ap_oos, hold_oos = get_stats(oos_df)
    
    return {
        "Policy": name,
        "Total Trades": t_all,
        "Total WR (%)": wr_all,
        "Total PF": pf_all,
        "Total Pips": pips_all,
        "Avg Pip/Tr": ap_all,
        "Avg Bars Held": hold_all,
        "IS WR (%)": wr_is,
        "IS PF": pf_is,
        "IS Pips": pips_is,
        "OOS WR (%)": wr_oos,
        "OOS PF": pf_oos,
        "OOS Pips": pips_oos,
        "OOS Avg Pip": ap_oos
    }

res_list = [
    analyze_policy(tdf_static, "1. Static Brackets (No Midpoint)"),
    analyze_policy(tdf_mid, "2. Current Production (Midpoint Lock)"),
    analyze_policy(tdf_ml, "3. Challenger: LightGBM Exit Model")
]

res_df = pd.DataFrame(res_list)
csv_out = Path("research/xauusd_exit_model/xauusd_exit_model_comparison.csv")
res_df.to_csv(csv_out, index=False)

print("\n" + "="*110)
print(f"{'Exit Policy':38s} | {'Trades':6s} | {'Win Rate':8s} | {'PF':5s} | {'Total Pips':12s} | {'Avg Pip':8s} | {'OOS Pips':10s} | {'OOS PF':6s}")
print("="*110)
for _, r in res_df.iterrows():
    print(f"{r['Policy']:38s} | {r['Total Trades']:6d} | {r['Total WR (%)']:7.1f}% | {r['Total PF']:5.2f} | {r['Total Pips']:12,.1f} | {r['Avg Pip/Tr']:7.1f}p | {r['OOS Pips']:10,.1f} | {r['OOS PF']:6.2f}")
print("="*110)
print(f"Results saved to: {csv_out}")
