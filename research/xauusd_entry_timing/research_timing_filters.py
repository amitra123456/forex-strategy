"""
Research Project: XAU/USD Entry Timing Optimization (Anti-Chase & Anti-Knife Filters)
Investigates whether filtering out 'Too Early' (Falling Knife) and 'Too Late' (Chasing the Move)
entries improves Win Rate, Profit Factor, and Expectancy on Gold (XAU/USD).
"""
import sys
import os
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np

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
from config.sessions import is_in_session

print("="*90)
print("XAU/USD RESEARCH: ENTRY TIMING OPTIMIZATION (ANTI-CHASE & ANTI-KNIFE)")
print("="*90)

SYMBOL = "XAUUSD"
p = get_pair_parameters(SYMBOL)
pip_mult = get_pip_multiplier(SYMBOL)

# 1. Load full M15 history
df = load_candles(SYMBOL, "M15", date_range="All History")
n_total = len(df)
n_train = int(n_total * 0.8)
print(f"Loaded {n_total:,} M15 bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")
print(f"In-Sample: 0 to {n_train:,} | Out-of-Sample: {n_train:,} to {n_total:,}")

tri_session = [(3, 7), (11, 16), (17, 24), (0, 1)]

# Pre-compute arrays
close = df["close"].values
high = df["high"].values
low = df["low"].values
open_p = df["open"].values
vol = df["volume"].values
atr14 = compute_atr(df, pip_mult, 14).values

# 20 EMA
ema20 = pd.Series(close).ewm(span=20, adjust=False).mean().values

# Upper and lower wicks
candle_range = (high - low) + 1e-6
upper_wick = high - np.maximum(open_p, close)
lower_wick = np.minimum(open_p, close) - low
u_wick_ratio = upper_wick / candle_range
l_wick_ratio = lower_wick / candle_range

# Recent 5-bar swing extremes for SMC sweep
swing_h5 = pd.Series(high).shift(1).rolling(5).max().values
swing_l5 = pd.Series(low).shift(1).rolling(5).min().values

# Sweeps: high probed above swing_h5 but closed below it with upper wick >= 20%
swept_h5 = (high > swing_h5) & (close < swing_h5) & (u_wick_ratio >= 0.20)
swept_l5 = (low < swing_l5) & (close > swing_l5) & (l_wick_ratio >= 0.20)
recent_bull_sweep = pd.Series(swept_l5).rolling(4).max().fillna(0).astype(bool).values
recent_bear_sweep = pd.Series(swept_h5).rolling(4).max().fillna(0).astype(bool).values

# Prior 3-bar momentum run in pips
run_3b_pips = (close - np.roll(close, 3)) * pip_mult

print("Computing Model 1 and Model 3 signals across full history...")
m1_probs = compute_ml_probabilities(df, SYMBOL, timeframe="M15")
m3_long = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
m3_short = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")

def simulate_with_timing_filter(filter_name: str, **kwargs):
    """
    Simulates XAU/USD bar-by-bar applying a specific Entry Timing Filter
    when M1 and M3 generate a signal.
    """
    long_thresh = float(p.get("long_thresh", 0.65))
    short_thresh = float(p.get("short_thresh", 0.35))
    m3_cutoff = float(p.get("model3_threshold", 0.85))
    max_hold_bars = int(p.get("max_hold_bars", 12))
    tp_mult = float(p.get("tp_atr_mult", 2.95))
    sl_mult = float(p.get("sl_atr_mult", 2.0))
    spread_pips = float(p.get("spread_pips", 1.0))
    
    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry_price = 0.0
    pos_entry_idx = 0
    pos_sl_pips = 0.0
    pos_tp_pips = 0.0
    
    blocked_count = 0
    
    for i in range(50, n_total):
        cur_time = df["time"].iloc[i]
        hour = cur_time.hour
        in_sess = is_in_session(hour, "🌟 XAU/USD Best: Tri-Session Golden Windows (3:00–7:00 AM, 11:00 AM–4:00 PM & 5:00 PM–1:00 AM NY)")
        
        # 1. Manage Active Position (Production Midpoint Lock)
        if in_pos:
            bars_held = i - pos_entry_idx
            c_price = close[i]
            h_price = high[i]
            l_price = low[i]
            
            # Intrabar Hard Bracket check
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
                    "entry_idx": pos_entry_idx, "exit_idx": i, "direction": pos_dir,
                    "pips": pos_tp_pips - spread_pips, "reason": "Take-Profit",
                    "bars_held": bars_held, "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
            elif hit_sl:
                trades.append({
                    "entry_idx": pos_entry_idx, "exit_idx": i, "direction": pos_dir,
                    "pips": -pos_sl_pips - spread_pips, "reason": "Stop-Loss",
                    "bars_held": bars_held, "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
                
            # Production Midpoint Alpha Lock (Bars 6-10 @ >= 50% TP)
            cur_gain = (c_price - pos_entry_price) * pip_mult if pos_dir == 1 else (pos_entry_price - c_price) * pip_mult
            mid_start = max(2, (max_hold_bars // 2) - 2)
            mid_end = min(max_hold_bars - 2, (max_hold_bars // 2) + 2)
            if (mid_start <= bars_held <= mid_end) and (cur_gain >= (pos_tp_pips * 0.50)):
                trades.append({
                    "entry_idx": pos_entry_idx, "exit_idx": i, "direction": pos_dir,
                    "pips": cur_gain - spread_pips, "reason": "Midpoint-Alpha-Exit",
                    "bars_held": bars_held, "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
                
            # Max hold expiry
            if bars_held >= max_hold_bars:
                trades.append({
                    "entry_idx": pos_entry_idx, "exit_idx": i, "direction": pos_dir,
                    "pips": cur_gain - spread_pips, "reason": "Max-Hold-Expiry",
                    "bars_held": bars_held, "is_in_sample": int(pos_entry_idx < n_train)
                })
                in_pos = False
                continue
                
        # 2. Evaluate New Signal Entry with Timing Filters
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
                    # M1 and M3 AGREE! Now apply Timing Evaluation
                    cur_c = close[i]
                    cur_o = open_p[i]
                    cur_atr = atr14[i]
                    cur_ema = ema20[i]
                    
                    dist_ema_atr = abs(cur_c - cur_ema) * pip_mult / (cur_atr + 1e-5)
                    is_bull_candle = (cur_c >= cur_o)
                    is_bear_candle = (cur_c <= cur_o)
                    
                    pass_filter = True
                    
                    # --- FILTERS ---
                    if filter_name == "baseline":
                        pass_filter = True
                        
                    elif filter_name == "anti_chase_stretch":
                        # Max stretch limit away from 20 EMA
                        max_stretch = kwargs.get("max_stretch", 1.5)
                        if dist_ema_atr > max_stretch:
                            pass_filter = False
                            
                    elif filter_name == "anti_chase_prior_run":
                        # Reject if price has already expanded > X ATR in signal direction over last 3 bars
                        max_run_atr = kwargs.get("max_run_atr", 2.0)
                        prior_run = run_3b_pips[i] / (cur_atr + 1e-5)
                        if (sig == 1 and prior_run > max_run_atr) or (sig == -1 and prior_run < -max_run_atr):
                            pass_filter = False
                            
                    elif filter_name == "anti_knife_candle_confirm":
                        # For BUY: Candle must be green (close >= open)
                        # For SELL: Candle must be red (close <= open)
                        if (sig == 1 and not is_bull_candle) or (sig == -1 and not is_bear_candle):
                            pass_filter = False
                            
                    elif filter_name == "anti_knife_smc_sweep":
                        # Require a recent liquidity sweep in the last 4 bars
                        if (sig == 1 and not recent_bull_sweep[i]) or (sig == -1 and not recent_bear_sweep[i]):
                            pass_filter = False
                            
                    elif filter_name == "goldilocks_hybrid":
                        # Stretch <= 1.5 ATR AND candle confirms direction
                        max_stretch = kwargs.get("max_stretch", 1.5)
                        correct_candle = (sig == 1 and is_bull_candle) or (sig == -1 and is_bear_candle)
                        if dist_ema_atr > max_stretch or not correct_candle:
                            pass_filter = False
                            
                    elif filter_name == "goldilocks_comprehensive":
                        # Stretch <= 1.75 ATR AND candle confirms direction AND prior run not exhausted
                        max_stretch = kwargs.get("max_stretch", 1.75)
                        prior_run = run_3b_pips[i] / (cur_atr + 1e-5)
                        correct_candle = (sig == 1 and is_bull_candle) or (sig == -1 and is_bear_candle)
                        run_exhausted = (sig == 1 and prior_run > 2.5) or (sig == -1 and prior_run < -2.5)
                        if dist_ema_atr > max_stretch or not correct_candle or run_exhausted:
                            pass_filter = False

                    if pass_filter:
                        in_pos = True
                        pos_dir = sig
                        pos_entry_price = cur_c
                        pos_entry_idx = i
                        pos_sl_pips = cur_atr * sl_mult
                        pos_tp_pips = cur_atr * tp_mult
                    else:
                        blocked_count += 1
                        
    tdf = pd.DataFrame(trades)
    return tdf, blocked_count

experiments = [
    ("1. Baseline Production (No Timing Filter)", "baseline", {}),
    ("2. Anti-Chase: EMA Stretch <= 2.0 ATR", "anti_chase_stretch", {"max_stretch": 2.0}),
    ("3. Anti-Chase: EMA Stretch <= 1.5 ATR", "anti_chase_stretch", {"max_stretch": 1.5}),
    ("4. Anti-Chase: EMA Stretch <= 1.2 ATR", "anti_chase_stretch", {"max_stretch": 1.2}),
    ("5. Anti-Chase: Prior Run <= 2.0 ATR", "anti_chase_prior_run", {"max_run_atr": 2.0}),
    ("6. Anti-Knife: Candle Direction Confirm", "anti_knife_candle_confirm", {}),
    ("7. Anti-Knife: SMC Liquidity Sweep", "anti_knife_smc_sweep", {}),
    ("8. Goldilocks Hybrid (Stretch<=1.5 + Candle Confirm)", "goldilocks_hybrid", {"max_stretch": 1.5}),
    ("9. Goldilocks Comprehensive (Stretch<=1.75 + Candle + No Run)", "goldilocks_comprehensive", {"max_stretch": 1.75}),
]

summary_rows = []

print("\nRunning timing filter experiment matrix...")
for label, f_name, f_kwargs in experiments:
    tdf, n_blocked = simulate_with_timing_filter(f_name, **f_kwargs)
    
    t_all = len(tdf)
    if t_all == 0:
        continue
    w_all = len(tdf[tdf["pips"] > 0])
    wr_all = (w_all / t_all) * 100.0
    tot_pips = tdf["pips"].sum()
    avg_pip = tot_pips / t_all
    gp = tdf[tdf["pips"] > 0]["pips"].sum()
    gl = abs(tdf[tdf["pips"] <= 0]["pips"].sum())
    pf = (gp / gl) if gl > 0 else 99.0
    sl_rate = (len(tdf[tdf["reason"] == "Stop-Loss"]) / t_all) * 100.0
    
    # OOS
    oos_tdf = tdf[tdf["is_in_sample"] == 0]
    t_oos = len(oos_tdf)
    wr_oos = (len(oos_tdf[oos_tdf["pips"] > 0]) / t_oos * 100.0) if t_oos > 0 else 0.0
    tot_oos_pips = oos_tdf["pips"].sum() if t_oos > 0 else 0.0
    gp_oos = oos_tdf[oos_tdf["pips"] > 0]["pips"].sum() if t_oos > 0 else 0.0
    gl_oos = abs(oos_tdf[oos_tdf["pips"] <= 0]["pips"].sum()) if t_oos > 0 else 0.0
    pf_oos = (gp_oos / gl_oos) if gl_oos > 0 else 99.0
    
    summary_rows.append({
        "Experiment": label,
        "Total Trades": t_all,
        "Blocked Entries": n_blocked,
        "Total WR (%)": wr_all,
        "Total PF": pf,
        "Total Pips": tot_pips,
        "Avg Pip/Tr": avg_pip,
        "SL Hit Rate (%)": sl_rate,
        "OOS Trades": t_oos,
        "OOS WR (%)": wr_oos,
        "OOS PF": pf_oos,
        "OOS Pips": tot_oos_pips
    })
    print(f"Finished: {label:55s} | Trades: {t_all:4d} | WR: {wr_all:5.1f}% | PF: {pf:5.2f} | Net Pips: {tot_pips:10,.1f} | Avg Pip: {avg_pip:5.1f}p")

res_df = pd.DataFrame(summary_rows)
out_csv = Path("research/xauusd_entry_timing/xauusd_timing_filter_results.csv")
res_df.to_csv(out_csv, index=False)
print("\n" + "="*90)
print(f"Results saved to: {out_csv}")
