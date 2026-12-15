"""
Phase 1: Extract Detailed Bar-by-Bar Trajectories of All XAU/USD Historical Trades
Captures live trade state (unrealized PnL, profit bleed, M1/M3 trajectory, volume, candle wicks)
and future 1-bar, 2-bar, 3-bar, 5-bar outcomes to create the training dataset for the Exit Model.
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
    run_forex_simulation,
    compute_ml_probabilities,
    compute_model3_probabilities
)

print("="*80)
print("EXTRACTING XAU/USD TRADE TRAJECTORIES FOR EXIT MODEL RESEARCH")
print("="*80)

SYMBOL = "XAUUSD"
p = get_pair_parameters(SYMBOL)
pip_mult = get_pip_multiplier(SYMBOL)

# 1. Load full M15 history
df = load_candles(SYMBOL, "M15", date_range="All History")
n_total = len(df)
n_train = int(n_total * 0.8)
print(f"Loaded {n_total:,} M15 bars from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

tri_session = [(3, 7), (11, 16), (17, 24), (0, 1)]

kw = {
    "symbol": SYMBOL,
    "lot_size": 1.0,
    "capital": 10000.0,
    "spread_pips": float(p.get("spread_pips", 1.0)),
    "target_mode": p.get("target_mode", "Dynamic ATR Multipliers"),
    "tp_atr_mult": float(p.get("tp_atr_mult", 2.95)),
    "sl_atr_mult": float(p.get("sl_atr_mult", 2.0)),
    "sl_buffer_pips": float(p.get("sl_buffer_pips", 0.0)),
    "max_hold_bars": int(p.get("max_hold_bars", 12)),
    "long_thresh": float(p.get("long_thresh", 0.65)),
    "short_thresh": float(p.get("short_thresh", 0.35)),
    "enable_midpoint_check": False,  # Turn OFF midpoint exit to see pure full natural trade lifecycles!
    "enable_breakeven": False,
    "filter_chop": False,
    "filter_smc": False,
    "use_meta_model": False,
    "use_model3_gate": True,
    "model3_threshold": float(p.get("model3_threshold", 0.85)),
    "block_rollover": True,
    "session_allowed": tri_session,
    "timeframe": "M15"
}

# 2. Compute probabilities
print("Computing M1 and M3 probabilities across all bars...")
m1_probs = compute_ml_probabilities(df, SYMBOL, timeframe="M15")
m3_long = compute_model3_probabilities(df, SYMBOL, direction=1, timeframe="M15")
m3_short = compute_model3_probabilities(df, SYMBOL, direction=-1, timeframe="M15")

# Technical indicators for volume & wicks
close = df["close"].values
high = df["high"].values
low = df["low"].values
open_p = df["open"].values
vol = df["volume"].values
atr14 = compute_atr(df, pip_mult, 14).values

# 20-bar moving average volume
vol_series = pd.Series(vol)
vol_ma20 = (vol_series / (vol_series.rolling(20).mean() + 1e-5)).fillna(1.0).values
candle_range = (high - low) + 1e-6
body_size = np.abs(close - open_p)
candle_body_ratio = (body_size / candle_range)
upper_wick_ratio = (high - np.maximum(open_p, close)) / candle_range
lower_wick_ratio = (np.minimum(open_p, close) - low) / candle_range

# Run baseline simulation to obtain trade timestamps and entries
trades_df, _, metrics = run_forex_simulation(
    df,
    m3_probs_long=m3_long,
    m3_probs_short=m3_short,
    **kw
)

print(f"Total baseline natural trades extracted: {len(trades_df)}")

# Fast O(1) time-to-index lookup
df_times = df["time"].dt.tz_localize(None) if hasattr(df["time"].dt, "tz_localize") and df["time"].dt.tz is not None else df["time"]
time_to_idx = {t: i for i, t in enumerate(df_times)}

# 3. Build Bar-by-Bar Trajectory Dataset
trajectory_rows = []

for trade_idx, tr in trades_df.iterrows():
    entry_time = pd.to_datetime(tr["entry_time"]).tz_localize(None) if pd.to_datetime(tr["entry_time"]).tzinfo else pd.to_datetime(tr["entry_time"])
    exit_time = pd.to_datetime(tr["exit_time"]).tz_localize(None) if pd.to_datetime(tr["exit_time"]).tzinfo else pd.to_datetime(tr["exit_time"])
    entry_price = float(tr["entry_price"])
    trade_dir = 1 if str(tr["direction"]).upper() in ["1", "BUY"] else -1
    sl_pips = float(tr["sl_pips"])
    tp_pips = float(tr["tp_pips"])
    final_pips = float(tr["pips"])
    final_reason = str(tr["reason"])
    
    # Locate bar indices in df via O(1) map
    entry_idx = time_to_idx.get(entry_time)
    exit_idx = time_to_idx.get(exit_time)
    if entry_idx is None or exit_idx is None or exit_idx <= entry_idx:
        continue
        
    m1_entry = float(m1_probs[entry_idx])
    m3_entry = float(m3_long[entry_idx]) if trade_dir == 1 else float(m3_short[entry_idx])
    atr_entry = float(atr14[entry_idx])
    
    mfe_so_far = 0.0
    
    # Iterate through each bar the trade was open
    for step, bar_i in enumerate(range(entry_idx + 1, exit_idx + 1)):
        c_price = close[bar_i]
        h_price = high[bar_i]
        l_price = low[bar_i]
        
        # Current bar gain at close
        cur_gain_pips = (c_price - entry_price) * pip_mult if trade_dir == 1 else (entry_price - c_price) * pip_mult
        # Best price reached during this bar
        bar_best_pips = (h_price - entry_price) * pip_mult if trade_dir == 1 else (entry_price - l_price) * pip_mult
        mfe_so_far = max(mfe_so_far, bar_best_pips, cur_gain_pips)
        profit_bleed = mfe_so_far - cur_gain_pips
        
        # M1 and M3 live state
        m1_now = float(m1_probs[bar_i])
        m3_now = float(m3_long[bar_i]) if trade_dir == 1 else float(m3_short[bar_i])
        m1_delta = (m1_now - m1_entry) if trade_dir == 1 else (m1_entry - m1_now)
        m3_delta = m3_now - m3_entry
        
        # Volume metrics
        v_ratio = float(vol_ma20[bar_i])
        c_body = float(candle_body_ratio[bar_i])
        u_wick = float(upper_wick_ratio[bar_i])
        l_wick = float(lower_wick_ratio[bar_i])
        reversal_wick = u_wick if trade_dir == 1 else l_wick  # Wick resisting the trade
        
        # Future outcome over next 1, 2, 3 bars
        # How much more upside is left vs how much drawdown lies ahead?
        lookahead = min(4, len(df) - bar_i - 1)
        future_gains = []
        future_drawdowns = []
        for f in range(1, lookahead + 1):
            future_c = close[bar_i + f]
            future_h = high[bar_i + f]
            future_l = low[bar_i + f]
            f_best = (future_h - entry_price) * pip_mult if trade_dir == 1 else (entry_price - future_l) * pip_mult
            f_worst = (future_l - entry_price) * pip_mult if trade_dir == 1 else (entry_price - future_h) * pip_mult
            future_gains.append(f_best - cur_gain_pips)
            future_drawdowns.append(cur_gain_pips - f_worst)
            
        max_future_gain = max(future_gains) if future_gains else 0.0
        max_future_dd = max(future_drawdowns) if future_drawdowns else 0.0
        
        # Target Label: Should we exit at THIS bar?
        # Exit = 1 if:
        # 1. We are already in positive profit (cur_gain_pips > 10 pips)
        # AND
        # 2. Future upside is small (< 10 pips) while future drawdown is large (> 25 pips or wipes out gain)
        # OR
        # 3. Final trade ended in loss/scratch and cur_gain_pips > 0 (could have exited in profit!)
        is_optimal_exit = 0
        if cur_gain_pips >= 15.0 and max_future_dd > (max_future_gain * 1.5) and max_future_dd > 20.0:
            is_optimal_exit = 1
        elif cur_gain_pips >= 25.0 and profit_bleed > 15.0:
            is_optimal_exit = 1
        elif final_pips <= 0 and cur_gain_pips >= 12.0:
            is_optimal_exit = 1
            
        trajectory_rows.append({
            "trade_id": trade_idx,
            "bar_offset": step + 1,
            "time": df["time"].iloc[bar_i],
            "is_in_sample": int(bar_i < n_train),
            "trade_dir": trade_dir,
            "cur_gain_pips": cur_gain_pips,
            "cur_r_multiple": cur_gain_pips / (sl_pips + 1e-5),
            "pct_of_tp": cur_gain_pips / (tp_pips + 1e-5),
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
            "atr_current": float(atr14[bar_i]),
            "atr_ratio": float(atr14[bar_i]) / (atr_entry + 1e-5),
            "max_future_gain_3b": max_future_gain,
            "max_future_dd_3b": max_future_dd,
            "final_pips": final_pips,
            "is_optimal_exit": is_optimal_exit
        })

traj_df = pd.DataFrame(trajectory_rows)
out_path = Path("research/xauusd_exit_model/xauusd_trajectories.parquet")
traj_df.to_parquet(out_path, index=False)

print(f"\nExtracted {len(traj_df):,} bar-by-bar decision instances across {len(trades_df)} XAU/USD trades.")
print(f"Optimal exit triggers labeled: {traj_df['is_optimal_exit'].sum():,} ({traj_df['is_optimal_exit'].mean()*100:.1f}%)")
print(f"In-Sample instances: {len(traj_df[traj_df['is_in_sample'] == 1]):,}")
print(f"Out-of-Sample instances: {len(traj_df[traj_df['is_in_sample'] == 0]):,}")
print(f"Dataset successfully saved to: {out_path}")
