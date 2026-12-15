import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from analysis.simulation_engine import run_forex_simulation
from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities
from research.causal_feature_pipeline import extract_causal_m1_features
from config.sessions import get_pair_default_session, MASTER_SESSION_WINDOWS

symbol = "EURUSD"
print("=" * 85)
print("🔬 TESTING 3 TARGETED CURES FOR EUR/USD RESEARCH")
print("=" * 85)

df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
df["time"] = pd.to_datetime(df["time"], utc=True)
pip_mult = 10000.0

p1 = compute_research_m1_probabilities(df, symbol, "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

feat_m1 = extract_causal_m1_features(df, symbol)
times_dt = df["time"]
times_ny = times_dt.dt.tz_convert("America/New_York")
hours_ny = times_ny.dt.hour.values
minutes_ny = times_ny.dt.minute.values
hours_utc = times_dt.dt.hour.values
minutes_utc = times_dt.dt.minute.values

# Baseline Current Setting
t_base, _, m_base = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Cure 1: Cap Max TP at 22 pips (and 20 pips)
# In run_forex_simulation, we can simulate capping TP by modifying the simulation or checking how it affects outcomes
# Let's test different tp_atr_mult or tp ceiling
# For a cleaner test, let's see what happens with tp_atr_mult = 2.0 (which naturally caps TP at ~20 pips)
t_tp2, _, m_tp2 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.0,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Cure 2: London 4 PM Fix Filter (Block 15:45 to 16:15 UTC / 11:45 to 12:15 NY)
fix_mask = (hours_utc == 15) & (minutes_utc >= 45) | (hours_utc == 16) & (minutes_utc <= 15)
p1_no_fix = p1.copy()
p1_no_fix[fix_mask] = 0.50

t_fix, _, m_fix = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1_no_fix,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Cure 3: Overextended Asian Range Filter (asian_range_vs_atr <= 3.5)
asian_blown_mask = feat_m1["asian_range_vs_atr"] > 3.50
p1_no_blown_asian = p1.copy()
p1_no_blown_asian[asian_blown_mask] = 0.50

t_asian, _, m_asian = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1_no_blown_asian,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Cure 4: Long Macro Armor (Block BUY when bund_ret_1d <= 0 and upper_wick > 0.20)
long_trap_mask = (p1 >= 0.55) & (feat_m1["bund_ret_1d"] <= 0.0) & (feat_m1["upper_wick_ratio"] > 0.20)
p1_no_long_trap = p1.copy()
p1_no_long_trap[long_trap_mask] = 0.50

t_long, _, m_long = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1_no_long_trap,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Combined All Cures
p1_combined = p1.copy()
p1_combined[fix_mask] = 0.50
p1_combined[asian_blown_mask] = 0.50
p1_combined[long_trap_mask] = 0.50

t_comb, _, m_comb = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1_combined,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Combined with M3 >= 0.72
t_comb72, _, m_comb72 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=[(11, 16)], ml_probs_custom=p1_combined,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.72, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

results = [
    {"Name": "Baseline Current Setting (M1=0.55, M3=0.70)", "Trades": len(t_base), "Win Rate (%)": m_base.get("win_rate_pct"), "Profit Factor": m_base.get("profit_factor"), "Net Pips": m_base.get("total_pips"), "Max DD (%)": m_base.get("max_dd_pct")},
    {"Name": "Cure 1: London 4 PM Fix Filter (15:45-16:15 UTC)", "Trades": len(t_fix), "Win Rate (%)": m_fix.get("win_rate_pct"), "Profit Factor": m_fix.get("profit_factor"), "Net Pips": m_fix.get("total_pips"), "Max DD (%)": m_fix.get("max_dd_pct")},
    {"Name": "Cure 2: Overextended Asian Range (<= 3.5x ATR)", "Trades": len(t_asian), "Win Rate (%)": m_asian.get("win_rate_pct"), "Profit Factor": m_asian.get("profit_factor"), "Net Pips": m_asian.get("total_pips"), "Max DD (%)": m_asian.get("max_dd_pct")},
    {"Name": "Cure 3: Long Macro Wick Armor", "Trades": len(t_long), "Win Rate (%)": m_long.get("win_rate_pct"), "Profit Factor": m_long.get("profit_factor"), "Net Pips": m_long.get("total_pips"), "Max DD (%)": m_long.get("max_dd_pct")},
    {"Name": "Combined All Cures (M3 >= 0.70)", "Trades": len(t_comb), "Win Rate (%)": m_comb.get("win_rate_pct"), "Profit Factor": m_comb.get("profit_factor"), "Net Pips": m_comb.get("total_pips"), "Max DD (%)": m_comb.get("max_dd_pct")},
    {"Name": "Combined All Cures (M3 >= 0.72)", "Trades": len(t_comb72), "Win Rate (%)": m_comb72.get("win_rate_pct"), "Profit Factor": m_comb72.get("profit_factor"), "Net Pips": m_comb72.get("total_pips"), "Max DD (%)": m_comb72.get("max_dd_pct")},
]

print(pd.DataFrame(results).to_string(index=False))
