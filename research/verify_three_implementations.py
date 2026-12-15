import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from analysis.simulation_engine import run_forex_simulation
from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities
from config.sessions import get_pair_session_options, get_pair_default_session, MASTER_SESSION_WINDOWS

symbol = "EURUSD"
print("=" * 85)
print("🔬 VERIFICATION OF 3 RESEARCH ENHANCEMENTS ON EUR/USD OOS DATA")
print("=" * 85)

# 1. Load Data
df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)

# 2. Compute Probabilities
print("Generating 100% causal probabilities...")
p1 = compute_research_m1_probabilities(df, symbol, "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

# Check Session Mapping for EUR/USD
pair_best_sess = get_pair_default_session(symbol)
eurusd_golden_tuples = MASTER_SESSION_WINDOWS.get(pair_best_sess, [(3, 7), (11, 16)])
print(f"Default EUR/USD Session Window: {pair_best_sess}")
print(f"Active Session Tuples (NY Wall Clock): {eurusd_golden_tuples}")

# Test 1: Baseline (Old: 24/5 sessions, no macro armor, old M3 cutoff=0.65)
trades_b, _, m_b = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=False,
    enable_macro_news_armor=False,
    capital=10000.0, lot_size=0.20
)

# Test 2: With New M3 Retrained Model (M3 >= 0.65) + 24/5
trades_m3, _, m_m3 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=False,
    enable_macro_news_armor=False,
    capital=10000.0, lot_size=0.20
)

# Test 3: Retrained M3 + Deactivated Asian Open (EUR/USD Golden Windows: 3-7 AM & 11 AM-4 PM NY)
trades_sess, _, m_sess = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=eurusd_golden_tuples, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=False,
    capital=10000.0, lot_size=0.20
)

# Test 4: All Three Active (Retrained M3 + Deactivated Asian Open + Macro News Armor)
trades_all, _, m_all = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=eurusd_golden_tuples, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

# Test 5: Optimal Institutional Calibration (M3 Gate >= 0.70 + All Three)
trades_opt, _, m_opt = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=eurusd_golden_tuples, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.70, use_model3_gate=True,
    enable_rolling_alpha_exit=True,
    block_rollover=True,
    enable_macro_news_armor=True,
    capital=10000.0, lot_size=0.20
)

records = [
    {
        "Configuration": "1. Prior Baseline (M1=0.55/0.45, M3=0.65)",
        "Trades": len(trades_b),
        "Win Rate (%)": m_b.get("win_rate_pct"),
        "Profit Factor": m_b.get("profit_factor"),
        "Net Pips": m_b.get("total_pips"),
        "Net Return (%)": m_b.get("net_return_pct"),
        "Max DD (%)": m_b.get("max_dd_pct")
    },
    {
        "Configuration": "2. + Enhanced M3 Gate (vol_ratio & exhaustion)",
        "Trades": len(trades_m3),
        "Win Rate (%)": m_m3.get("win_rate_pct"),
        "Profit Factor": m_m3.get("profit_factor"),
        "Net Pips": m_m3.get("total_pips"),
        "Net Return (%)": m_m3.get("net_return_pct"),
        "Max DD (%)": m_m3.get("max_dd_pct")
    },
    {
        "Configuration": "3. + Deactivate Asian Open (Golden Windows)",
        "Trades": len(trades_sess),
        "Win Rate (%)": m_sess.get("win_rate_pct"),
        "Profit Factor": m_sess.get("profit_factor"),
        "Net Pips": m_sess.get("total_pips"),
        "Net Return (%)": m_sess.get("net_return_pct"),
        "Max DD (%)": m_sess.get("max_dd_pct")
    },
    {
        "Configuration": "4. All Three Implemented (M3 + No Asian + Macro Armor)",
        "Trades": len(trades_all),
        "Win Rate (%)": m_all.get("win_rate_pct"),
        "Profit Factor": m_all.get("profit_factor"),
        "Net Pips": m_all.get("total_pips"),
        "Net Return (%)": m_all.get("net_return_pct"),
        "Max DD (%)": m_all.get("max_dd_pct")
    },
    {
        "Configuration": "5. Optimal Institutional (M3 >= 0.70 + All Three)",
        "Trades": len(trades_opt),
        "Win Rate (%)": m_opt.get("win_rate_pct"),
        "Profit Factor": m_opt.get("profit_factor"),
        "Net Pips": m_opt.get("total_pips"),
        "Net Return (%)": m_opt.get("net_return_pct"),
        "Max DD (%)": m_opt.get("max_dd_pct")
    }
]

comp_df = pd.DataFrame(records)
print("\n" + "=" * 105)
print("FINAL RESULTS: PROGRESSION ACROSS ALL 3 RESEARCH IMPLEMENTATIONS")
print("=" * 105)
print(comp_df.to_string(index=False))
