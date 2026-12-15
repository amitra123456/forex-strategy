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
from research.causal_feature_pipeline import extract_causal_m1_features

df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
symbol = "EURUSD"

p1 = compute_research_m1_probabilities(df, symbol, "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, symbol, "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

feat_df = extract_causal_m1_features(df, symbol)
hours = pd.to_datetime(df["time"]).dt.hour

# Baseline Simulation
t_base, _, m_base = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True, capital=10000.0, lot_size=0.20
)

# Counterfactual 1: Filter out Asian Open (Hours 21-23)
p1_no_asian = p1.copy()
p1_no_asian[hours.isin([21, 22, 23])] = 0.50
t_c1, _, m_c1 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1_no_asian,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True, capital=10000.0, lot_size=0.20
)

# Counterfactual 2: Filter Asian Open (21-23) AND Toxic Hours (11 and 14)
p1_clean_hours = p1.copy()
p1_clean_hours[hours.isin([11, 14, 21, 22, 23])] = 0.50
t_c2, _, m_c2 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1_clean_hours,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True, capital=10000.0, lot_size=0.20
)

# Counterfactual 3: Counterfactual 2 + Volatility Ratio Spike Filter (vol_ratio <= 1.35)
p1_anti_spike = p1_clean_hours.copy()
p1_anti_spike[feat_df["vol_ratio"] > 1.35] = 0.50
t_c3, _, m_c3 = run_forex_simulation(
    df=df, symbol=symbol, target_mode="Dynamic ATR Multipliers",
    sl_atr_mult=2.3, sl_buffer_pips=1.5, tp_atr_mult=2.6,
    sl_pips=14.3, tp_pips=14.5, max_hold_bars=16,
    enable_breakeven=False, spread_pips=0.8,
    engine_mode="LightGBM ML Conviction", long_thresh=0.55, short_thresh=0.45,
    session_allowed=None, ml_probs_custom=p1_anti_spike,
    m3_probs_long=p3_l, m3_probs_short=p3_s,
    model3_threshold=0.65, use_model3_gate=True,
    enable_rolling_alpha_exit=True, capital=10000.0, lot_size=0.20
)

results = [
    {
        "Configuration": "Baseline (M1=0.55/0.45, M3=0.65)",
        "Trades": len(t_base),
        "Win Rate (%)": m_base.get("win_rate_pct"),
        "Profit Factor": m_base.get("profit_factor"),
        "Net Pips": m_base.get("total_pips"),
        "Max DD (%)": m_base.get("max_dd_pct")
    },
    {
        "Configuration": "+ Eliminate Asian Open (21-23 UTC)",
        "Trades": len(t_c1),
        "Win Rate (%)": m_c1.get("win_rate_pct"),
        "Profit Factor": m_c1.get("profit_factor"),
        "Net Pips": m_c1.get("total_pips"),
        "Max DD (%)": m_c1.get("max_dd_pct")
    },
    {
        "Configuration": "+ Eliminate Toxic Hours (11, 14, 21-23 UTC)",
        "Trades": len(t_c2),
        "Win Rate (%)": m_c2.get("win_rate_pct"),
        "Profit Factor": m_c2.get("profit_factor"),
        "Net Pips": m_c2.get("total_pips"),
        "Max DD (%)": m_c2.get("max_dd_pct")
    },
    {
        "Configuration": "+ Anti-Spike Filter (vol_ratio <= 1.35)",
        "Trades": len(t_c3),
        "Win Rate (%)": m_c3.get("win_rate_pct"),
        "Profit Factor": m_c3.get("profit_factor"),
        "Net Pips": m_c3.get("total_pips"),
        "Max DD (%)": m_c3.get("max_dd_pct")
    }
]

res_df = pd.DataFrame(results)
print("\n" + "=" * 95)
print("COUNTERFACTUAL EXPERIMENTS: IMPACT OF ELIMINATING AUTOPSY LOSS MECHANISMS")
print("=" * 95)
print(res_df.to_string(index=False))
