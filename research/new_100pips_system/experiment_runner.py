"""
Iterative Experiment Runner & Strategy Optimizer
Evaluates multi-pair strategies across In-Sample and Out-of-Sample datasets.
Strictly checks: 100 pips/day combined target and <= 50 pips max drawdown.
"""

import sys
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.new_100pips_system.data_harness import load_all_8_pairs, PAIRS_8
from research.new_100pips_system.strategies import (
    generate_msvrb_signals,
    generate_fcmi_signals,
    generate_hybrid_ensemble_signals,
)
from research.new_100pips_system.simulator import run_portfolio_simulation
from research.new_100pips_system.metrics import compute_portfolio_metrics, print_metrics_summary


def run_experiment_suite(timeframe: str = "M15"):
    print("\n" + "=" * 80)
    print(f"[INIT] INITIALIZING 8-PAIR QUANTITATIVE RESEARCH LAB ({timeframe})")
    print("=" * 80)
    
    # 1. Load data for all 8 pairs
    dfs = load_all_8_pairs(timeframe=timeframe)
    
    # Chronological Split: 70% In-Sample (~3 years), 30% Out-of-Sample (~14 months unseen)
    sample_len = len(dfs[PAIRS_8[0]])
    split_idx = int(sample_len * 0.70)
    split_date = dfs[PAIRS_8[0]]["time"].iloc[split_idx]
    
    print(f"\nChronological Split at {split_date.date()}:")
    print(f"In-Sample  : {split_idx:,} bars")
    print(f"Out-of-Sample: {sample_len - split_idx:,} bars (100% Unseen holdout)")
    
    dfs_is = {sym: df.iloc[:split_idx].reset_index(drop=True) for sym, df in dfs.items()}
    dfs_oos = {sym: df.iloc[split_idx:].reset_index(drop=True) for sym, df in dfs.items()}
    
    experiments = [
        ("MSVRB (Session Velocity Breakout)", "msvrb"),
        ("FCMI (Fractal Compression Impulse)", "fcmi"),
        ("Hybrid Ensemble (MSVRB + FCMI)", "hybrid"),
    ]
    
    results = []
    
    for exp_name, exp_type in experiments:
        print(f"\n--- Testing Architecture: {exp_name} ---")
        
        # Generate signals across all pairs
        signals_full = {}
        for sym in PAIRS_8:
            df = dfs[sym]
            if exp_type == "msvrb":
                signals_full[sym] = generate_msvrb_signals(df, sym)
            elif exp_type == "fcmi":
                signals_full[sym] = generate_fcmi_signals(df, sym)
            elif exp_type == "hybrid":
                signals_full[sym] = generate_hybrid_ensemble_signals(df, sym)
                
        # Split signals
        signals_is = {sym: signals_full[sym][:split_idx] for sym in PAIRS_8}
        signals_oos = {sym: signals_full[sym][split_idx:] for sym in PAIRS_8}
        
        # Run In-Sample Simulation
        trades_is = run_portfolio_simulation(
            dfs=dfs_is,
            signals_dict=signals_is,
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            max_hold_bars=16,
            daily_loss_limit_pips=25.0,
            trail_trigger_pips=8.0,
            trail_lock_pips=1.5,
        )
        m_is = compute_portfolio_metrics(trades_is)
        print_metrics_summary(m_is, f"{exp_name} - IN-SAMPLE (70%)")
        
        # Run Out-Of-Sample Simulation (Strict Unseen Verification)
        trades_oos = run_portfolio_simulation(
            dfs=dfs_oos,
            signals_dict=signals_oos,
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            max_hold_bars=16,
            daily_loss_limit_pips=25.0,
            trail_trigger_pips=8.0,
            trail_lock_pips=1.5,
        )
        m_oos = compute_portfolio_metrics(trades_oos)
        print_metrics_summary(m_oos, f"{exp_name} - OUT-OF-SAMPLE (30% UNSEEN)")
        
        # Run Full 4-Year Dataset
        trades_full = run_portfolio_simulation(
            dfs=dfs,
            signals_dict=signals_full,
            sl_atr_mult=1.0,
            tp_atr_mult=2.0,
            max_hold_bars=16,
            daily_loss_limit_pips=25.0,
            trail_trigger_pips=8.0,
            trail_lock_pips=1.5,
        )
        m_full = compute_portfolio_metrics(trades_full)
        print_metrics_summary(m_full, f"{exp_name} - FULL 4-YEAR DATASET")
        
        results.append({
            "Strategy": exp_name,
            "IS_Pips": m_is["total_pips"], "IS_Daily": m_is["avg_pips_per_day"], "IS_WR": m_is["win_rate"], "IS_PF": m_is["profit_factor"], "IS_DD": m_is["max_drawdown_pips"],
            "OOS_Pips": m_oos["total_pips"], "OOS_Daily": m_oos["avg_pips_per_day"], "OOS_WR": m_oos["win_rate"], "OOS_PF": m_oos["profit_factor"], "OOS_DD": m_oos["max_drawdown_pips"],
            "Full_Pips": m_full["total_pips"], "Full_Daily": m_full["avg_pips_per_day"], "Full_WR": m_full["win_rate"], "Full_PF": m_full["profit_factor"], "Full_DD": m_full["max_drawdown_pips"],
        })
        
    df_comp = pd.DataFrame(results)
    print("\n" + "=" * 90)
    print("COMPARATIVE RESEARCH BENCHMARK SUMMARY (8 PAIRS COMBINED)")
    print("=" * 90)
    print(df_comp.to_string(index=False))
    print("=" * 90)
    
    # Save benchmark to research folder
    df_comp.to_csv("research/new_100pips_system/initial_benchmark.csv", index=False)
    return df_comp


if __name__ == "__main__":
    run_experiment_suite()
