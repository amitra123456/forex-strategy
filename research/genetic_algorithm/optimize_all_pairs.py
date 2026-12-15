"""
Multi-Pair Balanced Genetic Algorithm Optimization & Benchmark (ANT_FOREX Research)
Executes evolutionary search for GBPUSD, USDJPY, AUDUSD, EURGBP, and EURUSD (M15),
compares Current DB Baseline vs. Evolved Balanced GA Champion for each pair,
and generates a comprehensive comparative analysis report.
"""

import sys
import os
import json
import time
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from research.genetic_algorithm.run_experiment import run_ga_study

RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "EURGBP"]


def evaluate_1year_performance(symbol: str, params_dict: dict, df_1y: pd.DataFrame) -> dict:
    """Runs a 1-year backtest using the production simulation engine."""
    sim_kwargs = dict(
        df=df_1y,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=float(params_dict.get("sl_atr_mult", 2.0)),
        tp_atr_mult=float(params_dict.get("tp_atr_mult", 3.0)),
        sl_pips=float(params_dict.get("sl_pips", 15.0)),
        tp_pips=float(params_dict.get("tp_pips", 30.0)),
        max_hold_bars=int(params_dict.get("max_hold_bars", 12)),
        filter_chop=bool(params_dict.get("filter_chop", True)),
        filter_smc=bool(params_dict.get("filter_smc", False)),
        spread_pips=float(params_dict.get("spread_pips", 1.0)),
        lot_size=0.20,
        capital=100000.0,
        engine_mode="LightGBM ML Conviction",
        long_thresh=float(params_dict.get("long_thresh", 0.55)),
        short_thresh=float(params_dict.get("short_thresh", 0.45)),
        enable_breakeven=bool(params_dict.get("enable_breakeven", False)),
        breakeven_trigger_pips=float(params_dict.get("breakeven_trigger_pips", 8.0)),
        use_meta_model=True,
        meta_threshold=float(params_dict.get("meta_threshold", 0.25)),
        use_model3_gate=True,
        model3_threshold=float(params_dict.get("model3_threshold", 0.50)),
        timeframe="M15"
    )
    trades, equity, metrics = run_forex_simulation(**sim_kwargs)
    return metrics


def run_all_pairs_optimization(
    pop_size: int = 30,
    generations: int = 20,
    oos_ratio: float = 0.30,
    seed: int = 42
):
    print("\n" + "=" * 90)
    print("🌍 MULTI-PAIR BALANCED GENETIC ALGORITHM SEARCH (EURUSD, GBPUSD, USDJPY, AUDUSD, EURGBP)")
    print("   Evolutionary Parameter Discovery across 5-Pair Currency Matrix | M15 Timeframe")
    print("=" * 90)

    comparison_results = {}

    for symbol in PAIRS:
        print(f"\n{'#' * 80}")
        print(f"🚀 OPTIMIZING PAIR: {symbol} (M15)")
        print(f"{'#' * 80}")

        # Check if results already exist for this pair or run evolutionary search
        res_file = RESULTS_DIR / f"{symbol.lower()}_m15_balanced_ga_experiment.json"
        
        # If it's EURUSD and file exists, load it; otherwise run GA
        if res_file.exists() and symbol == "EURUSD":
            print(f"📁 Loading existing Balanced GA Champion for {symbol} from {res_file.name}")
            with open(res_file, "r") as f:
                ga_data = json.load(f)
        else:
            ga_data = run_ga_study(
                symbol=symbol,
                timeframe="M15",
                pop_size=pop_size,
                generations=generations,
                oos_ratio=oos_ratio,
                mode="balanced",
                seed=seed
            )

        champ_genes = ga_data["champion_genes"]

        # Fetch current DB Baseline parameters
        current_db = get_pair_parameters(symbol)

        # Load 1-Year historical data for production benchmark simulation
        df_1y = load_candles(symbol, timeframe_str="M15", date_range="1 Year")
        if len(df_1y) < 5000:
            df_1y = load_candles(symbol, timeframe_str="M15", date_range="All History").tail(25000).copy()

        print(f"\n📊 Running 1-Year Production Backtest for {symbol} ({len(df_1y):,} candles)...")
        # 1-Year Baseline Simulation
        base_metrics = evaluate_1year_performance(symbol, current_db, df_1y)
        # 1-Year Balanced GA Simulation
        bal_params = current_db.copy()
        bal_params.update(champ_genes)
        bal_metrics = evaluate_1year_performance(symbol, bal_params, df_1y)

        comparison_results[symbol] = {
            "current_params": {
                "sl_atr_mult": float(current_db.get("sl_atr_mult", 2.0)),
                "tp_atr_mult": float(current_db.get("tp_atr_mult", 3.0)),
                "max_hold_bars": int(current_db.get("max_hold_bars", 12)),
                "long_thresh": float(current_db.get("long_thresh", 0.55)),
                "short_thresh": float(current_db.get("short_thresh", 0.45)),
                "meta_threshold": float(current_db.get("meta_threshold", 0.25)),
                "model3_threshold": float(current_db.get("model3_threshold", 0.50)),
                "enable_breakeven": bool(current_db.get("enable_breakeven", False)),
                "breakeven_trigger_pips": float(current_db.get("breakeven_trigger_pips", 8.0))
            },
            "balanced_ga_params": champ_genes,
            "1y_baseline_performance": {
                "trades": base_metrics.get("trades", 0),
                "win_rate_pct": base_metrics.get("win_rate_pct", 0.0),
                "profit_factor": base_metrics.get("profit_factor", 0.0),
                "total_pips": base_metrics.get("total_pips", 0.0),
                "max_dd_pct": base_metrics.get("max_drawdown_pct", 0.0)
            },
            "1y_balanced_ga_performance": {
                "trades": bal_metrics.get("trades", 0),
                "win_rate_pct": bal_metrics.get("win_rate_pct", 0.0),
                "profit_factor": bal_metrics.get("profit_factor", 0.0),
                "total_pips": bal_metrics.get("total_pips", 0.0),
                "max_dd_pct": bal_metrics.get("max_drawdown_pct", 0.0)
            },
            "oos_metrics": ga_data.get("out_of_sample_metrics", {})
        }

    # Save master benchmark report
    master_file = RESULTS_DIR / "multi_pair_balanced_ga_benchmark.json"
    with open(master_file, "w") as f:
        json.dump(comparison_results, f, indent=2, default=str)
    print(f"\n💾 Saved master multi-pair benchmark to: {master_file.relative_to(PROJECT_ROOT)}")

    # Print complete formatted tables
    print("\n" + "=" * 115)
    print("📋 MULTI-PAIR 1-YEAR PERFORMANCE BENCHMARK (CURRENT BASELINE vs. BALANCED GA CHAMPION)")
    print("=" * 115)
    header = (
        f"{'Pair':<8} | "
        f"{'Base Tr':<8} {'Base WR':<9} {'Base PF':<8} {'Base Pips':<11} | "
        f"{'GA Tr':<7} {'GA WR':<9} {'GA PF':<8} {'GA Pips':<11} | "
        f"{'Delta Pips':<11} {'Status'}"
    )
    print(header)
    print("-" * 115)

    tot_b_tr, tot_b_pips = 0, 0.0
    tot_g_tr, tot_g_pips = 0, 0.0

    for sym, res in comparison_results.items():
        bp = res["1y_baseline_performance"]
        gp = res["1y_balanced_ga_performance"]
        tot_b_tr += bp["trades"]
        tot_b_pips += bp["total_pips"]
        tot_g_tr += gp["trades"]
        tot_g_pips += gp["total_pips"]
        d_pips = gp["total_pips"] - bp["total_pips"]
        status = "GA Superior" if d_pips >= 0 or gp["win_rate_pct"] >= bp["win_rate_pct"] + 5.0 else "Base Competitive"

        row = (
            f"{sym:<8} | "
            f"{bp['trades']:<8d} {bp['win_rate_pct']:6.1f}%   {bp['profit_factor']:6.2f}  {bp['total_pips']:+8.1f}p    | "
            f"{gp['trades']:<7d} {gp['win_rate_pct']:6.1f}%   {gp['profit_factor']:6.2f}  {gp['total_pips']:+8.1f}p    | "
            f"{d_pips:+9.1f}p   {status}"
        )
        print(row)

    print("=" * 115)
    print(f"{'PORTFOLIO':<8} | {tot_b_tr:<8d} {tot_b_pips:+8.1f}p              | {tot_g_tr:<7d} {tot_g_pips:+8.1f}p              | {tot_g_pips - tot_b_pips:+9.1f}p")
    print("=" * 115 + "\n")

    return comparison_results


if __name__ == "__main__":
    run_all_pairs_optimization()
