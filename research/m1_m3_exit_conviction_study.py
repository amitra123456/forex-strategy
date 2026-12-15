"""
USD/JPY Research Study: Real-Time ML Conviction Exit Blends (M1 / M3)
Compares baseline (100% M1) against 70/30, 60/40, 50/50, 40/60, and 30/70 M1/M3 exit blends.
Executes simulations across parallel background threads.
"""

import sys
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import pandas as pd
import numpy as np

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import (
    run_forex_simulation,
    compute_ml_probabilities,
    compute_model3_probabilities
)

def run_single_simulation(args):
    """Worker task executed in parallel thread pool."""
    (name, m1_w, m3_w, common_params, m3_long, m3_short) = args
    t_start = time.time()
    
    trades, eq, m = run_forex_simulation(
        **common_params,
        m1_exit_weight=m1_w,
        m3_exit_weight=m3_w,
        m3_probs_long=m3_long,
        m3_probs_short=m3_short
    )
    elapsed = time.time() - t_start

    # Midpoint exit analytics
    if isinstance(trades, pd.DataFrame) and len(trades) > 0:
        midpoint_trades = trades[trades["reason"] == "Midpoint-Alpha-Exit"]
        mid_count = len(midpoint_trades)
        mid_wins = len(midpoint_trades[midpoint_trades["pnl"] > 0])
        mid_wr = (mid_wins / mid_count * 100.0) if mid_count > 0 else 0.0
        avg_bars = float(trades["bars_held"].mean())
    else:
        mid_count = 0
        mid_wr = 0.0
        avg_bars = 0.0
    
    net_pnl = m["final_equity"] - common_params["capital"]
    
    return {
        "name": name,
        "m1_weight": m1_w,
        "m3_weight": m3_w,
        "trades": len(trades),
        "win_rate": m.get("win_rate_pct", 0.0),
        "net_pnl": net_pnl,
        "total_pips": m.get("total_pips", 0.0),
        "profit_factor": m.get("profit_factor", 0.0),
        "max_dd_pct": m.get("max_dd_pct", 0.0),
        "sharpe": m.get("sharpe", 0.0),
        "mid_exits": mid_count,
        "mid_win_rate": mid_wr,
        "avg_bars": avg_bars,
        "elapsed": elapsed
    }


def execute_study(date_range: str = "6 Months"):
    print(f"\n{'='*80}")
    print(f"🔬 RUNNING USD/JPY M1/M3 EXIT CONVICTION RESEARCH STUDY ({date_range})")
    print(f"{'='*80}")

    db = get_pair_parameters("USDJPY")
    tf = db.get("timeframe", "M15")
    df = load_candles("USDJPY", timeframe_str=tf, date_range=date_range)
    print(f"Candles loaded: {len(df):,} ({tf}) from {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

    # Precalculate M3 probabilities once so all parallel threads share memory
    print("Precomputing Model 1 and Model 3 probabilities...")
    t0 = time.time()
    m3_long = compute_model3_probabilities(df, "USDJPY", direction=1, timeframe=tf)
    m3_short = compute_model3_probabilities(df, "USDJPY", direction=-1, timeframe=tf)
    print(f"Precomputation complete in {time.time()-t0:.2f}s")

    base_capital = 100000.0
    session_allowed = [(3, 7), (11, 16), (17, 24), (0, 1)] # NY Tri-session Golden Windows

    common_params = dict(
        df=df,
        symbol="USDJPY",
        target_mode=db.get("target_mode", "Dynamic ATR Multipliers"),
        sl_atr_mult=float(db.get("sl_atr_mult", 1.9)),
        tp_atr_mult=float(db.get("tp_atr_mult", 3.0)),
        sl_pips=float(db.get("sl_pips", 15.6)),
        tp_pips=float(db.get("tp_pips", 24.6)),
        max_hold_bars=int(db.get("max_hold_bars", 18)),
        filter_chop=bool(db.get("filter_chop", False)),
        filter_smc=bool(db.get("filter_smc", False)),
        session_allowed=session_allowed,
        spread_pips=float(db.get("spread_pips", 1.2)),
        lot_size=float(db.get("lot_size", 10.08)),
        capital=base_capital,
        engine_mode=db.get("engine_mode", "LightGBM ML Conviction"),
        enable_breakeven=bool(db.get("enable_breakeven", False)),
        breakeven_trigger_pips=float(db.get("breakeven_trigger_pips", 10.1)),
        enable_trailing=bool(db.get("enable_trailing", False)),
        trail_dist_pips=float(db.get("trail_dist_pips", 15.6)),
        use_meta_model=bool(db.get("use_meta_model", False)),
        meta_threshold=float(db.get("meta_threshold", 0.0)),
        use_model3_gate=bool(db.get("use_model3", True)),
        model3_threshold=float(db.get("model3_threshold", 0.74)),
        long_thresh=float(db.get("long_thresh", 0.63)),
        short_thresh=float(db.get("short_thresh", 0.40)),
        timeframe=tf,
        enable_midpoint_check=True,
        midpoint_tp_pct=float(db.get("midpoint_tp_pct", 0.50))
    )

    weight_configs = [
        ("Original (100% M1 / 0% M3)", 1.00, 0.00),
        ("70% M1 / 30% M3",           0.70, 0.30),
        ("60% M1 / 40% M3",           0.60, 0.40),
        ("50% M1 / 50% M3",           0.50, 0.50),
        ("40% M1 / 60% M3",           0.40, 0.60),
        ("30% M1 / 70% M3",           0.30, 0.70),
        ("Reference (0% M1 / 100% M3)", 0.00, 1.00),
    ]

    print(f"\nLaunching {len(weight_configs)} simulations in parallel background worker threads...")
    tasks = []
    for name, m1_w, m3_w in weight_configs:
        tasks.append((name, m1_w, m3_w, common_params, m3_long, m3_short))

    results = []
    t_parallel = time.time()
    with ThreadPoolExecutor(max_workers=min(len(weight_configs), 8)) as executor:
        future_map = {executor.submit(run_single_simulation, t): t[0] for t in tasks}
        for future in as_completed(future_map):
            cfg_name = future_map[future]
            try:
                res = future.result()
                results.append(res)
                print(f"  [DONE] {cfg_name} in {res['elapsed']:.2f}s | Net PnL: ${res['net_pnl']:+,.2f} | WR: {res['win_rate']:.1f}%")
            except Exception as e:
                print(f"  [ERROR] {cfg_name} failed: {e}")

    total_parallel_time = time.time() - t_parallel
    print(f"All parallel runs completed in {total_parallel_time:.2f}s.")

    # Sort results matching original order
    order_dict = {cfg[0]: i for i, cfg in enumerate(weight_configs)}
    results.sort(key=lambda r: order_dict.get(r["name"], 99))

    baseline_pnl = results[0]["net_pnl"]
    baseline_wr = results[0]["win_rate"]

    # Print summary table
    print("\n" + "="*125)
    print(f"{'Configuration':<30} | {'Trades':<6} | {'Win Rate':<8} | {'Net PnL ($)':<14} | {'Pips':<9} | {'PF':<5} | {'Max DD%':<7} | {'Sharpe':<6} | {'Mid Exits':<9} | {'Mid WR%':<7} | {'Avg Bars':<8}")
    print("="*125)
    for r in results:
        delta_pnl = r["net_pnl"] - baseline_pnl
        pnl_str = f"${r['net_pnl']:+,.2f}"
        print(f"{r['name']:<30} | {r['trades']:<6d} | {r['win_rate']:<7.1f}% | {pnl_str:<14} | {r['total_pips']:<+9.1f} | {r['profit_factor']:<5.2f} | {r['max_dd_pct']:<6.2f}% | {r['sharpe']:<6.2f} | {r['mid_exits']:<9d} | {r['mid_win_rate']:<6.1f}% | {r['avg_bars']:<8.1f}")
    print("="*125)

    return results

if __name__ == "__main__":
    r_6m = execute_study("6 Months")
    r_1y = execute_study("1 Year")
