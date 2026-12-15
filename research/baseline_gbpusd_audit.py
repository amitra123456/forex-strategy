"""
Baseline Audit for GBPUSD Current System
Evaluates the current production configuration and models across 6 Months, 1 Year, and Full History.
"""
import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import numpy as np
from data.data_loader import load_candles
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation

SESSION_WINDOWS = {
    "All Sessions (24/5 Global)": [(0, 24)],
    "London + NY Core (07:00 – 21:00 UTC)": [(7, 21)],
    "London Session (07:00 – 16:00 UTC)": [(7, 16)],
    "New York Session (12:00 – 21:00 UTC)": [(12, 21)],
    "London / NY Overlap (12:00 – 16:00 UTC)": [(12, 16)],
    "Asian Session (00:00 – 08:00 UTC)": [(0, 8)]
}

def audit_baseline():
    db = get_pair_parameters("GBPUSD")
    tf = db.get("timeframe", "M15")
    sess_str = db.get("session_window", "All Sessions (24/5 Global)")
    session_allowed = SESSION_WINDOWS.get(sess_str, [(0, 24)])
    
    print(f"=== GBPUSD Production Configuration ===")
    print(f"Engine Mode: {db.get('engine_mode')}")
    print(f"Timeframe: {tf}, Session: {sess_str}")
    print(f"Long Thresh: {db.get('long_thresh')}, Short Thresh: {db.get('short_thresh')}")
    print(f"Model 3 Threshold: {db.get('model3_threshold')}")
    print(f"SL ATR Mult: {db.get('sl_atr_mult')}, TP ATR Mult: {db.get('tp_atr_mult')}")
    print(f"Max Hold Bars: {db.get('max_hold_bars')}, Lot Size: {db.get('lot_size')}")
    print(f"Enable Rolling Alpha: {db.get('enable_rolling_alpha_exit')}, Grace 10m: {db.get('enable_rolling_grace_10m')}")
    print(f"Long Slope Filter: {db.get('long_slope_filter')}")
    
    capital = 100000.0
    
    for r in ["6 Months", "1 Year", "Full History"]:
        try:
            df = load_candles("GBPUSD", timeframe_str=tf, date_range=r)
            if df is None or len(df) == 0:
                print(f"No data for range {r}")
                continue
                
            trades, equity_curve, metrics = run_forex_simulation(
                df=df,
                symbol="GBPUSD",
                target_mode=db.get("target_mode", "Dynamic ATR Multipliers"),
                sl_atr_mult=float(db.get("sl_atr_mult", 2.0)),
                tp_atr_mult=float(db.get("tp_atr_mult", 4.0)),
                sl_pips=float(db.get("sl_pips", 15.0)),
                tp_pips=float(db.get("tp_pips", 30.0)),
                max_hold_bars=int(db.get("max_hold_bars", 16)),
                filter_chop=bool(db.get("filter_chop", False)),
                filter_smc=bool(db.get("filter_smc", False)),
                session_allowed=session_allowed,
                spread_pips=float(db.get("spread_pips", 1.2)),
                lot_size=float(db.get("lot_size", 6.58)),
                capital=capital,
                engine_mode=db.get("engine_mode", "LightGBM ML Conviction"),
                enable_breakeven=False,  # strictly False per directive
                enable_trailing=bool(db.get("enable_trailing", False)),
                trail_dist_pips=float(db.get("trail_dist_pips", 10.0)),
                use_meta_model=bool(db.get("use_meta_model", False)),
                meta_threshold=float(db.get("meta_threshold", 0.0)),
                long_thresh=float(db.get("long_thresh", 0.55)),
                short_thresh=float(db.get("short_thresh", 0.40)),
                use_model3_gate=True,
                model3_threshold=float(db.get("model3_threshold", 0.70)),
                enable_rolling_alpha_exit=bool(db.get("enable_rolling_alpha_exit", True)),
                enable_rolling_grace_10m=bool(db.get("enable_rolling_grace_10m", True)),
                long_slope_mode=db.get("long_slope_filter", "Off"),
                short_slope_mode=db.get("short_slope_filter", "Off"),
                timeframe=tf
            )
            
            pnl = metrics.get("final_equity", capital) - capital
            ret_pct = (pnl / capital) * 100.0
            wr = metrics.get("win_rate_pct", 0.0)
            pf = metrics.get("profit_factor", 0.0)
            total_trades = metrics.get("trades", len(trades))
            max_dd = metrics.get("max_dd_pct", 0.0)
            total_pips = trades["pips"].sum() if not trades.empty else 0.0
            
            print(f"\n--- Range: {r} ({len(df):,} bars, {df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')}) ---")
            print(f"Trades: {total_trades}")
            print(f"Win Rate: {wr:.2f}%")
            print(f"Profit Factor: {pf:.2f}")
            print(f"Total Return: {ret_pct:.2f}% (${pnl:,.2f})")
            print(f"Total Pips: {total_pips:,.1f}")
            print(f"Max Drawdown: {max_dd:.2f}%")
        except Exception as e:
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    audit_baseline()
