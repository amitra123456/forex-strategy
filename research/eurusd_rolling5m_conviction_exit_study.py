"""
Forensic Research: 5-Minute Rolling M1 Conviction Exit vs. Midpoint Alpha for EUR/USD
ANT_FOREX Quantitative Research Engine

Compares:
1. Baseline: Production Midpoint Alpha Check (bars 6-10 on M15 / bars 18-30 on M5, 55% TP lock or conviction < 0.50)
2. Continuous 5-Minute Rolling M1 Conviction Check (< 0.50 adverse flip exit)
3. 5-Minute Conviction Check with Grace Periods (1 bar, 2 bars, 3 bars, 6 bars)
4. Conviction Cutoff Sensitivity Sweep (0.50, 0.48, 0.45, 0.40)
5. Control Baseline: No Midpoint / No Early Conviction Exit (Hold to TP/SL/Max-Hold)
"""

import sys
import os
import sqlite3
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from data.db_manager import get_pair_parameters
from config.sessions import MASTER_SESSION_WINDOWS, is_in_session
from analysis.simulation_engine import (
    get_rolling_15m_telemetry,
    get_pip_multiplier,
    get_dollar_per_pip,
    _build_simulation_metrics
)

CACHE_FILE = PROJECT_ROOT / "data" / "cache" / "eurusd_m5_rolling_telemetry.parquet"

def get_or_build_telemetry() -> Dict[str, Any]:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    if CACHE_FILE.exists():
        print(f"[CACHE] Loading rolling telemetry from {CACHE_FILE.name}...")
        df5 = pd.read_parquet(CACHE_FILE)
        pip_mult = get_pip_multiplier("EURUSD")
        
        # Calculate ATR14
        prev_c = np.roll(df5["close"].values, 1)
        prev_c[0] = df5["open"].values[0]
        tr = np.maximum(df5["high"].values - df5["low"].values, 
                        np.maximum(np.abs(df5["high"].values - prev_c), 
                                   np.abs(df5["low"].values - prev_c))) * pip_mult
        atr14 = pd.Series(tr).ewm(span=14, adjust=False).mean().values
        
        times_dt = pd.to_datetime(df5["time"], utc=True)
        times_ny = times_dt.dt.tz_convert("America/New_York")
        
        return {
            "df": df5,
            "times": df5["time"].values,
            "times_dt": times_dt,
            "times_ny": times_ny,
            "hours_ny": times_ny.dt.hour.values,
            "minutes_ny": times_ny.dt.minute.values,
            "dates": times_ny.dt.date.values,
            "open": df5["open"].values,
            "high": df5["high"].values,
            "low": df5["low"].values,
            "close": df5["close"].values,
            "atr14": atr14,
            "m1_probs": df5["m1_probs"].values,
            "m3_long": df5["m3_long"].values,
            "m3_short": df5["m3_short"].values,
            "n_total": len(df5)
        }
    
    print("[COMPUTE] Building rolling 15m telemetry across phases (first time only)...")
    t0 = time.time()
    tel = get_rolling_15m_telemetry("EURUSD")
    if tel is None:
        raise RuntimeError("Failed to compute rolling 15m telemetry for EURUSD")
    print(f"[COMPUTE] Computed in {time.time()-t0:.2f}s. Saving to cache...")
    
    df_save = tel["df"].copy()
    df_save["m1_probs"] = tel["m1_probs"]
    df_save["m3_long"] = tel["m3_long"]
    df_save["m3_short"] = tel["m3_short"]
    df_save.to_parquet(CACHE_FILE, index=False)
    print(f"[CACHE] Saved {len(df_save):,} rows to {CACHE_FILE}")
    
    times_dt = pd.to_datetime(tel["df"]["time"], utc=True)
    times_ny = times_dt.dt.tz_convert("America/New_York")
    tel["times_dt"] = times_dt
    tel["times_ny"] = times_ny
    tel["hours_ny"] = times_ny.dt.hour.values
    tel["minutes_ny"] = times_ny.dt.minute.values
    tel["dates"] = times_ny.dt.date.values
    return tel


def run_trade_study(
    tel: Dict[str, Any],
    p: Dict[str, Any],
    entry_cadence: str = "m15",  # "m15" (entry on 15m closes) or "m5" (entry on any 5m close)
    exit_policy: str = "midpoint_alpha", 
    # Exit policies:
    # "midpoint_alpha": current production window (M5 bars 18-30), gain >= 55% TP or conv < 0.50
    # "midpoint_conviction_only": window bars 18-30, conviction < 0.50 only (no TP cut)
    # "rolling_5m_conviction": check every 5m from entry, conv < thresh -> exit
    # "hold_to_end": no early exit (SL, TP, or Max-Hold 16 bars)
    conviction_cutoff: float = 0.50,
    grace_bars: int = 0, # M5 bars before conviction check activates (e.g. 3 bars = 15m)
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    
    pip_mult = get_pip_multiplier("EURUSD")
    dollar_per_pip = get_dollar_per_pip("EURUSD", p["lot_size"])
    capital = 100000.0
    
    times = tel["times"]
    times_ny = tel["times_ny"]
    hours_ny = tel["hours_ny"]
    minutes_ny = tel["minutes_ny"]
    dates = tel["dates"]
    open_arr = tel["open"]
    high_arr = tel["high"]
    low_arr = tel["low"]
    close_arr = tel["close"]
    atr_arr = tel["atr14"]
    m1_probs = tel["m1_probs"]
    m3_long = tel["m3_long"]
    m3_short = tel["m3_short"]
    n_total = tel["n_total"]
    
    # Parameters
    sl_atr_mult = float(p.get("sl_atr_mult", 2.3))
    tp_atr_mult = float(p.get("tp_atr_mult", 2.6))
    sl_buffer_pips = float(p.get("sl_buffer_pips", 1.0))
    spread_pips = float(p.get("spread_pips", 0.8))
    long_thresh = float(p.get("long_thresh", 0.55))
    short_thresh = float(p.get("short_thresh", 0.45))
    model3_threshold = float(p.get("model3_threshold", 0.71))
    long_slope_mode = p.get("long_slope_filter", "Continuous 2-Bar (-10m <= -5m <= T0)")
    short_slope_mode = p.get("short_slope_filter", "Continuous 2-Bar (-10m >= -5m >= T0)")
    midpoint_tp_pct = float(p.get("midpoint_tp_pct", 0.55))
    
    # Max hold: 16 M15 bars = 48 M5 bars (240 minutes)
    max_hold_m5 = int(p.get("max_hold_bars", 16)) * 3
    # Midpoint window: bars 6 to 10 on M15 = bars 18 to 30 on M5 (90m to 150m)
    mid_start_m5 = 3 * max(2, (int(p.get("max_hold_bars", 16)) // 2) - 2)
    mid_end_m5 = 3 * min(int(p.get("max_hold_bars", 16)) - 2, (int(p.get("max_hold_bars", 16)) // 2) + 2)
    
    session_str = p.get("session_window", "")
    session_allowed = MASTER_SESSION_WINDOWS.get(session_str, None)
    
    trades = []
    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_entry_time = None
    pos_entry_idx = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_tp_pips = 0.0
    pos_sl_pips = 0.0
    
    start_idx = 100
    
    for i in range(start_idx, n_total - 1):
        curr_time = times[i]
        curr_date = dates[i]
        curr_h_ny = hours_ny[i]
        curr_m_ny = minutes_ny[i]
        
        # 1. Manage Active Position on 5-minute bar
        if in_pos:
            bars_held_m5 = i - pos_entry_idx
            hp = high_arr[i]
            lp = low_arr[i]
            cp = close_arr[i]
            exit_price = None
            exit_reason = None
            
            # SL / TP evaluation
            if pos_dir == 1: # LONG
                if lp <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif hp >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                else:
                    cur_gain = (cp - pos_entry) * pip_mult
                    m1_p = m1_probs[i]
                    
                    if exit_policy == "midpoint_alpha":
                        if mid_start_m5 <= bars_held_m5 <= mid_end_m5:
                            if cur_gain >= pos_tp_pips * midpoint_tp_pct:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (GainLock {cur_gain:.1f}p)"
                            elif m1_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (ConvictionFlip {m1_p:.3f})"
                    
                    elif exit_policy == "midpoint_conviction_only":
                        if mid_start_m5 <= bars_held_m5 <= mid_end_m5:
                            if m1_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (ConvictionFlip {m1_p:.3f})"
                                
                    elif exit_policy == "rolling_5m_conviction":
                        if bars_held_m5 > grace_bars:
                            if m1_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Rolling5m-Conviction-Exit ({m1_p:.3f} < {conviction_cutoff:.2f})"
                    
                    elif exit_policy == "hold_to_end":
                        pass # No early exit
                        
                if exit_price is None and bars_held_m5 >= max_hold_m5:
                    exit_price = cp
                    exit_reason = "Max-Hold Time"
                    
            else: # SHORT
                if hp >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "Stop-Loss"
                elif lp <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "Take-Profit"
                else:
                    cur_gain = (pos_entry - cp) * pip_mult
                    m1_short_p = 1.0 - m1_probs[i]
                    
                    if exit_policy == "midpoint_alpha":
                        if mid_start_m5 <= bars_held_m5 <= mid_end_m5:
                            if cur_gain >= pos_tp_pips * midpoint_tp_pct:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (GainLock {cur_gain:.1f}p)"
                            elif m1_short_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (ConvictionFlip {m1_probs[i]:.3f})"
                    
                    elif exit_policy == "midpoint_conviction_only":
                        if mid_start_m5 <= bars_held_m5 <= mid_end_m5:
                            if m1_short_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Midpoint-Alpha-Exit (ConvictionFlip {m1_probs[i]:.3f})"
                                
                    elif exit_policy == "rolling_5m_conviction":
                        if bars_held_m5 > grace_bars:
                            if m1_short_p < conviction_cutoff:
                                exit_price = cp
                                exit_reason = f"Rolling5m-Conviction-Exit (ShortEdge {m1_short_p:.3f} < {conviction_cutoff:.2f})"
                                
                    elif exit_policy == "hold_to_end":
                        pass
                        
                if exit_price is None and bars_held_m5 >= max_hold_m5:
                    exit_price = cp
                    exit_reason = "Max-Hold Time"
            
            if exit_price is not None:
                raw_pips = (exit_price - pos_entry) * pip_mult if pos_dir == 1 else (pos_entry - exit_price) * pip_mult
                net_pips = raw_pips - spread_pips
                dollar_pnl = net_pips * dollar_per_pip
                ret_pct = dollar_pnl / capital
                trades.append({
                    "entry_time": pos_entry_time,
                    "exit_time": curr_time,
                    "symbol": "EURUSD",
                    "direction": "BUY" if pos_dir == 1 else "SELL",
                    "entry_price": pos_entry,
                    "exit_price": exit_price,
                    "pips": round(net_pips, 1),
                    "pnl": round(dollar_pnl, 2),
                    "return": ret_pct,
                    "reason": exit_reason,
                    "bars_held": bars_held_m5 // 3,
                    "bars_held_m5": bars_held_m5,
                    "date": curr_date,
                    "sl_pips": round(pos_sl_pips, 1),
                    "tp_pips": round(pos_tp_pips, 1)
                })
                in_pos = False
                pos_dir = 0
            continue # Continue to next bar if in pos
        
        # 2. Check Entry Signal on completed candle: sig_bar = i - 1
        sig_bar = i - 1
        
        # If entry_cadence == "m15", entry candle MUST be at minute 15, 30, 45, 00
        # i.e. sig_bar closes at minute :15, :30, :45, :00, so current bar i starts at :15, :30, :45, :00
        if entry_cadence == "m15":
            if curr_m_ny not in [0, 15, 30, 45]:
                continue
        
        # Session Filter
        if session_allowed:
            in_session = any(start <= curr_h_ny < end for start, end in session_allowed)
            if not in_session:
                continue
        
        # Rollover Filter: 17:00 ET (21:00 UTC)
        if p.get("block_rollover", True) and curr_h_ny == 17:
            continue
            
        # Spread Armor Filter
        max_spread = p.get("max_spread_pips", 2.0)
        bar_rng = (high_arr[i] - low_arr[i]) * pip_mult
        cur_atr_m5 = max(float(atr_arr[i]), 1.0)
        vol_mult = 1.0
        if bar_rng > 1.8 * cur_atr_m5:
            vol_mult += min(3.0, (bar_rng - 1.8 * cur_atr_m5) / cur_atr_m5)
        if curr_h_ny == 17:
            vol_mult *= 3.0
        if spread_pips * vol_mult > max_spread:
            continue
            
        # Signal Discovery
        p_m1 = m1_probs[sig_bar]
        signal = 0
        if p_m1 >= long_thresh:
            signal = 1
        elif p_m1 <= short_thresh:
            signal = -1
            
        # Model 3 Gate
        if signal != 0:
            if signal == 1 and m3_long[sig_bar] < model3_threshold:
                signal = 0
            elif signal == -1 and m3_short[sig_bar] < model3_threshold:
                signal = 0
                
        # Slope Gate
        if signal != 0:
            c0 = m1_probs[sig_bar]
            c_m5 = m1_probs[sig_bar - 1]
            c_m10 = m1_probs[sig_bar - 2]
            
            if signal == 1:
                if not (c0 >= c_m5 >= c_m10):
                    signal = 0
            elif signal == -1:
                if not (c0 <= c_m5 <= c_m10):
                    signal = 0
                    
        if signal != 0:
            in_pos = True
            pos_dir = signal
            pos_entry_idx = i
            pos_entry = open_arr[i]
            pos_entry_time = times[i]
            
            # Dynamic ATR SL / TP
            # On M15, ATR is ~1.732x M5 ATR
            curr_atr = max(atr_arr[sig_bar] * 1.732, 5.0)
            curr_sl = max(round(curr_atr * sl_atr_mult + sl_buffer_pips, 1), 3.5)
            curr_tp = max(round(curr_atr * tp_atr_mult, 1), 6.0)
            
            pos_sl_pips = curr_sl
            pos_tp_pips = curr_tp
            
            sl_d = curr_sl / pip_mult
            tp_d = curr_tp / pip_mult
            
            pos_sl = pos_entry - sl_d if pos_dir == 1 else pos_entry + sl_d
            pos_tp = pos_entry + tp_d if pos_dir == 1 else pos_entry - tp_d

    trades_df, eq_series, metrics = _build_simulation_metrics(trades, capital, p["lot_size"], spread_pips, dollar_per_pip)
    return trades_df, metrics


def main():
    print("=" * 115)
    print("🔬 ANT_FOREX QUANT RESEARCH: EUR/USD 5-MINUTE ROLLING M1 CONVICTION EXIT vs. MIDPOINT ALPHA")
    print("=" * 115)
    
    tel = get_or_build_telemetry()
    p = get_pair_parameters("EURUSD")
    
    print(f"\n[PARAMS] Evaluated on {tel['n_total']:,} M5 bars ({tel['times_dt'].iloc[0].strftime('%Y-%m-%d')} to {tel['times_dt'].iloc[-1].strftime('%Y-%m-%d')})")
    print(f"         Long Thresh: {p.get('long_thresh')}, Short Thresh: {p.get('short_thresh')}, M3 Gate: {p.get('model3_threshold')}")
    print(f"         SL ATR Mult: {p.get('sl_atr_mult')}, TP ATR Mult: {p.get('tp_atr_mult')}, Max Hold: {p.get('max_hold_bars')} M15 bars ({int(p.get('max_hold_bars'))*15} mins)")
    print(f"         Lot Size: {p.get('lot_size')}, Spread: {p.get('spread_pips')}p\n")

    # Define Scenarios to run
    scenarios = [
        # Policy, Entry Cadence, Grace, Cutoff, Description
        ("midpoint_alpha", "m15", 0, 0.50, "M15 Entry: Current DB Midpoint Alpha (Gain Lock + Conv Flip in M5 Bars 18-30)"),
        ("midpoint_conviction_only", "m15", 0, 0.50, "M15 Entry: Midpoint Conviction Flip Only (Bars 18-30, No Gain Lock)"),
        ("rolling_5m_conviction", "m15", 0, 0.50, "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Immediate / Grace 0m)"),
        ("rolling_5m_conviction", "m15", 1, 0.50, "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 5m / 1 Bar)"),
        ("rolling_5m_conviction", "m15", 2, 0.50, "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 10m / 2 Bars)"),
        ("rolling_5m_conviction", "m15", 3, 0.50, "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 15m / 3 Bars)"),
        ("rolling_5m_conviction", "m15", 6, 0.50, "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 30m / 6 Bars)"),
        ("rolling_5m_conviction", "m15", 2, 0.48, "M15 Entry: Rolling 5m M1 Conviction < 0.48 (Grace 10m / Buffer 2%)"),
        ("rolling_5m_conviction", "m15", 2, 0.45, "M15 Entry: Rolling 5m M1 Conviction < 0.45 (Grace 10m / Buffer 5%)"),
        ("rolling_5m_conviction", "m15", 2, 0.40, "M15 Entry: Rolling 5m M1 Conviction < 0.40 (Grace 10m / Buffer 10%)"),
        ("hold_to_end", "m15", 0, 0.50, "M15 Entry: Control Baseline (Hold to TP / SL / Max-Hold 4h - Zero Early Exit)"),
        
        # M5 Cadence Scenarios (Rolling Entry Discovery)
        ("midpoint_alpha", "m5", 0, 0.50, "M5 Rolling Entry: Current DB Midpoint Alpha (Gain Lock + Conv Flip Bars 18-30)"),
        ("rolling_5m_conviction", "m5", 0, 0.50, "M5 Rolling Entry: Rolling 5m M1 Conviction < 0.50 (Immediate / Grace 0m)"),
        ("rolling_5m_conviction", "m5", 2, 0.50, "M5 Rolling Entry: Rolling 5m M1 Conviction < 0.50 (Grace 10m / 2 Bars)"),
        ("rolling_5m_conviction", "m5", 2, 0.48, "M5 Rolling Entry: Rolling 5m M1 Conviction < 0.48 (Grace 10m / Buffer 2%)"),
        ("hold_to_end", "m5", 0, 0.50, "M5 Rolling Entry: Control Baseline (Hold to TP / SL / Max-Hold 4h)"),
    ]
    
    results = []
    saved_trades = {}
    
    for pol, cad, gr, cut, desc in scenarios:
        t_start = time.time()
        tdf, m = run_trade_study(
            tel=tel,
            p=p,
            entry_cadence=cad,
            exit_policy=pol,
            conviction_cutoff=cut,
            grace_bars=gr
        )
        elapsed = time.time() - t_start
        
        # Breakdown exit reasons
        n_trades = len(tdf)
        tp_cnt = len(tdf[tdf["reason"] == "Take-Profit"]) if n_trades > 0 else 0
        sl_cnt = len(tdf[tdf["reason"] == "Stop-Loss"]) if n_trades > 0 else 0
        time_cnt = len(tdf[tdf["reason"] == "Max-Hold Time"]) if n_trades > 0 else 0
        early_cnt = n_trades - (tp_cnt + sl_cnt + time_cnt)
        
        avg_hold_mins = tdf["bars_held_m5"].mean() * 5 if n_trades > 0 else 0.0
        
        row = {
            "Policy": pol,
            "Entry": cad.upper(),
            "Grace": f"{gr*5}m",
            "Cutoff": f"{cut:.2f}",
            "Description": desc,
            "Trades": n_trades,
            "Win Rate (%)": m["win_rate_pct"],
            "Profit Factor": m["profit_factor"],
            "Net Return (%)": m["net_return_pct"],
            "Total Pips": m["total_pips"],
            "Max DD (%)": m["max_dd_pct"],
            "Sharpe": m["sharpe"],
            "Avg Hold (min)": round(avg_hold_mins, 1),
            "TP Exits (%)": round(tp_cnt / n_trades * 100.0, 1) if n_trades > 0 else 0,
            "SL Exits (%)": round(sl_cnt / n_trades * 100.0, 1) if n_trades > 0 else 0,
            "Early Exits (%)": round(early_cnt / n_trades * 100.0, 1) if n_trades > 0 else 0,
            "Timeout (%)": round(time_cnt / n_trades * 100.0, 1) if n_trades > 0 else 0,
        }
        results.append(row)
        saved_trades[desc] = tdf
        
        print(f"-> Ran '{desc[:60]}...' | {n_trades} trds | WR: {m['win_rate_pct']}% | PF: {m['profit_factor']} | Pips: {m['total_pips']:+,.1f} | Ret: {m['net_return_pct']:+,.1f}% | DD: {m['max_dd_pct']:.1f}% ({elapsed:.2f}s)")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "eurusd_5m_rolling_conviction_vs_midpoint_summary.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\n[EXPORT] Saved comprehensive summary to {out_csv}")
    
    # Save trades of key benchmarks
    if "M15 Entry: Current DB Midpoint Alpha (Gain Lock + Conv Flip in M5 Bars 18-30)" in saved_trades:
        saved_trades["M15 Entry: Current DB Midpoint Alpha (Gain Lock + Conv Flip in M5 Bars 18-30)"].to_csv(
            PROJECT_ROOT / "research" / "eurusd_trades_baseline_midpoint_alpha.csv", index=False
        )
    if "M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 10m / 2 Bars)" in saved_trades:
        saved_trades["M15 Entry: Rolling 5m M1 Conviction < 0.50 (Grace 10m / 2 Bars)"].to_csv(
            PROJECT_ROOT / "research" / "eurusd_trades_rolling5m_conviction_grace10m.csv", index=False
        )
    if "M15 Entry: Rolling 5m M1 Conviction < 0.48 (Grace 10m / Buffer 2%)" in saved_trades:
        saved_trades["M15 Entry: Rolling 5m M1 Conviction < 0.48 (Grace 10m / Buffer 2%)"].to_csv(
            PROJECT_ROOT / "research" / "eurusd_trades_rolling5m_conviction_cutoff48.csv", index=False
        )

    # Print formatted comparison table
    print("\n" + "=" * 135)
    print("📊 EUR/USD DETAILED COMPARISON TABLE: 5M ROLLING M1 CONVICTION EXIT vs. MIDPOINT ALPHA")
    print("=" * 135)
    header_fmt = "{:<55} | {:<6} | {:<6} | {:<5} | {:<9} | {:<8} | {:<7} | {:<9} | {:<8} | {:<10}"
    print(header_fmt.format("Configuration", "Trades", "WR (%)", "PF", "Total Pips", "Net Ret%", "Max DD%", "Avg Hold", "TP / SL %", "Early Ex%"))
    print("-" * 135)
    for r in results:
        cfg = r["Description"]
        if len(cfg) > 54:
            cfg = cfg[:51] + "..."
        print(header_fmt.format(
            cfg,
            f"{r['Trades']}",
            f"{r['Win Rate (%)']:.1f}%",
            f"{r['Profit Factor']:.2f}",
            f"{r['Total Pips']:+,.1f}",
            f"{r['Net Return (%)']:+,.1f}%",
            f"{r['Max DD (%)']:.1f}%",
            f"{r['Avg Hold (min)']:.0f}m",
            f"{r['TP Exits (%)']:.0f}/{r['SL Exits (%)']:.0f}%",
            f"{r['Early Exits (%)']:.1f}%"
        ))
    print("=" * 135)

if __name__ == "__main__":
    main()

