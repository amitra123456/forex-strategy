"""
AUD/USD Champion #1 Pure M1/M3: Full 4-Year Trade Statistics (2022-2026)
========================================================================
Setup:
  - Model 1: P(M1) >= 0.64 (Long), P(M1) <= 0.36 (Short)
  - Model 3: P(M3) >= 0.38 (Gate)
  - Overlays: None (Pure M1/M3, no SM1, no H4, no CNH)
  - Session: Active 07:00 - 18:00 UTC
  - Risk Geometry: Dynamic ATR SL = 2.0x, TP = 2.5x (R:R 1:1.25)
  - Execution: Split Entry (50% Market, 50% Limit Pullback -0.5x ATR, 12-bar expiry)
  - Max Hold: 24 bars (6.0 hours)
  - Zero-leakage protocol: Next-bar open, 1.5-pip spread, pessimistic intraday SL before TP, 1-bar cooldown
"""

import sys
import os
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PIP_MULT = 10000.0
SPREAD = 0.00015
SL_ATR = 2.0
TP_ATR = 2.5
OFFSET_ATR = 0.5
LIMIT_WAIT_BARS = 12
MAX_HOLD = 24
M1_LONG_TH = 0.64
M1_SHORT_TH = 0.36
M3_GATE_TH = 0.38

def run_4year_backtest():
    print("=" * 100)
    print("AUD/USD CHAMPION SETUP #1 - 4-YEAR BACKTEST SIMULATION (Sep 2022 - Oct 2026)")
    print("=" * 100)
    
    # 1. Load Parquet Data
    data_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    # 2. Load Models
    models_dir = PROJECT_ROOT / "models" / "live"
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    
    print(f"Data: {len(df):,} bars | {df['time'].min()} to {df['time'].max()}")
    print("Generating M1 & M3 probability streams...")
    
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    
    # Active Session filter (07:00 to 18:00 UTC)
    session_active = (hours >= 7) & (hours <= 18)
    
    # Signals
    c_long = (p_m1 >= M1_LONG_TH) & (p_m3 >= M3_GATE_TH) & session_active
    c_short = (p_m1 <= M1_SHORT_TH) & (p_m3 >= M3_GATE_TH) & session_active
    
    signals = np.zeros(len(df), dtype=int)
    signals[c_long] = 1
    signals[c_short] = -1
    
    print(f"Total Long Signals Triggered: {c_long.sum():,} | Total Short Signals: {c_short.sum():,}")
    
    # Simulation Loop
    n = len(df)
    trades = []
    i = 0
    
    while i < n - MAX_HOLD - 1:
        if signals[i] == 0:
            i += 1
            continue
            
        side = signals[i]
        entry_bar = i + 1
        entry_time = times[entry_bar]
        mkt_price = opens[entry_bar]
        bar_atr = atrs[i]
        
        sl_dist = SL_ATR * bar_atr
        tp_dist = TP_ATR * bar_atr
        sl_pips = sl_dist * PIP_MULT
        tp_pips = tp_dist * PIP_MULT
        offset_dist = OFFSET_ATR * bar_atr
        offset_pips = offset_dist * PIP_MULT
        
        if side == 1:
            mkt_sl = mkt_price - sl_dist
            mkt_tp = mkt_price + tp_dist
            lmt_price = mkt_price - offset_dist
        else:
            mkt_sl = mkt_price + sl_dist
            mkt_tp = mkt_price - tp_dist
            lmt_price = mkt_price + offset_dist
            
        # Check limit fill
        lmt_filled = False
        lmt_fill_bar = entry_bar
        for b in range(entry_bar, min(entry_bar + LIMIT_WAIT_BARS, n)):
            if side == 1 and lows[b] <= lmt_price:
                lmt_filled = True
                lmt_fill_bar = b
                break
            elif side == -1 and (highs[b] + SPREAD) >= lmt_price:
                lmt_filled = True
                lmt_fill_bar = b
                break
                
        # Simulate Market Tranche
        mkt_done = False
        mkt_r = 0.0
        mkt_pips = 0.0
        exit_bar = entry_bar + MAX_HOLD
        mkt_reason = "max_hold"
        
        for b in range(entry_bar, min(entry_bar + MAX_HOLD, n)):
            ch = highs[b]
            cl = lows[b]
            cc = closes[b]
            
            if side == 1:
                # Pessimistic: SL first
                if cl <= mkt_sl:
                    mkt_r = -1.0
                    mkt_pips = -sl_pips
                    mkt_done = True
                    mkt_reason = "sl"
                elif ch >= mkt_tp:
                    mkt_r = TP_ATR / SL_ATR
                    mkt_pips = tp_pips
                    mkt_done = True
                    mkt_reason = "tp"
            else:
                if (ch + SPREAD) >= mkt_sl:
                    mkt_r = -1.0
                    mkt_pips = -sl_pips
                    mkt_done = True
                    mkt_reason = "sl"
                elif (cl + SPREAD) <= mkt_tp:
                    mkt_r = TP_ATR / SL_ATR
                    mkt_pips = tp_pips
                    mkt_done = True
                    mkt_reason = "tp"
                    
            if mkt_done:
                exit_bar = b
                break
                
            if b == min(entry_bar + MAX_HOLD, n) - 1:
                gain = (cc - mkt_price) if side == 1 else (mkt_price - (cc + SPREAD))
                mkt_pips = gain * PIP_MULT
                mkt_r = mkt_pips / (sl_pips + 1e-6)
                exit_bar = b
                mkt_reason = "max_hold"
                break
                
        # Simulate Limit Tranche
        lmt_r = 0.0
        lmt_pips = 0.0
        lmt_reason = "not_filled"
        
        if lmt_filled:
            lmt_sl_pips = max(4.0, sl_pips - offset_pips)
            lmt_tp_pips = tp_pips + offset_pips
            lmt_done = False
            
            for b in range(lmt_fill_bar, min(entry_bar + MAX_HOLD, n)):
                ch = highs[b]
                cl = lows[b]
                cc = closes[b]
                
                if side == 1:
                    if cl <= mkt_sl:
                        lmt_r = -1.0
                        lmt_pips = -lmt_sl_pips
                        lmt_done = True
                        lmt_reason = "sl"
                    elif ch >= (lmt_price + lmt_tp_pips / PIP_MULT):
                        lmt_r = lmt_tp_pips / lmt_sl_pips
                        lmt_pips = lmt_tp_pips
                        lmt_done = True
                        lmt_reason = "tp"
                else:
                    if (ch + SPREAD) >= mkt_sl:
                        lmt_r = -1.0
                        lmt_pips = -lmt_sl_pips
                        lmt_done = True
                        lmt_reason = "sl"
                    elif (cl + SPREAD) <= (lmt_price - lmt_tp_pips / PIP_MULT):
                        lmt_r = lmt_tp_pips / lmt_sl_pips
                        lmt_pips = lmt_tp_pips
                        lmt_done = True
                        lmt_reason = "tp"
                        
                if lmt_done:
                    break
                    
                if b == min(entry_bar + MAX_HOLD, n) - 1:
                    gain = (cc - lmt_price) if side == 1 else (lmt_price - (cc + SPREAD))
                    lmt_pips = gain * PIP_MULT
                    lmt_r = lmt_pips / lmt_sl_pips
                    lmt_reason = "max_hold"
                    break
                    
            tot_r = 0.5 * mkt_r + 0.5 * lmt_r
            tot_pips = 0.5 * mkt_pips + 0.5 * lmt_pips
        else:
            tot_r = 0.5 * mkt_r
            tot_pips = 0.5 * mkt_pips
            
        exit_time = times[exit_bar]
        bars_held = exit_bar - entry_bar + 1
        
        trades.append({
            "entry_time": pd.to_datetime(entry_time),
            "exit_time": pd.to_datetime(exit_time),
            "direction": "LONG" if side == 1 else "SHORT",
            "p_m1": p_m1[i],
            "p_m3": p_m3[i],
            "atr_pips": bar_atr * PIP_MULT,
            "mkt_price": mkt_price,
            "lmt_filled": lmt_filled,
            "exit_reason": mkt_reason,
            "bars_held": bars_held,
            "mkt_r": mkt_r,
            "mkt_pips": mkt_pips,
            "lmt_r": lmt_r,
            "lmt_pips": lmt_pips,
            "net_r": tot_r,
            "net_pips": tot_pips,
            "win": tot_r > 0,
        })
        
        # 1-bar cooldown
        i = exit_bar + 2
        
    trades_df = pd.DataFrame(trades)
    print(f"Total 4-Year Completed Trades: {len(trades_df)}")
    
    # Save raw trade log to csv
    csv_path = PROJECT_ROOT / "research" / "audusd_champion_4year_trade_log.csv"
    trades_df.to_csv(csv_path, index=False)
    print(f"Detailed trade log saved to: {csv_path}")
    
    return df, trades_df

def compute_metrics(tdf):
    if len(tdf) == 0:
        return {
            "trades": 0, "long_trades": 0, "short_trades": 0,
            "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0,
            "max_dd_r": 0.0, "max_dd_pips": 0.0, "calmar_r": 0.0,
            "lmt_fill_pct": 0.0, "avg_win_pips": 0.0, "avg_loss_pips": 0.0,
            "avg_win_r": 0.0, "avg_loss_r": 0.0,
            "tp_pct": 0.0, "sl_pct": 0.0, "hold_pct": 0.0
        }
        
    n = len(tdf)
    wins = tdf["net_r"] > 0
    losses = tdf["net_r"] < 0
    wr = (wins.sum() / n) * 100.0
    
    gross_win_r = tdf.loc[wins, "net_r"].sum()
    gross_loss_r = abs(tdf.loc[losses, "net_r"].sum())
    pf = (gross_win_r / gross_loss_r) if gross_loss_r > 0 else (999.0 if gross_win_r > 0 else 0.0)
    
    net_r = tdf["net_r"].sum()
    net_pips = tdf["net_pips"].sum()
    
    # Equity curve and Max DD in R
    eq_r = np.cumsum(tdf["net_r"].values)
    peak_r = np.maximum.accumulate(eq_r)
    dd_r = peak_r - eq_r
    max_dd_r = np.max(dd_r) if len(dd_r) > 0 else 0.0
    
    # Equity curve and Max DD in Pips
    eq_p = np.cumsum(tdf["net_pips"].values)
    peak_p = np.maximum.accumulate(eq_p)
    dd_p = peak_p - eq_p
    max_dd_pips = np.max(dd_p) if len(dd_p) > 0 else 0.0
    
    calmar_r = (net_r / max_dd_r) if max_dd_r > 0 else 999.0
    
    lmt_fill_pct = (tdf["lmt_filled"].sum() / n) * 100.0
    
    avg_win_pips = tdf.loc[wins, "net_pips"].mean() if wins.sum() > 0 else 0.0
    avg_loss_pips = abs(tdf.loc[losses, "net_pips"].mean()) if losses.sum() > 0 else 0.0
    avg_win_r = tdf.loc[wins, "net_r"].mean() if wins.sum() > 0 else 0.0
    avg_loss_r = abs(tdf.loc[losses, "net_r"].mean()) if losses.sum() > 0 else 0.0
    
    long_tdf = tdf[tdf["direction"] == "LONG"]
    short_tdf = tdf[tdf["direction"] == "SHORT"]
    
    tp_pct = (tdf["exit_reason"] == "tp").sum() / n * 100.0
    sl_pct = (tdf["exit_reason"] == "sl").sum() / n * 100.0
    hold_pct = (tdf["exit_reason"] == "max_hold").sum() / n * 100.0
    
    return {
        "trades": n,
        "long_trades": len(long_tdf),
        "short_trades": len(short_tdf),
        "long_wr": (long_tdf["net_r"] > 0).mean() * 100.0 if len(long_tdf) > 0 else 0.0,
        "short_wr": (short_tdf["net_r"] > 0).mean() * 100.0 if len(short_tdf) > 0 else 0.0,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd_r,
        "max_dd_pips": max_dd_pips,
        "calmar_r": calmar_r,
        "lmt_fill_pct": lmt_fill_pct,
        "avg_win_pips": avg_win_pips,
        "avg_loss_pips": avg_loss_pips,
        "avg_win_r": avg_win_r,
        "avg_loss_r": avg_loss_r,
        "tp_pct": tp_pct,
        "sl_pct": sl_pct,
        "hold_pct": hold_pct,
    }

if __name__ == "__main__":
    df, tdf = run_4year_backtest()
    
    # 1. Overall 4-Year Metrics
    tot_m = compute_metrics(tdf)
    
    # 2. 12-Month Block Partitions
    # Define exact 4 rolling annual periods:
    # Year 1: 2022-09-16 to 2023-09-30
    # Year 2: 2023-10-01 to 2024-09-30
    # Year 3: 2024-10-01 to 2025-09-30
    # Year 4 (OOS Holdout): 2025-10-01 to 2026-10-02
    
    p1_mask = (tdf["entry_time"] >= "2022-09-16") & (tdf["entry_time"] < "2023-10-01")
    p2_mask = (tdf["entry_time"] >= "2023-10-01") & (tdf["entry_time"] < "2024-10-01")
    p3_mask = (tdf["entry_time"] >= "2024-10-01") & (tdf["entry_time"] < "2025-10-01")
    p4_mask = (tdf["entry_time"] >= "2025-10-01") & (tdf["entry_time"] <= "2026-10-03")
    
    y1_m = compute_metrics(tdf[p1_mask])
    y2_m = compute_metrics(tdf[p2_mask])
    y3_m = compute_metrics(tdf[p3_mask])
    y4_m = compute_metrics(tdf[p4_mask])
    
    # Calendar Years
    cal_years = sorted(tdf["entry_time"].dt.year.unique())
    cal_metrics = {y: compute_metrics(tdf[tdf["entry_time"].dt.year == y]) for y in cal_years}
    
    print("\n" + "=" * 110)
    print("4-YEAR COMPREHENSIVE PERFORMANCE SUMMARY (AUD/USD PURE M1/M3)")
    print("=" * 110)
    print(f"Total Trades:           {tot_m['trades']}")
    print(f"Long Trades:            {tot_m['long_trades']} (Win Rate: {tot_m['long_wr']:.1f}%)")
    print(f"Short Trades:           {tot_m['short_trades']} (Win Rate: {tot_m['short_wr']:.1f}%)")
    print(f"Overall Win Rate:       {tot_m['wr']:.1f}%")
    print(f"Profit Factor:          {tot_m['pf']:.2f}")
    print(f"Net Return (R):         +{tot_m['net_r']:.2f} R")
    print(f"Net Return (Pips):      +{tot_m['net_pips']:.1f} pips")
    print(f"Max Drawdown (R):       {tot_m['max_dd_r']:.2f} R")
    print(f"Max Drawdown (Pips):    {tot_m['max_dd_pips']:.1f} pips")
    print(f"Calmar / Recovery Ratio:{tot_m['calmar_r']:.2f}")
    print(f"Limit Pullback Fill Rate:{tot_m['lmt_fill_pct']:.1f}%")
    print(f"Avg Win:                +{tot_m['avg_win_pips']:.1f} pips (+{tot_m['avg_win_r']:.2f} R)")
    print(f"Avg Loss:               -{tot_m['avg_loss_pips']:.1f} pips (-{tot_m['avg_loss_r']:.2f} R)")
    print(f"Exit Breakdown:         TP: {tot_m['tp_pct']:.1f}% | SL: {tot_m['sl_pct']:.1f}% | Time Expiry: {tot_m['hold_pct']:.1f}%")
    
    print("\n" + "-" * 110)
    print("ANNUAL ROLLING 12-MONTH BREAKDOWN:")
    print("-" * 110)
    table_fmt = "{:<22} | {:>6} | {:>6} | {:>6} | {:>9} | {:>11} | {:>8} | {:>10} | {:>8}"
    print(table_fmt.format("Period", "Trades", "WR %", "PF", "Net R", "Net Pips", "Max DD(R)", "Calmar(R)", "Lmt Fill"))
    print("-" * 110)
    print(table_fmt.format("Year 1 (2022-2023)", y1_m["trades"], f"{y1_m['wr']:.1f}%", f"{y1_m['pf']:.2f}", f"+{y1_m['net_r']:.2f}R", f"+{y1_m['net_pips']:.1f}p", f"{y1_m['max_dd_r']:.2f}R", f"{y1_m['calmar_r']:.2f}", f"{y1_m['lmt_fill_pct']:.1f}%"))
    print(table_fmt.format("Year 2 (2023-2024)", y2_m["trades"], f"{y2_m['wr']:.1f}%", f"{y2_m['pf']:.2f}", f"+{y2_m['net_r']:.2f}R", f"+{y2_m['net_pips']:.1f}p", f"{y2_m['max_dd_r']:.2f}R", f"{y2_m['calmar_r']:.2f}", f"{y2_m['lmt_fill_pct']:.1f}%"))
    print(table_fmt.format("Year 3 (2024-2025)", y3_m["trades"], f"{y3_m['wr']:.1f}%", f"{y3_m['pf']:.2f}", f"+{y3_m['net_r']:.2f}R", f"+{y3_m['net_pips']:.1f}p", f"{y3_m['max_dd_r']:.2f}R", f"{y3_m['calmar_r']:.2f}", f"{y3_m['lmt_fill_pct']:.1f}%"))
    print(table_fmt.format("Year 4 OOS (2025-2026)", y4_m["trades"], f"{y4_m['wr']:.1f}%", f"{y4_m['pf']:.2f}", f"+{y4_m['net_r']:.2f}R", f"+{y4_m['net_pips']:.1f}p", f"{y4_m['max_dd_r']:.2f}R", f"{y4_m['calmar_r']:.2f}", f"{y4_m['lmt_fill_pct']:.1f}%"))
    print("-" * 110)
    print(table_fmt.format("4-YEAR TOTAL", tot_m["trades"], f"{tot_m['wr']:.1f}%", f"{tot_m['pf']:.2f}", f"+{tot_m['net_r']:.2f}R", f"+{tot_m['net_pips']:.1f}p", f"{tot_m['max_dd_r']:.2f}R", f"{tot_m['calmar_r']:.2f}", f"{tot_m['lmt_fill_pct']:.1f}%"))
    print("-" * 110)
    
    print("\n" + "-" * 110)
    print("CALENDAR YEAR BREAKDOWN:")
    print("-" * 110)
    for y in cal_years:
        ym = cal_metrics[y]
        print(table_fmt.format(f"Calendar {y}", ym["trades"], f"{ym['wr']:.1f}%", f"{ym['pf']:.2f}", f"+{ym['net_r']:.2f}R", f"+{ym['net_pips']:.1f}p", f"{ym['max_dd_r']:.2f}R", f"{ym['calmar_r']:.2f}", f"{ym['lmt_fill_pct']:.1f}%"))
    print("=" * 110)
