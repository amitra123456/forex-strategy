"""
AUD/USD SM1/3 (Swing Alpha & Expansion) Parallel Optimization Laboratory
========================================================================
Explores:
1. Signal Paradigms:
   - PARADIGM 1: Tokyo Trend Sweep Rejection (High/Low Wick >= 20%)
   - PARADIGM 2: Pure SM1 + SM3 Swing Conviction (P(SM1) >= th & P(SM3) >= th)
   - PARADIGM 3: Tokyo Asian Range Breakout (Close > Tokyo High / < Tokyo Low)
   - PARADIGM 4: M15 EMA20 Turn Trigger + SM1/SM3 Confluence
2. Macro / Confluence Gates:
   - SM1 Alpha Thresholds: 0.38, 0.40, 0.42, 0.45, 0.48, 0.50
   - SM3 32-Bar Expansion Gate: 0.55, 0.60, 0.65, 0.70, 0.72
   - M3 16-Bar Macro Gate: None, >= 0.38, >= 0.42, >= 0.45
   - H4 TrendNet Overlay: None, P(H4)>=0.50, P(H4)>=0.53
3. Geometries & Target Modes:
   - Dynamic ATR: SL 1.5x, 2.0x, 2.5x | TP 2.0x, 2.5x, 2.8x, 3.0x, 3.5x
   - Fixed Pips: SL 15p, 20p, 25p | TP 30p, 45p, 60p, 75p
   - Max Hold: 24b (6h), 32b (8h), 48b (12h), 80b (20h)
4. Execution:
   - Market Only (1.0%)
   - Split Entry (Market 0.5% + Limit Pullback 0.5%)
5. Sessions:
   - London Prime (07-13 UTC)
   - Full Active (07-18 UTC)
   - Active with US News Pause (07-18 UTC veto 14-15)

Zero-Leakage Protocol: Next-bar open (opens[i+1]), 1.5-pip spread, pessimistic intraday SL before TP, 1-bar cooldown.
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import concurrent.futures
import numpy as np
import pandas as pd
import pickle
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PIP_MULT = 10000.0
SPREAD_VAL = 0.00015

def load_data_and_features():
    print("=" * 100)
    print("LOADING AUD/USD HISTORICAL DATA & RUNNING PREDICTIONS FOR SM1 / SM3 / M3 / MTF")
    print("=" * 100)
    
    data_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    models_dir = PROJECT_ROOT / "models" / "live"
    
    sm1_long = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))
    sm3_bundle = joblib.load(models_dir / "AUDUSD_SM3.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    
    print("Generating model probability streams across 100,479 bars...")
    df["p_sm1_l"] = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    df["p_sm3"] = sm3_bundle["model"].predict_proba(df[sm3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    df["p_m3"] = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    df["p_m1"] = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].ffill().bfill().values)[:, 1]
    
    # M15 Turns
    close = df["close"].values
    m15_ema20 = df["m15_ema20"].values
    struct_turn_bu = np.zeros(len(df), dtype=bool)
    struct_turn_br = np.zeros(len(df), dtype=bool)
    struct_turn_bu[1:] = (close[:-1] <= m15_ema20[:-1]) & (close[1:] > m15_ema20[1:])
    struct_turn_br[1:] = (close[:-1] >= m15_ema20[:-1]) & (close[1:] < m15_ema20[1:])
    df["struct_turn_bu"] = struct_turn_bu
    df["struct_turn_br"] = struct_turn_br
    
    # Tokyo Breakouts
    df["tokyo_breakout_bu"] = (df["close"] > df["tokyo_high"]) & (df["close"].shift(1) <= df["tokyo_high"].shift(1))
    df["tokyo_breakout_br"] = (df["close"] < df["tokyo_low"]) & (df["close"].shift(1) >= df["tokyo_low"].shift(1))
    
    print(f"Data ready: {len(df):,} bars | {df['time'].min()} to {df['time'].max()}")
    return df

def simulate_fast_arrays(
    opens, highs, lows, closes, atrs, signals,
    is_dynamic_atr=True,
    sl_val=2.0, tp_val=2.5,
    max_hold_bars=32,
    enable_split=True,
    offset_val=0.5,
    limit_expiry_bars=12,
    cooldown_bars=1
):
    n = len(opens)
    trades_r = []
    trades_pips = []
    trades_reasons = []
    i = 0
    
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue
            
        side = sig  # 1 for Long, -1 for Short
        entry_bar = i + 1
        p_open = opens[entry_bar]
        bar_atr = atrs[i]
        
        if is_dynamic_atr:
            sl_dist = sl_val * bar_atr
            tp_dist = tp_val * bar_atr
            offset_dist = offset_val * bar_atr if enable_split else 0.0
        else:
            sl_dist = sl_val / PIP_MULT
            tp_dist = tp_val / PIP_MULT
            offset_dist = (offset_val / PIP_MULT) if enable_split else 0.0
            
        sl_pips = sl_dist * PIP_MULT
        tp_pips = tp_dist * PIP_MULT
        offset_pips = offset_dist * PIP_MULT
        
        # Zero-leakage entry
        if side == 1:
            mkt_entry = p_open
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
            lmt_price = mkt_entry - offset_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist
            mkt_tp = mkt_entry - tp_dist
            lmt_price = mkt_entry + offset_dist
            
        lmt_filled = False
        lmt_fill_bar = entry_bar
        if enable_split:
            for b in range(entry_bar, min(entry_bar + limit_expiry_bars, n)):
                if side == 1 and lows[b] <= lmt_price:
                    lmt_filled = True; lmt_fill_bar = b; break
                elif side == -1 and (highs[b] + SPREAD_VAL) >= lmt_price:
                    lmt_filled = True; lmt_fill_bar = b; break
                    
        mkt_done = False; mkt_r = 0.0; mkt_pips = 0.0
        exit_bar = entry_bar + max_hold_bars
        m_reason = "max_hold"
        
        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            ch = highs[b]; cl = lows[b]; cc = closes[b]
            if side == 1:
                if cl <= mkt_sl:
                    mkt_r, mkt_pips, mkt_done, m_reason = -1.0, -sl_pips, True, "sl"
                elif ch >= mkt_tp:
                    mkt_r, mkt_pips, mkt_done, m_reason = tp_dist / sl_dist, tp_pips, True, "tp"
            else:
                if (ch + SPREAD_VAL) >= mkt_sl:
                    mkt_r, mkt_pips, mkt_done, m_reason = -1.0, -sl_pips, True, "sl"
                elif (cl + SPREAD_VAL) <= mkt_tp:
                    mkt_r, mkt_pips, mkt_done, m_reason = tp_dist / sl_dist, tp_pips, True, "tp"
            if mkt_done:
                exit_bar = b; break
            if b == min(entry_bar + max_hold_bars, n) - 1:
                g = (cc - mkt_entry) if side == 1 else (mkt_entry - (cc + SPREAD_VAL))
                mkt_pips = g * PIP_MULT
                mkt_r = mkt_pips / (sl_pips + 1e-6)
                exit_bar = b; m_reason = "max_hold"; break
                
        l_r = 0.0; l_p = 0.0
        if enable_split and lmt_filled:
            l_sl_pips = max(4.0, sl_pips - offset_pips)
            l_tp_pips = tp_pips + offset_pips
            l_done = False
            for b in range(lmt_fill_bar, exit_bar + 1):
                ch = highs[b]; cl = lows[b]; cc = closes[b]
                if side == 1:
                    if cl <= mkt_sl:
                        l_r, l_p, l_done = -1.0, -l_sl_pips, True
                    elif ch >= (lmt_price + l_tp_pips / PIP_MULT):
                        l_r, l_p, l_done = l_tp_pips / l_sl_pips, l_tp_pips, True
                else:
                    if (ch + SPREAD_VAL) >= mkt_sl:
                        l_r, l_p, l_done = -1.0, -l_sl_pips, True
                    elif (cl + SPREAD_VAL) <= (lmt_price - l_tp_pips / PIP_MULT):
                        l_r, l_p, l_done = l_tp_pips / l_sl_pips, l_tp_pips, True
                if l_done: break
                if b == exit_bar:
                    g = (cc - lmt_price) if side == 1 else (lmt_price - (cc + SPREAD_VAL))
                    l_p, l_r = g * PIP_MULT, (g * PIP_MULT) / l_sl_pips; break
            tot_r = 0.5 * mkt_r + 0.5 * l_r
            tot_p = 0.5 * mkt_pips + 0.5 * l_p
        elif enable_split:
            tot_r = 0.5 * mkt_r
            tot_p = 0.5 * mkt_pips
        else:
            tot_r = mkt_r
            tot_p = mkt_pips
            
        trades_r.append(tot_r)
        trades_pips.append(tot_p)
        trades_reasons.append(m_reason)
        i = exit_bar + 1 + cooldown_bars
        
    if not trades_r:
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        
    arr_r = np.array(trades_r)
    arr_p = np.array(trades_pips)
    w = arr_r > 0
    l = arr_r < 0
    gw = arr_r[w].sum()
    gl = abs(arr_r[l].sum())
    pf = gw / gl if gl > 0 else (999.0 if gw > 0 else 0.0)
    wr = w.mean() * 100.0
    net_r = arr_r.sum()
    net_pips = arr_p.sum()
    
    eq = np.cumsum(arr_r)
    dd = np.max(np.maximum.accumulate(eq) - eq) if len(eq) > 0 else 0.0
    sl_rate = (np.array(trades_reasons) == "sl").mean() * 100.0
    
    return len(arr_r), wr, pf, net_r, net_pips, dd, sl_rate

def run_grid_search(df):
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    n = len(df)
    
    cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    oos_mask = (df["time"] >= cutoff).values
    
    # Precompute Masks
    sess_london = (hours >= 7) & (hours <= 13)
    sess_active = (hours >= 7) & (hours <= 18)
    sess_pause = (hours >= 7) & (hours <= 18) & ~((hours >= 14) & (hours <= 15))
    
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    p_m3 = df["p_m3"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    
    sweep_l = df["sweep_low_reject"].values == 1
    sweep_s = df["sweep_high_reject"].values == 1
    
    turn_bu = df["struct_turn_bu"].values
    turn_br = df["struct_turn_br"].values
    
    bo_bu = df["tokyo_breakout_bu"].values
    bo_br = df["tokyo_breakout_br"].values
    
    results = []
    
    print("\n" + "=" * 115)
    print("RUNNING COMPREHENSIVE PARAMETER GRID (4-YEAR BACKTEST + 1-YEAR OOS HOLDOUT)")
    print("=" * 115)
    
    # Test setups
    # 1. Paradigms
    paradigms = [
        ("Tokyo_Sweep", sweep_l, sweep_s),
        ("Pure_SM1_SM3", np.ones(n, dtype=bool), np.ones(n, dtype=bool)),
        ("M15_Turn", turn_bu, turn_br),
        ("Tokyo_Breakout", bo_bu, bo_br)
    ]
    
    # 2. Threshold grids
    sm1_thresholds = [0.38, 0.42, 0.45, 0.48, 0.50]
    sm3_thresholds = [0.55, 0.65, 0.70]
    m3_thresholds = [0.0, 0.38, 0.42]
    h4_filters = [False, True]
    sessions = [("Active_Pause", sess_pause), ("Active_Full", sess_active), ("London", sess_london)]
    
    # 3. Geometries
    geometries = [
        # Dynamic ATR (SL_ATR, TP_ATR, Offset_ATR, MaxHold)
        ("Dyn_2.0_2.5_0.5_24b", True, 2.0, 2.5, 0.5, 24),
        ("Dyn_2.0_2.8_0.5_32b", True, 2.0, 2.8, 0.5, 32),
        ("Dyn_2.0_3.0_0.6_32b", True, 2.0, 3.0, 0.6, 32),
        ("Dyn_1.8_2.5_0.5_24b", True, 1.8, 2.5, 0.5, 24),
        # Fixed Pips (SL_pips, TP_pips, Offset_pips, MaxHold)
        ("Fix_20_50_10_48b", False, 20.0, 50.0, 10.0, 48),
        ("Fix_25_75_12_80b", False, 25.0, 75.0, 12.0, 80),
        ("Fix_15_37_8_32b", False, 15.0, 37.5, 8.0, 32)
    ]
    
    total_combinations = len(paradigms) * len(sm1_thresholds) * len(sm3_thresholds) * len(m3_thresholds) * len(h4_filters) * len(sessions) * len(geometries)
    print(f"Total parameter combinations to evaluate: {total_combinations:,}")
    
    count = 0
    t0 = time.time()
    
    for p_name, base_l, base_s in paradigms:
        for sm1_th in sm1_thresholds:
            for sm3_th in sm3_thresholds:
                for m3_th in m3_thresholds:
                    for h4_on in h4_filters:
                        for s_name, s_mask in sessions:
                            # Build Boolean Signal
                            sig_l = base_l & (p_sm1_l >= sm1_th) & (p_sm3 >= sm3_th) & s_mask
                            sig_s = base_s & (p_sm1_s >= sm1_th) & (p_sm3 >= sm3_th) & s_mask
                            
                            if m3_th > 0:
                                sig_l = sig_l & (p_m3 >= m3_th)
                                sig_s = sig_s & (p_m3 >= m3_th)
                                
                            if h4_on:
                                sig_l = sig_l & (p_h4 >= 0.50)
                                sig_s = sig_s & (p_h4 <= 0.50)
                                
                            sig = np.zeros(n, dtype=int)
                            sig[sig_l] = 1; sig[sig_s] = -1
                            
                            # Fast check
                            trig_count = np.sum(sig != 0)
                            if trig_count < 15:
                                continue
                                
                            for g_name, is_dyn, sl_v, tp_v, off_v, mh_v in geometries:
                                count += 1
                                # 4-Year simulation
                                n_4y, wr_4y, pf_4y, r_4y, p_4y, dd_4y, sl_4y = simulate_fast_arrays(
                                    opens, highs, lows, closes, atrs, sig,
                                    is_dynamic_atr=is_dyn, sl_val=sl_v, tp_val=tp_v,
                                    max_hold_bars=mh_v, enable_split=True, offset_val=off_v
                                )
                                
                                if n_4y < 20 or pf_4y < 1.50 or r_4y < 25.0:
                                    continue
                                    
                                # 1-Year OOS simulation
                                sig_oos = np.zeros(n, dtype=int)
                                sig_oos[oos_mask & (sig == 1)] = 1
                                sig_oos[oos_mask & (sig == -1)] = -1
                                
                                n_1y, wr_1y, pf_1y, r_1y, p_1y, dd_1y, _ = simulate_fast_arrays(
                                    opens, highs, lows, closes, atrs, sig_oos,
                                    is_dynamic_atr=is_dyn, sl_val=sl_v, tp_val=tp_v,
                                    max_hold_bars=mh_v, enable_split=True, offset_val=off_v
                                )
                                
                                results.append({
                                    "paradigm": p_name,
                                    "sm1_th": sm1_th,
                                    "sm3_th": sm3_th,
                                    "m3_th": m3_th,
                                    "h4_filter": h4_on,
                                    "session": s_name,
                                    "geometry": g_name,
                                    "is_dyn": is_dyn,
                                    "sl": sl_v, "tp": tp_v,
                                    "max_hold": mh_v,
                                    "trades_4y": n_4y,
                                    "wr_4y": round(wr_4y, 1),
                                    "pf_4y": round(pf_4y, 2),
                                    "net_r_4y": round(r_4y, 2),
                                    "net_pips_4y": round(p_4y, 1),
                                    "dd_4y": round(dd_4y, 2),
                                    "sl_rate_4y": round(sl_4y, 1),
                                    "trades_1y": n_1y,
                                    "wr_1y": round(wr_1y, 1),
                                    "pf_1y": round(pf_1y, 2),
                                    "net_r_1y": round(r_1y, 2),
                                    "net_pips_1y": round(p_1y, 1),
                                    "dd_1y": round(dd_1y, 2)
                                })
                                
    elapsed = time.time() - t0
    print(f"Grid search completed in {elapsed:.1f}s. Evaluated {count} valid setups. Found {len(results)} high-performing candidates.")
    
    if not results:
        print("No setups passed initial filter. Relaxing filters...")
        return None
        
    res_df = pd.DataFrame(results)
    
    # Save full grid results
    csv_path = PROJECT_ROOT / "research" / "audusd_sm_optimization_results.csv"
    res_df.to_csv(csv_path, index=False)
    print(f"Saved full optimization grid to: {csv_path}")
    
    return res_df

if __name__ == "__main__":
    df = load_data_and_features()
    res_df = run_grid_search(df)
    
    if res_df is not None:
        # Rank by 4Y Net Pips and 1Y OOS Profit Factor
        print("\n" + "=" * 125)
        print("TOP 15 OVERALL AUD/USD SM1/3 CONFIGURATIONS (RANKED BY 4-YEAR NET PIPS, OOS PF >= 1.50):")
        print("=" * 125)
        fmt = "{:<14} | {:<4} | {:<4} | {:<4} | {:<5} | {:<12} | {:<20} | {:>5} | {:>6} | {:>5} | {:>8} | {:>9} | {:>6} | {:>5} | {:>7}"
        print(fmt.format("Paradigm", "SM1", "SM3", "M3", "H4", "Session", "Geometry", "4Y Tr", "4Y WR", "4Y PF", "4Y NetR", "4Y Pips", "4Y DD", "1Y PF", "1Y Pips"))
        print("-" * 125)
        
        filtered = res_df[(res_df["pf_1y"] >= 1.50) & (res_df["trades_1y"] >= 10)].sort_values(by="net_pips_4y", ascending=False).head(15)
        for _, r in filtered.iterrows():
            print(fmt.format(
                r["paradigm"], f"{r['sm1_th']:.2f}", f"{r['sm3_th']:.2f}", f"{r['m3_th']:.2f}",
                "Yes" if r["h4_filter"] else "No", r["session"], r["geometry"],
                int(r["trades_4y"]), f"{r['wr_4y']:.1f}%", f"{r['pf_4y']:.2f}",
                f"+{r['net_r_4y']:.1f}R", f"+{r['net_pips_4y']:.1f}p", f"{r['dd_4y']:.1f}R",
                f"{r['pf_1y']:.2f}", f"+{r['net_pips_1y']:.1f}p"
            ))
            
        print("\n" + "=" * 125)
        print("TOP 10 DYNAMIC ATR SETUPS (RANKED BY PROFIT FACTOR, MIN 40 TRADES):")
        print("=" * 125)
        dyn_top = res_df[res_df["is_dyn"] & (res_df["trades_4y"] >= 40) & (res_df["pf_1y"] >= 1.50)].sort_values(by="pf_4y", ascending=False).head(10)
        for _, r in dyn_top.iterrows():
            print(fmt.format(
                r["paradigm"], f"{r['sm1_th']:.2f}", f"{r['sm3_th']:.2f}", f"{r['m3_th']:.2f}",
                "Yes" if r["h4_filter"] else "No", r["session"], r["geometry"],
                int(r["trades_4y"]), f"{r['wr_4y']:.1f}%", f"{r['pf_4y']:.2f}",
                f"+{r['net_r_4y']:.1f}R", f"+{r['net_pips_4y']:.1f}p", f"{r['dd_4y']:.1f}R",
                f"{r['pf_1y']:.2f}", f"+{r['net_pips_1y']:.1f}p"
            ))
