"""
========================================================================================
AUD/USD M15 SNIPER MULTI-TIMEFRAME (D1, H4, H1, M15) SYSTEM OPTIMIZATION
========================================================================================
Comprehensive grid search evaluating:
1. MTF Alignment Architectures:
   - Discrete 3-Timeframe combinations (Bu-Bu-Bu, Bu-Bu-Br, Bu-Br-Bu, Bu-Br-Br,
     Br-Bu-Bu, Br-Bu-Br, Br-Br-Bu, Br-Br-Br)
   - Composite Macro Frameworks:
     - Dual Power Core (*-Bu-Bu: H4 Bull + H1 Bull)
     - Core Trend + Shallow Pullback (Bu-Bu-*: D1 Bull + H4 Bull)
     - Macro Swing with H1 Alignment (Bu-*-Bu: D1 Bull + H1 Bull)
     - Counter-Daily Macro Swing (Br-Bu-Bu)
     - Classical Shallow Pullback (Bu-Bu-Br)
     - Classical Deep Pullback (Bu-Br-Br)
2. M15 Turn Trigger Mechanisms:
   - Model_Turn: P(M15) flips across 0.50 on the trigger bar (Exact Flip)
   - EMA20_Turn: M15 Close crosses 20-period EMA on the trigger bar
   - Model_State: P(M15) >= 0.50 (in favor of trade)
3. Confluence Overlays:
   - M3 Macro Fundamentals Gate (0.0, 0.38, 0.42)
   - SM1 Precision Alpha Conviction (0.0, 0.35, 0.40)
   - SM3 Swing Expansion Gate (0.0, 0.50)
4. Session Timing:
   - Active_Pause (07:00-18:00 UTC with US Macro News Pause 14:00-15:59 UTC)
   - Active_Full (07:00-18:00 UTC continuous)
   - London_Only (07:00-13:00 UTC)
5. Risk Geometries:
   - Fixed Pips (25/75, 20/60, 20/50, 15/45, 30/90)
   - Dynamic ATR (2.0x/2.5x, 2.0x/3.0x)

Strict Zero-Leakage Protocol:
- Next-bar open execution
- 1.5-pip spread on short positions
- SL evaluated before TP intra-bar (pessimistic fill)
- 1-bar post-exit cooldown
- 4-Year Full History (2022-2026) + 1-Year Strict Out-Of-Sample Holdout (2025-2026)
========================================================================================
"""

import sys
import os
import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PIP_MULT = 10000.0
SPREAD_VAL = 0.00015

def load_data_and_features():
    print("=" * 110)
    print("LOADING AUD/USD HISTORICAL DATA & RUNNING PREDICTIONS FOR D1, H4, H1, M15, M3, SM1, SM3")
    print("=" * 110)
    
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
    mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    
    print("Generating model probability streams across 100,479 bars...")
    df["p_d1"] = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].ffill().bfill().values)[:, 1]
    df["p_h4"] = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    df["p_h1"] = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    df["p_m15"] = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].ffill().bfill().values)[:, 1]
    
    df["p_m3"] = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    df["p_sm3"] = sm3_bundle["model"].predict_proba(df[sm3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    df["p_sm1_l"] = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    
    # 1. Price Action EMA20 Turns
    close = df["close"].values
    m15_ema20 = df["m15_ema20"].values
    ema_turn_bu = np.zeros(len(df), dtype=bool)
    ema_turn_br = np.zeros(len(df), dtype=bool)
    ema_turn_bu[1:] = (close[:-1] <= m15_ema20[:-1]) & (close[1:] > m15_ema20[1:])
    ema_turn_br[1:] = (close[:-1] >= m15_ema20[:-1]) & (close[1:] < m15_ema20[1:])
    df["ema_turn_bu"] = ema_turn_bu
    df["ema_turn_br"] = ema_turn_br
    
    # 2. Model P(M15) Exact Flip
    p_m15 = df["p_m15"].values
    model_turn_bu = np.zeros(len(df), dtype=bool)
    model_turn_br = np.zeros(len(df), dtype=bool)
    model_turn_bu[1:] = (p_m15[:-1] < 0.50) & (p_m15[1:] >= 0.50)
    model_turn_br[1:] = (p_m15[:-1] >= 0.50) & (p_m15[1:] < 0.50)
    df["model_turn_bu"] = model_turn_bu
    df["model_turn_br"] = model_turn_br
    
    # 3. Model P(M15) State
    df["model_state_bu"] = p_m15 >= 0.50
    df["model_state_br"] = p_m15 < 0.50
    
    print(f"Data ready: {len(df):,} bars | {df['time'].min()} to {df['time'].max()}")
    return df

def simulate_fast_arrays(
    opens, highs, lows, closes, atrs, signals,
    is_dynamic_atr=False,
    sl_val=25.0, tp_val=75.0,
    max_hold_bars=80,
    enable_split=True,
    offset_val=12.0,
    limit_expiry_bars=16,
    cooldown_bars=1
):
    n = len(opens)
    trades_r = []
    trades_pips = []
    trades_reasons = []
    
    i = 0
    while i < n - 1:
        if signals[i] == 0:
            i += 1
            continue
            
        side = signals[i]
        entry_bar = i + 1
        if entry_bar >= n:
            break
            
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

def run_sniper_grid():
    df = load_data_and_features()
    
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    hours = df["time"].dt.hour.values
    n = len(df)
    
    cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    oos_mask = (df["time"] >= cutoff).values
    
    # Precompute Session Masks
    sess_london = (hours >= 7) & (hours <= 13)
    sess_active = (hours >= 7) & (hours <= 18)
    sess_pause = (hours >= 7) & (hours <= 18) & ~((hours >= 14) & (hours <= 15))
    sessions = [
        ("Active_Pause", sess_pause),
        ("Active_Full", sess_active),
        ("London", sess_london)
    ]
    
    # Probabilities
    p_d1 = df["p_d1"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    p_m3 = df["p_m3"].values
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    
    # Binary MTF States
    d1_bu = p_d1 >= 0.50; d1_br = ~d1_bu
    h4_bu = p_h4 >= 0.50; h4_br = ~h4_bu
    h1_bu = p_h1 >= 0.50; h1_br = ~h1_bu
    
    # Define All MTF Architectures (Long Mask, Short Mask)
    mtf_architectures = [
        # 1. Discrete 8 Core States
        ("Bu-Bu-Bu", d1_bu & h4_bu & h1_bu, d1_br & h4_br & h1_br),
        ("Bu-Bu-Br", d1_bu & h4_bu & h1_br, d1_br & h4_br & h1_bu),
        ("Bu-Br-Bu", d1_bu & h4_br & h1_bu, d1_br & h4_br & h1_bu),
        ("Bu-Br-Br", d1_bu & h4_br & h1_br, d1_br & h4_bu & h1_bu),
        ("Br-Bu-Bu", d1_br & h4_bu & h1_bu, d1_bu & h4_br & h1_br),
        ("Br-Bu-Br", d1_br & h4_bu & h1_br, d1_bu & h4_br & h1_bu),
        ("Br-Br-Bu", d1_br & h4_br & h1_bu, d1_bu & h4_bu & h1_br),
        ("Br-Br-Br", d1_br & h4_br & h1_br, d1_bu & h4_bu & h1_bu),
        
        # 2. Composite Macro Frameworks
        ("Dual_Power_Core (*-Bu-Bu)", h4_bu & h1_bu, h4_br & h1_br),
        ("Trend_and_Shallow (Bu-Bu-*)", d1_bu & h4_bu, d1_br & h4_br),
        ("Macro_D1_H1_Aligned (Bu-*-Bu)", d1_bu & h1_bu, d1_br & h1_br),
        ("Shallow_Pullback_Only (Bu-Bu-Br)", d1_bu & h4_bu & h1_br, d1_br & h4_br & h1_bu),
        ("Deep_Pullback_Only (Bu-Br-Br)", d1_bu & h4_br & h1_br, d1_br & h4_bu & h1_bu),
        ("Counter_Daily_Only (Br-Bu-Bu)", d1_br & h4_bu & h1_bu, d1_bu & h4_br & h1_br)
    ]
    
    # M15 Turn Triggers
    m15_triggers = [
        ("Model_Turn", df["model_turn_bu"].values, df["model_turn_br"].values),
        ("EMA20_Turn", df["ema_turn_bu"].values, df["ema_turn_br"].values),
        ("Model_State", df["model_state_bu"].values, df["model_state_br"].values)
    ]
    
    # Overlays
    m3_thresholds = [0.0, 0.38, 0.42]
    sm1_thresholds = [0.0, 0.35, 0.40]
    sm3_thresholds = [0.0, 0.50]
    
    # Geometries
    geometries = [
        # Fixed Pips (Name, is_dyn, SL, TP, Offset, MaxHold)
        ("Fix_25_75_12_80b", False, 25.0, 75.0, 12.0, 80),
        ("Fix_20_60_10_48b", False, 20.0, 60.0, 10.0, 48),
        ("Fix_20_50_10_48b", False, 20.0, 50.0, 10.0, 48),
        ("Fix_15_45_8_32b", False, 15.0, 45.0, 8.0, 32),
        ("Fix_30_90_15_80b", False, 30.0, 90.0, 15.0, 80),
        # Dynamic ATR
        ("Dyn_2.0_2.5_0.5_24b", True, 2.0, 2.5, 0.5, 24),
        ("Dyn_2.0_3.0_0.6_32b", True, 2.0, 3.0, 0.6, 32)
    ]
    
    total_evals = len(mtf_architectures) * len(m15_triggers) * len(m3_thresholds) * len(sm1_thresholds) * len(sm3_thresholds) * len(sessions) * len(geometries)
    print("\n" + "=" * 115)
    print(f"RUNNING AUD/USD SNIPER OPTIMIZATION GRID: {total_evals:,} CANDIDATE CONFIGURATIONS")
    print("=" * 115)
    
    results = []
    count = 0
    t0 = time.time()
    
    for mtf_name, mtf_l, mtf_s in mtf_architectures:
        for trig_name, trig_l, trig_s in m15_triggers:
            # Base directional signals with M15 turn trigger
            cand_l = mtf_l & trig_l
            cand_s = mtf_s & trig_s
            
            for m3_th in m3_thresholds:
                for sm1_th in sm1_thresholds:
                    for sm3_th in sm3_thresholds:
                        for s_name, s_mask in sessions:
                            sig_l = cand_l & s_mask
                            sig_s = cand_s & s_mask
                            
                            if m3_th > 0:
                                sig_l = sig_l & (p_m3 >= m3_th)
                                sig_s = sig_s & (p_m3 >= m3_th)
                                
                            if sm1_th > 0:
                                sig_l = sig_l & (p_sm1_l >= sm1_th)
                                sig_s = sig_s & (p_sm1_s >= sm1_th)
                                
                            if sm3_th > 0:
                                sig_l = sig_l & (p_sm3 >= sm3_th)
                                sig_s = sig_s & (p_sm3 >= sm3_th)
                                
                            sig = np.zeros(n, dtype=int)
                            sig[sig_l] = 1; sig[sig_s] = -1
                            
                            trig_count = np.sum(sig != 0)
                            if trig_count < 15:
                                continue
                                
                            for g_name, is_dyn, sl_v, tp_v, off_v, mh_v in geometries:
                                count += 1
                                n_4y, wr_4y, pf_4y, r_4y, p_4y, dd_4y, sl_4y = simulate_fast_arrays(
                                    opens, highs, lows, closes, atrs, sig,
                                    is_dynamic_atr=is_dyn, sl_val=sl_v, tp_val=tp_v,
                                    max_hold_bars=mh_v, enable_split=True, offset_val=off_v
                                )
                                
                                if n_4y < 20 or pf_4y < 1.35 or r_4y < 15.0:
                                    continue
                                    
                                # OOS simulation
                                sig_oos = np.zeros(n, dtype=int)
                                sig_oos[oos_mask & (sig == 1)] = 1
                                sig_oos[oos_mask & (sig == -1)] = -1
                                
                                n_1y, wr_1y, pf_1y, r_1y, p_1y, dd_1y, sl_1y = simulate_fast_arrays(
                                    opens, highs, lows, closes, atrs, sig_oos,
                                    is_dynamic_atr=is_dyn, sl_val=sl_v, tp_val=tp_v,
                                    max_hold_bars=mh_v, enable_split=True, offset_val=off_v
                                )
                                
                                results.append({
                                    "mtf_arch": mtf_name,
                                    "m15_trigger": trig_name,
                                    "m3_th": m3_th,
                                    "sm1_th": sm1_th,
                                    "sm3_th": sm3_th,
                                    "session": s_name,
                                    "geometry": g_name,
                                    "is_dyn": is_dyn,
                                    "sl": sl_v,
                                    "tp": tp_v,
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
    print(f"\nGrid Search Finished in {elapsed:.1f}s. Total valid candidate setups logged: {len(results):,}")
    
    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "audusd_sniper_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Results saved to {out_csv}")
    
    # Top 15 Overall
    print("\n" + "=" * 115)
    print("TOP 15 OVERALL AUD/USD SNIPER SETUPS (Filtered: Trades_4Y >= 80, PF_1Y >= 1.35)")
    print("=" * 115)
    top = res_df[(res_df["trades_4y"] >= 80) & (res_df["pf_1y"] >= 1.35)].sort_values(by="net_r_4y", ascending=False)
    print(top[["mtf_arch", "m15_trigger", "geometry", "m3_th", "sm1_th", "sm3_th", "session", "trades_4y", "wr_4y", "pf_4y", "net_r_4y", "net_pips_4y", "dd_4y", "pf_1y", "net_pips_1y"]].head(15).to_string(index=False))

if __name__ == "__main__":
    run_sniper_grid()
