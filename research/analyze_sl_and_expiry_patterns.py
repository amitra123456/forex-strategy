"""
AUD/USD Forensic Analysis: Patterns in SL (26%) and Expired (15%) Trades
========================================================================
Analyzes:
  1. Trigger M1 and M3 values (aligned conviction)
  2. Pre-trade slope of M1 and M3 (t-8, t-4, t-2, t-1 to t0)
  3. Post-trade slope and trajectory of M1 and M3 (t0 to t+1, t+2, t+4, t+8)
  4. Intraday price paths: MFE, MAE, bar of maximum favor
  5. Contextual patterns: Hour of day, ATR regime, limit fill status
  6. Comparison against TP winning trades as the baseline control.
"""

import sys
import os
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from scipy import stats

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

def analyze_forensics():
    data_path = PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    models_dir = PROJECT_ROOT / "models" / "live"
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    
    print("Computing M1 and M3 probability streams across all bars...")
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    
    session_active = (hours >= 7) & (hours <= 18)
    c_long = (p_m1 >= M1_LONG_TH) & (p_m3 >= M3_GATE_TH) & session_active
    c_short = (p_m1 <= M1_SHORT_TH) & (p_m3 >= M3_GATE_TH) & session_active
    
    signals = np.zeros(len(df), dtype=int)
    signals[c_long] = 1
    signals[c_short] = -1
    
    n = len(df)
    trade_records = []
    i = 0
    
    while i < n - MAX_HOLD - 1:
        if signals[i] == 0:
            i += 1
            continue
            
        side = signals[i]
        trigger_bar = i
        entry_bar = i + 1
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
                
        # Market tranche simulation & path tracking
        mkt_done = False
        mkt_r = 0.0
        mkt_pips = 0.0
        exit_bar = entry_bar + MAX_HOLD
        mkt_reason = "max_hold"
        
        # Track MFE / MAE during trade
        max_fav_pips = 0.0
        max_adv_pips = 0.0
        bar_max_fav = 0
        
        for b in range(entry_bar, min(entry_bar + MAX_HOLD, n)):
            ch = highs[b]
            cl = lows[b]
            cc = closes[b]
            
            # Intraday excursion
            if side == 1:
                b_fav = (ch - mkt_price) * PIP_MULT
                b_adv = (mkt_price - cl) * PIP_MULT
            else:
                b_fav = (mkt_price - (cl + SPREAD)) * PIP_MULT
                b_adv = ((ch + SPREAD) - mkt_price) * PIP_MULT
                
            if b_fav > max_fav_pips:
                max_fav_pips = b_fav
                bar_max_fav = b - entry_bar + 1
            if b_adv > max_adv_pips:
                max_adv_pips = b_adv
                
            if side == 1:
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
                
        # Limit Tranche
        lmt_r = 0.0
        lmt_pips = 0.0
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
                        lmt_r, lmt_pips, lmt_done = -1.0, -lmt_sl_pips, True
                    elif ch >= (lmt_price + lmt_tp_pips / PIP_MULT):
                        lmt_r, lmt_pips, lmt_done = lmt_tp_pips / lmt_sl_pips, lmt_tp_pips, True
                else:
                    if (ch + SPREAD) >= mkt_sl:
                        lmt_r, lmt_pips, lmt_done = -1.0, -lmt_sl_pips, True
                    elif (cl + SPREAD) <= (lmt_price - lmt_tp_pips / PIP_MULT):
                        lmt_r, lmt_pips, lmt_done = lmt_tp_pips / lmt_sl_pips, lmt_tp_pips, True
                if lmt_done:
                    break
                if b == min(entry_bar + MAX_HOLD, n) - 1:
                    gain = (cc - lmt_price) if side == 1 else (lmt_price - (cc + SPREAD))
                    lmt_pips = gain * PIP_MULT
                    lmt_r = lmt_pips / lmt_sl_pips
                    break
            tot_r = 0.5 * mkt_r + 0.5 * lmt_r
            tot_pips = 0.5 * mkt_pips + 0.5 * lmt_pips
        else:
            tot_r = 0.5 * mkt_r
            tot_pips = 0.5 * mkt_pips
            
        bars_held = exit_bar - entry_bar + 1
        
        # Aligned M1 Conviction function
        def get_aligned_m1(idx):
            if idx < 0 or idx >= n:
                return np.nan
            val = p_m1[idx]
            return val if side == 1 else (1.0 - val)
            
        def get_m3(idx):
            if idx < 0 or idx >= n:
                return np.nan
            return p_m3[idx]
            
        # Trigger values
        m1_t0 = get_aligned_m1(trigger_bar)
        m3_t0 = get_m3(trigger_bar)
        
        # Pre-trade values (t-1, t-2, t-4, t-8)
        m1_tm1 = get_aligned_m1(trigger_bar - 1)
        m1_tm2 = get_aligned_m1(trigger_bar - 2)
        m1_tm4 = get_aligned_m1(trigger_bar - 4)
        m1_tm8 = get_aligned_m1(trigger_bar - 8)
        
        m3_tm1 = get_m3(trigger_bar - 1)
        m3_tm2 = get_m3(trigger_bar - 2)
        m3_tm4 = get_m3(trigger_bar - 4)
        m3_tm8 = get_m3(trigger_bar - 8)
        
        # Pre-trade Slopes (Delta)
        m1_pre_slope_1b = m1_t0 - m1_tm1
        m1_pre_slope_2b = m1_t0 - m1_tm2
        m1_pre_slope_4b = m1_t0 - m1_tm4
        m1_pre_slope_8b = m1_t0 - m1_tm8
        
        m3_pre_slope_1b = m3_t0 - m3_tm1
        m3_pre_slope_2b = m3_t0 - m3_tm2
        m3_pre_slope_4b = m3_t0 - m3_tm4
        m3_pre_slope_8b = m3_t0 - m3_tm8
        
        # Post-trade values (t+1, t+2, t+4, t+8)
        m1_tp1 = get_aligned_m1(trigger_bar + 1)
        m1_tp2 = get_aligned_m1(trigger_bar + 2)
        m1_tp4 = get_aligned_m1(trigger_bar + 4)
        m1_tp8 = get_aligned_m1(trigger_bar + 8)
        
        m3_tp1 = get_m3(trigger_bar + 1)
        m3_tp2 = get_m3(trigger_bar + 2)
        m3_tp4 = get_m3(trigger_bar + 4)
        m3_tp8 = get_m3(trigger_bar + 8)
        
        # Post-trade Slopes (Delta relative to t0)
        m1_post_slope_1b = m1_tp1 - m1_t0
        m1_post_slope_2b = m1_tp2 - m1_t0
        m1_post_slope_4b = m1_tp4 - m1_t0
        m1_post_slope_8b = m1_tp8 - m1_t0
        
        m3_post_slope_1b = m3_tp1 - m3_t0
        m3_post_slope_2b = m3_tp2 - m3_t0
        m3_post_slope_4b = m3_tp4 - m3_t0
        m3_post_slope_8b = m3_tp8 - m3_t0
        
        # Check if M1 conviction flipped (< 0.50) within first 4 bars
        m1_flip_first_4b = any([get_aligned_m1(trigger_bar + k) < 0.50 for k in range(1, 5)])
        # Check if M3 decayed below gate (< 0.38) within first 4 bars
        m3_decay_first_4b = any([get_m3(trigger_bar + k) < 0.38 for k in range(1, 5)])
        
        # ATR regime: current ATR vs 20-bar rolling average ATR
        atr_ratio = bar_atr / (np.mean(atrs[max(0, trigger_bar - 20):trigger_bar]) + 1e-6)
        
        trade_records.append({
            "trigger_bar": trigger_bar,
            "entry_time": times[entry_bar],
            "exit_reason": mkt_reason,
            "direction": "LONG" if side == 1 else "SHORT",
            "hour_utc": hours[trigger_bar],
            "bars_held": bars_held,
            "net_r": tot_r,
            "net_pips": tot_pips,
            "mfe_r": max_fav_pips / (sl_pips + 1e-6),
            "mae_r": max_adv_pips / (sl_pips + 1e-6),
            "mfe_pips": max_fav_pips,
            "mae_pips": max_adv_pips,
            "bar_max_fav": bar_max_fav,
            "lmt_filled": lmt_filled,
            "atr_pips": bar_atr * PIP_MULT,
            "atr_ratio": atr_ratio,
            # Trigger values
            "m1_t0": m1_t0,
            "m3_t0": m3_t0,
            # Pre slopes
            "m1_pre_slope_1b": m1_pre_slope_1b,
            "m1_pre_slope_2b": m1_pre_slope_2b,
            "m1_pre_slope_4b": m1_pre_slope_4b,
            "m1_pre_slope_8b": m1_pre_slope_8b,
            "m3_pre_slope_1b": m3_pre_slope_1b,
            "m3_pre_slope_2b": m3_pre_slope_2b,
            "m3_pre_slope_4b": m3_pre_slope_4b,
            "m3_pre_slope_8b": m3_pre_slope_8b,
            # Post slopes
            "m1_post_slope_1b": m1_post_slope_1b,
            "m1_post_slope_2b": m1_post_slope_2b,
            "m1_post_slope_4b": m1_post_slope_4b,
            "m1_post_slope_8b": m1_post_slope_8b,
            "m3_post_slope_1b": m3_post_slope_1b,
            "m3_post_slope_2b": m3_post_slope_2b,
            "m3_post_slope_4b": m3_post_slope_4b,
            "m3_post_slope_8b": m3_post_slope_8b,
            # Binary events
            "m1_flip_first_4b": m1_flip_first_4b,
            "m3_decay_first_4b": m3_decay_first_4b,
        })
        
        i = exit_bar + 2
        
    df_trades = pd.DataFrame(trade_records)
    print(f"Total Analyzed Trades: {len(df_trades)}")
    
    # Save forensic table
    forensic_csv = PROJECT_ROOT / "research" / "audusd_trade_forensics_540.csv"
    df_trades.to_csv(forensic_csv, index=False)
    print(f"Saved forensic trade records to: {forensic_csv}")
    
    return df_trades

def print_forensic_report(df_trades):
    tp_df = df_trades[df_trades["exit_reason"] == "tp"]
    sl_df = df_trades[df_trades["exit_reason"] == "sl"]
    exp_df = df_trades[df_trades["exit_reason"] == "max_hold"]
    
    print("\n" + "=" * 110)
    print("FORENSIC PATTERN ANALYSIS: SL TRADES (26.3%) vs EXPIRED TRADES (14.8%) vs TP TRADES (58.9%)")
    print("=" * 110)
    
    def stats_summary(series, name):
        return f"{series.mean():+.3f} (med: {series.median():+.3f}, p25: {series.quantile(0.25):+.3f}, p75: {series.quantile(0.75):+.3f})"
        
    # 1. TRIGGER VALUES AT T0
    print("\n1. TRIGGER CONVICTION AT T0 (ENTRY BAR):")
    print("-" * 110)
    print(f"{'Metric':<30} | {'TP Trades (n=318)':<26} | {'SL Trades (n=142)':<26} | {'Expired Trades (n=80)':<26}")
    print("-" * 110)
    print(f"{'M1 Aligned Conviction':<30} | {stats_summary(tp_df['m1_t0'], 'M1'):<26} | {stats_summary(sl_df['m1_t0'], 'M1'):<26} | {stats_summary(exp_df['m1_t0'], 'M1'):<26}")
    print(f"{'M3 Macro Gate':<30} | {stats_summary(tp_df['m3_t0'], 'M3'):<26} | {stats_summary(sl_df['m3_t0'], 'M3'):<26} | {stats_summary(exp_df['m3_t0'], 'M3'):<26}")
    print(f"{'ATR (Pips)':<30} | {tp_df['atr_pips'].mean():.1f}p (med: {tp_df['atr_pips'].median():.1f}p)   | {sl_df['atr_pips'].mean():.1f}p (med: {sl_df['atr_pips'].median():.1f}p)   | {exp_df['atr_pips'].mean():.1f}p (med: {exp_df['atr_pips'].median():.1f}p)")
    print(f"{'ATR vs 20-bar Ratio':<30} | {tp_df['atr_ratio'].mean():.2f}x                     | {sl_df['atr_ratio'].mean():.2f}x                     | {exp_df['atr_ratio'].mean():.2f}x")
    print(f"{'Limit Tranche Filled %':<30} | {tp_df['lmt_filled'].mean()*100:.1f}%                    | {sl_df['lmt_filled'].mean()*100:.1f}%                    | {exp_df['lmt_filled'].mean()*100:.1f}%")
    
    # 2. PRE-TRADE SLOPES (BEFORE TRIGGER T0)
    print("\n2. PRE-TRADE SLOPES (HOW M1 & M3 ARRIVED INTO TRIGGER BAR):")
    print("-" * 110)
    print(f"{'Slope Feature':<30} | {'TP Trades (Control)':<26} | {'SL Trades (26%)':<26} | {'Expired Trades (15%)':<26}")
    print("-" * 110)
    print(f"{'M1 Pre-Slope 1-Bar (t-1->t0)':<30} | {stats_summary(tp_df['m1_pre_slope_1b'], ''):<26} | {stats_summary(sl_df['m1_pre_slope_1b'], ''):<26} | {stats_summary(exp_df['m1_pre_slope_1b'], ''):<26}")
    print(f"{'M1 Pre-Slope 2-Bar (t-2->t0)':<30} | {stats_summary(tp_df['m1_pre_slope_2b'], ''):<26} | {stats_summary(sl_df['m1_pre_slope_2b'], ''):<26} | {stats_summary(exp_df['m1_pre_slope_2b'], ''):<26}")
    print(f"{'M1 Pre-Slope 4-Bar (1h)':<30} | {stats_summary(tp_df['m1_pre_slope_4b'], ''):<26} | {stats_summary(sl_df['m1_pre_slope_4b'], ''):<26} | {stats_summary(exp_df['m1_pre_slope_4b'], ''):<26}")
    print(f"{'M1 Pre-Slope 8-Bar (2h)':<30} | {stats_summary(tp_df['m1_pre_slope_8b'], ''):<26} | {stats_summary(sl_df['m1_pre_slope_8b'], ''):<26} | {stats_summary(exp_df['m1_pre_slope_8b'], ''):<26}")
    print("-" * 110)
    print(f"{'M3 Pre-Slope 1-Bar (t-1->t0)':<30} | {stats_summary(tp_df['m3_pre_slope_1b'], ''):<26} | {stats_summary(sl_df['m3_pre_slope_1b'], ''):<26} | {stats_summary(exp_df['m3_pre_slope_1b'], ''):<26}")
    print(f"{'M3 Pre-Slope 4-Bar (1h)':<30} | {stats_summary(tp_df['m3_pre_slope_4b'], ''):<26} | {stats_summary(sl_df['m3_pre_slope_4b'], ''):<26} | {stats_summary(exp_df['m3_pre_slope_4b'], ''):<26}")
    print(f"{'M3 Pre-Slope 8-Bar (2h)':<30} | {stats_summary(tp_df['m3_pre_slope_8b'], ''):<26} | {stats_summary(sl_df['m3_pre_slope_8b'], ''):<26} | {stats_summary(exp_df['m3_pre_slope_8b'], ''):<26}")
    
    # 3. POST-TRADE SLOPES (WHAT HAPPENED TO M1 & M3 AFTER ENTRY)
    print("\n3. POST-TRADE SLOPES & TRAJECTORY (AFTER ENTRY):")
    print("-" * 110)
    print(f"{'Forward Trajectory':<30} | {'TP Trades (Control)':<26} | {'SL Trades (26%)':<26} | {'Expired Trades (15%)':<26}")
    print("-" * 110)
    print(f"{'M1 Post-Slope +1 Bar (15m)':<30} | {stats_summary(tp_df['m1_post_slope_1b'], ''):<26} | {stats_summary(sl_df['m1_post_slope_1b'], ''):<26} | {stats_summary(exp_df['m1_post_slope_1b'], ''):<26}")
    print(f"{'M1 Post-Slope +2 Bars (30m)':<30} | {stats_summary(tp_df['m1_post_slope_2b'], ''):<26} | {stats_summary(sl_df['m1_post_slope_2b'], ''):<26} | {stats_summary(exp_df['m1_post_slope_2b'], ''):<26}")
    print(f"{'M1 Post-Slope +4 Bars (1h)':<30} | {stats_summary(tp_df['m1_post_slope_4b'], ''):<26} | {stats_summary(sl_df['m1_post_slope_4b'], ''):<26} | {stats_summary(exp_df['m1_post_slope_4b'], ''):<26}")
    print(f"{'M1 Post-Slope +8 Bars (2h)':<30} | {stats_summary(tp_df['m1_post_slope_8b'], ''):<26} | {stats_summary(sl_df['m1_post_slope_8b'], ''):<26} | {stats_summary(exp_df['m1_post_slope_8b'], ''):<26}")
    print("-" * 110)
    print(f"{'M3 Post-Slope +1 Bar (15m)':<30} | {stats_summary(tp_df['m3_post_slope_1b'], ''):<26} | {stats_summary(sl_df['m3_post_slope_1b'], ''):<26} | {stats_summary(exp_df['m3_post_slope_1b'], ''):<26}")
    print(f"{'M3 Post-Slope +4 Bars (1h)':<30} | {stats_summary(tp_df['m3_post_slope_4b'], ''):<26} | {stats_summary(sl_df['m3_post_slope_4b'], ''):<26} | {stats_summary(exp_df['m3_post_slope_4b'], ''):<26}")
    print(f"{'M3 Post-Slope +8 Bars (2h)':<30} | {stats_summary(tp_df['m3_post_slope_8b'], ''):<26} | {stats_summary(sl_df['m3_post_slope_8b'], ''):<26} | {stats_summary(exp_df['m3_post_slope_8b'], ''):<26}")
    print("-" * 110)
    print(f"{'M1 Conviction Flip in 4 Bars':<30} | {tp_df['m1_flip_first_4b'].mean()*100:.1f}%                    | {sl_df['m1_flip_first_4b'].mean()*100:.1f}%                    | {exp_df['m1_flip_first_4b'].mean()*100:.1f}%")
    print(f"{'M3 Decay < 0.38 in 4 Bars':<30} | {tp_df['m3_decay_first_4b'].mean()*100:.1f}%                    | {sl_df['m3_decay_first_4b'].mean()*100:.1f}%                    | {exp_df['m3_decay_first_4b'].mean()*100:.1f}%")
    
    # 4. INTRADAY PRICE PATH: MFE & MAE
    print("\n4. INTRADAY PRICE EXCURSION (WHAT HAPPENED DURING THE TRADE):")
    print("-" * 110)
    print(f"{'Excursion Feature':<30} | {'TP Trades (Control)':<26} | {'SL Trades (26%)':<26} | {'Expired Trades (15%)':<26}")
    print("-" * 110)
    print(f"{'Max Favorable (MFE in R)':<30} | {stats_summary(tp_df['mfe_r'], ''):<26} | {stats_summary(sl_df['mfe_r'], ''):<26} | {stats_summary(exp_df['mfe_r'], ''):<26}")
    print(f"{'Max Favorable (MFE in Pips)':<30} | {tp_df['mfe_pips'].mean():.1f}p (med: {tp_df['mfe_pips'].median():.1f}p)   | {sl_df['mfe_pips'].mean():.1f}p (med: {sl_df['mfe_pips'].median():.1f}p)   | {exp_df['mfe_pips'].mean():.1f}p (med: {exp_df['mfe_pips'].median():.1f}p)")
    print(f"{'Max Adverse (MAE in R)':<30} | {stats_summary(tp_df['mae_r'], ''):<26} | {stats_summary(sl_df['mae_r'], ''):<26} | {stats_summary(exp_df['mae_r'], ''):<26}")
    print(f"{'Max Adverse (MAE in Pips)':<30} | {tp_df['mae_pips'].mean():.1f}p (med: {tp_df['mae_pips'].median():.1f}p)   | {sl_df['mae_pips'].mean():.1f}p (med: {sl_df['mae_pips'].median():.1f}p)   | {exp_df['mae_pips'].mean():.1f}p (med: {exp_df['mae_pips'].median():.1f}p)")
    print(f"{'Bar of Max Peak':<30} | {tp_df['bar_max_fav'].mean():.1f} bars (med: {tp_df['bar_max_fav'].median():.0f})   | {sl_df['bar_max_fav'].mean():.1f} bars (med: {sl_df['bar_max_fav'].median():.0f})   | {exp_df['bar_max_fav'].mean():.1f} bars (med: {exp_df['bar_max_fav'].median():.0f})")
    print(f"{'Net Pips at Exit':<30} | {tp_df['net_pips'].mean():+.1f}p                   | {sl_df['net_pips'].mean():+.1f}p                   | {exp_df['net_pips'].mean():+.1f}p")
    print(f"{'Net R at Exit':<30} | {tp_df['net_r'].mean():+.2f}R                   | {sl_df['net_r'].mean():+.2f}R                   | {exp_df['net_r'].mean():+.2f}R")
    
    # 5. TIME OF DAY DISTRIBUTION
    print("\n5. TIME OF DAY (UTC HOUR) BREAKDOWN:")
    print("-" * 110)
    for h in range(7, 19):
        h_tp = (tp_df["hour_utc"] == h).sum()
        h_sl = (sl_df["hour_utc"] == h).sum()
        h_exp = (exp_df["hour_utc"] == h).sum()
        tot_h = h_tp + h_sl + h_exp
        if tot_h > 0:
            print(f"Hour {h:02d}:00 UTC | Total: {tot_h:2d} | TP: {h_tp:2d} ({h_tp/tot_h*100:4.1f}%) | SL: {h_sl:2d} ({h_sl/tot_h*100:4.1f}%) | Expired: {h_exp:2d} ({h_exp/tot_h*100:4.1f}%)")

if __name__ == "__main__":
    df_trades = analyze_forensics()
    print_forensic_report(df_trades)
