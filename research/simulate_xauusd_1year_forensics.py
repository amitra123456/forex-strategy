"""
XAU/USD 1-Year Forensic Simulation & Loss Anatomy Engine
=========================================================
Period: October 01, 2025 to October 02, 2026 (23,261 M15 bars)
Split:
  - In-Sample (IS):    2025-10-01 to 2025-12-24 23:59:59 UTC
  - Purge Embargo:     2025-12-25 to 2025-12-31 23:59:59 UTC (7-Day Air Gap)
  - 100% Pure OOS:     2026-01-01 to 2026-10-02 22:45:00 UTC
"""

import sys
import os
from pathlib import Path
import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

CAPITAL_BASE = 10000.0
RISK_PCT = 0.01  # Standard 1% risk per trade = $100

START_EVAL = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
SPLIT_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")
END_EVAL = pd.Timestamp("2026-10-03 23:59:59", tz="UTC")

def run_simulation():
    print("=" * 90)
    print("🔍 XAU/USD 1-YEAR & OOS LOSS FORENSICS SIMULATOR")
    print(f"   Evaluation Window: {START_EVAL} to {END_EVAL}")
    print(f"   In-Sample:         {START_EVAL} to {SPLIT_CUTOFF}")
    print(f"   Purge Embargo:     Dec 25 - Dec 31, 2025 (7-Day Air Gap)")
    print(f"   100% Pure OOS:     {OOS_START} to {END_EVAL}")
    print("=" * 90)

    feat_path = PROJECT_ROOT / "data" / "processed" / "xauusd_unified_features.parquet"
    df = pd.read_parquet(feat_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    mask = (df["time"] >= START_EVAL) & (df["time"] <= END_EVAL)
    test_df = df[mask].copy().reset_index(drop=True)
    N = len(test_df)
    print(f"Loaded {N:,} M15 bars for the 1-year evaluation period.")

    times = test_df["time"].values
    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr_15"].values
    vwaps = test_df["dist_daily_vwap"].values
    rsis = test_df["rsi_14"].values
    sessions = test_df["session"].values
    dist_ema200s = test_df["dist_ema_200"].values

    p_m1_up = test_df["p_m1_up"].values
    p_m1_dn = test_df["p_m1_dn"].values
    p_sm1_up = test_df["p_sm1_up"].values
    p_sm1_dn = test_df["p_sm1_dn"].values
    p_m3 = test_df["p_m3"].values

    blocked_long = test_df["blocked_long"].values
    blocked_short = test_df["blocked_short"].values

    hours_utc = pd.to_datetime(times).hour.values
    days_of_week = pd.to_datetime(times).day_name().values

    trades = []
    trade_id = 1

    # =========================================================================
    # 1. ENGINE 1: M1+M3 CORE MOMENTUM
    # =========================================================================
    print("Simulating M1+M3 Core Momentum...")
    last_exit_m1 = -1
    sl_mult_m1 = 1.2
    tp_mult_m1 = 2.5
    sl_buffer_m1 = 5.0  # $5.00 / 50 pips buffer
    max_hold_m1 = 16    # 4 hours

    for i in range(N - 1):
        if i <= last_exit_m1:
            continue

        h_utc = hours_utc[i]
        dow = pd.to_datetime(times[i]).dayofweek
        if (dow == 4 and h_utc >= 21) or dow == 5 or (dow == 6 and h_utc < 22):
            continue

        sig = None
        if p_m1_up[i] >= 0.38 and p_m3[i] >= 0.45 and not blocked_long[i]:
            sig = "BUY"
        elif p_m1_dn[i] >= 0.38 and p_m3[i] >= 0.45 and not blocked_short[i]:
            sig = "SELL"

        if sig is None:
            continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 5.0
        sl_dist = (sl_mult_m1 * atr_val) + sl_buffer_m1
        tp_dist = tp_mult_m1 * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None
        exit_reason = None
        exit_idx = None

        mfe = 0.0
        mae = 0.0

        for k in range(entry_idx, min(entry_idx + max_hold_m1, N)):
            h_k = highs[k]
            l_k = lows[k]
            c_k = closes[k]

            if sig == "BUY":
                favorable = h_k - entry_p
                adverse = entry_p - l_k
            else:
                favorable = entry_p - l_k
                adverse = h_k - entry_p

            if favorable > mfe: mfe = favorable
            if adverse > mae: mae = adverse

            if sig == "BUY":
                if l_k <= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h_k >= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h_k >= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l_k <= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_m1 - 1, N - 1)
            exit_p = closes[exit_idx]
            exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
        pnl_r = pnl_pips / sl_dist
        pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

        mfe_r = mfe / sl_dist
        mae_r = mae / sl_dist

        # Failure mode classification
        if exit_reason == "SL":
            if mfe_r >= 1.0:
                failure_mode = "ROUND_TRIP_REVERSAL_1R"
            elif mfe_r >= 0.5:
                failure_mode = "ROUND_TRIP_REVERSAL_HALF_R"
            else:
                failure_mode = "IMMEDIATE_DIRECTIONAL_FAIL"
        elif exit_reason == "EXPIRY":
            failure_mode = "EXPIRY_WIN" if pnl_pips > 0 else "EXPIRY_LOSS"
        else:
            failure_mode = "FULL_WIN"

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)

        is_is = (entry_dt <= SPLIT_CUTOFF)
        is_emb = (entry_dt > SPLIT_CUTOFF) & (entry_dt < OOS_START)
        is_oos = (entry_dt >= OOS_START)

        trades.append({
            "trade_id": trade_id,
            "strategy": "M1_M3_MOMENTUM",
            "direction": sig,
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist,
            "tp_pips": tp_dist,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "exit_reason": exit_reason,
            "failure_mode": failure_mode,
            "bars_held": exit_idx - entry_idx + 1,
            "mae_pips": mae,
            "mfe_pips": mfe,
            "mae_r": mae_r,
            "mfe_r": mfe_r,
            "entry_hour": hours_utc[entry_idx],
            "entry_day": days_of_week[entry_idx],
            "entry_session": sessions[entry_idx],
            "entry_atr": atr_val,
            "entry_vwap": vwaps[entry_idx],
            "entry_rsi": rsis[entry_idx],
            "entry_p_alpha": p_m1_up[i] if sig == "BUY" else p_m1_dn[i],
            "entry_p_m3": p_m3[i],
            "is_in_sample": is_is,
            "is_embargo": is_emb,
            "is_oos": is_oos,
            "period": "IN_SAMPLE" if is_is else ("EMBARGO" if is_emb else "OUT_OF_SAMPLE")
        })
        trade_id += 1
        last_exit_m1 = exit_idx + 1

    # =========================================================================
    # 2. ENGINE 2: SM1 SWING ALPHA (SCENARIO 3 OPTIMIZED)
    # =========================================================================
    print("Simulating SM1 Swing Alpha (Scenario 3 Optimized)...")
    last_exit_sm = -1
    sl_mult_sm = 1.0
    tp_mult_sm = 3.0
    sl_buffer_sm = 5.0
    max_hold_sm = 48  # 12 hours

    for i in range(N - 1):
        if i <= last_exit_sm:
            continue

        h_utc = hours_utc[i]
        dow = pd.to_datetime(times[i]).dayofweek
        if (dow == 4 and h_utc >= 21) or dow == 5 or (dow == 6 and h_utc < 22):
            continue

        # Scenario 3: News & Fix Blackout (13:00 - 16:00 UTC)
        if h_utc in [13, 14, 15]:
            continue

        sig = None
        # Bounded VWAP Discount
        if (p_sm1_up[i] >= 0.33) and (p_m3[i] >= 0.15) and not blocked_long[i] and (-1.5 <= vwaps[i] <= 0.30) and (rsis[i] < 48):
            sig = "BUY"
        elif (p_sm1_dn[i] >= 0.33) and (p_m3[i] >= 0.15) and not blocked_short[i] and (-0.30 <= vwaps[i] <= 1.5) and (rsis[i] > 52):
            sig = "SELL"

        if sig is None:
            continue

        entry_idx = i + 1
        entry_p = opens[entry_idx]
        atr_val = atrs[i] if atrs[i] > 0 else 5.0
        sl_dist = (sl_mult_sm * atr_val) + sl_buffer_sm
        tp_dist = tp_mult_sm * atr_val

        sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
        tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

        exit_p = None
        exit_reason = None
        exit_idx = None

        mfe = 0.0
        mae = 0.0

        for k in range(entry_idx, min(entry_idx + max_hold_sm, N)):
            h_k = highs[k]
            l_k = lows[k]
            c_k = closes[k]

            if sig == "BUY":
                favorable = h_k - entry_p
                adverse = entry_p - l_k
            else:
                favorable = entry_p - l_k
                adverse = h_k - entry_p

            if favorable > mfe: mfe = favorable
            if adverse > mae: mae = adverse

            if sig == "BUY":
                if l_k <= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif h_k >= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break
            else:
                if h_k >= sl_p:
                    exit_p = sl_p; exit_reason = "SL"; exit_idx = k; break
                elif l_k <= tp_p:
                    exit_p = tp_p; exit_reason = "TP"; exit_idx = k; break

        if exit_p is None:
            exit_idx = min(entry_idx + max_hold_sm - 1, N - 1)
            exit_p = closes[exit_idx]
            exit_reason = "EXPIRY"

        pnl_pips = (exit_p - entry_p) if sig == "BUY" else (entry_p - exit_p)
        pnl_r = pnl_pips / sl_dist
        pnl_dollar = pnl_r * (CAPITAL_BASE * RISK_PCT)

        mfe_r = mfe / sl_dist
        mae_r = mae / sl_dist

        if exit_reason == "SL":
            if mfe_r >= 1.0:
                failure_mode = "ROUND_TRIP_REVERSAL_1R"
            elif mfe_r >= 0.5:
                failure_mode = "ROUND_TRIP_REVERSAL_HALF_R"
            else:
                failure_mode = "IMMEDIATE_DIRECTIONAL_FAIL"
        elif exit_reason == "EXPIRY":
            failure_mode = "EXPIRY_WIN" if pnl_pips > 0 else "EXPIRY_LOSS"
        else:
            failure_mode = "FULL_WIN"

        entry_dt = pd.to_datetime(times[entry_idx], utc=True)
        exit_dt = pd.to_datetime(times[exit_idx], utc=True)

        is_is = (entry_dt <= SPLIT_CUTOFF)
        is_emb = (entry_dt > SPLIT_CUTOFF) & (entry_dt < OOS_START)
        is_oos = (entry_dt >= OOS_START)

        trades.append({
            "trade_id": trade_id,
            "strategy": "SM1_SWING_ALPHA",
            "direction": sig,
            "entry_time": entry_dt,
            "exit_time": exit_dt,
            "entry_price": entry_p,
            "exit_price": exit_p,
            "sl_price": sl_p,
            "tp_price": tp_p,
            "sl_pips": sl_dist,
            "tp_pips": tp_dist,
            "pnl_pips": pnl_pips,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "exit_reason": exit_reason,
            "failure_mode": failure_mode,
            "bars_held": exit_idx - entry_idx + 1,
            "mae_pips": mae,
            "mfe_pips": mfe,
            "mae_r": mae_r,
            "mfe_r": mfe_r,
            "entry_hour": hours_utc[entry_idx],
            "entry_day": days_of_week[entry_idx],
            "entry_session": sessions[entry_idx],
            "entry_atr": atr_val,
            "entry_vwap": vwaps[entry_idx],
            "entry_rsi": rsis[entry_idx],
            "entry_p_alpha": p_sm1_up[i] if sig == "BUY" else p_sm1_dn[i],
            "entry_p_m3": p_m3[i],
            "is_in_sample": is_is,
            "is_embargo": is_emb,
            "is_oos": is_oos,
            "period": "IN_SAMPLE" if is_is else ("EMBARGO" if is_emb else "OUT_OF_SAMPLE")
        })
        trade_id += 1
        last_exit_sm = exit_idx + 1

    trades_df = pd.DataFrame(trades)
    csv_path = PROJECT_ROOT / "research" / "xauusd_1year_forensic_trades.csv"
    trades_df.to_csv(csv_path, index=False)
    print(f"\n✅ Total simulated trades: {len(trades_df)}")
    print(f"Saved complete forensic trade log to: {csv_path}")

    return trades_df

if __name__ == "__main__":
    run_simulation()
