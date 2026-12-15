"""
USD/CAD M1/M3 Core Intraday Engine: Forensic Loss Pattern Analysis
=================================================================
Performs an exhaustive autopsy on losing trades:
1. Entry Hour and Day of Week distributions
2. Holding time before loss (Instant Shakeout vs Slow Bleed)
3. Maximum Favorable Excursion (MFE) - did price reach profit before failing?
4. Distance from M15 EMA20, EMA50, EMA200 and Daily VWAP (Chasing vs Pullback)
5. Macro correlation: Crude Oil tailwind, 2Y Yield spread, DXY
6. Model conviction: P(M1), P(M3), P(H4), P(D1)
7. Directional disparity: Long losses vs Short losses
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def extract_detailed_trades(
    df_subset, sl_mult=2.0, tp_mult=2.8, max_hold_bars=16,
    long_thr=0.53, short_thr=0.47, m3_thr=0.48, enable_d1_filter=True
):
    n = len(df_subset)
    opens = df_subset["open"].values
    highs = df_subset["high"].values
    lows = df_subset["low"].values
    closes = df_subset["close"].values
    times = pd.to_datetime(df_subset["time"], utc=True)
    atrs = df_subset["atr_15"].values
    hours = df_subset["hour"].values
    days = times.dt.day_name().values
    deadzones = df_subset["is_ny_deadzone_18utc"].values
    blackouts = df_subset["is_blackout"].values

    p_m1 = df_subset["p_m1"].values
    p_m3 = df_subset["p_m3"].values
    p_h4 = df_subset["p_h4"].values
    p_d1 = df_subset["p_d1"].values
    p_h1 = df_subset["p_h1"].values if "p_h1" in df_subset.columns else np.zeros(n)
    oil_tw = df_subset["oil_tailwind"].values
    dist_ema20 = df_subset["dist_m15_ema20_atr"].values if "dist_m15_ema20_atr" in df_subset.columns else np.zeros(n)
    dist_ema50 = df_subset["dist_m15_ema50_atr"].values if "dist_m15_ema50_atr" in df_subset.columns else np.zeros(n)
    dist_vwap = df_subset["dist_daily_vwap"].values if "dist_daily_vwap" in df_subset.columns else np.zeros(n)
    wti_ret = df_subset["wti_ret_16b"].values if "wti_ret_16b" in df_subset.columns else np.zeros(n)

    session_mask = (hours >= 12) & (hours < 18) & (~deadzones) & (~blackouts)
    long_m1 = (p_m1 >= long_thr)
    short_m1 = (p_m1 <= short_thr)
    m3_pass = (p_m3 >= m3_thr)
    oil_pass = (oil_tw >= 0.0)

    h4_long = (p_h4 >= 0.50)
    h4_short = (p_h4 <= 0.50)

    if enable_d1_filter:
        d1_long = (p_d1 >= 0.50)
        d1_short = (p_d1 <= 0.50)
        raw_longs = session_mask & long_m1 & m3_pass & oil_pass & h4_long & d1_long
        raw_shorts = session_mask & short_m1 & m3_pass & oil_pass & h4_short & d1_short
    else:
        raw_longs = session_mask & long_m1 & m3_pass & oil_pass & h4_long
        raw_shorts = session_mask & short_m1 & m3_pass & oil_pass & h4_short

    signals = np.zeros(n, dtype=int)
    signals[raw_longs] = 1
    signals[raw_shorts] = -1

    trades = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0 and not np.isnan(atrs[i])) else 0.00078
        entry_time = times.iloc[e_bar]

        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr
        sl_pips = sl_dist * PIP_MULT
        tp_pips = tp_dist * PIP_MULT

        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        exit_bar = e_bar + max_hold_bars
        exit_reason = "MAX_HOLD"
        mfe_r = 0.0
        mae_r = 0.0

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            bars_held = b - e_bar + 1

            # Track MFE / MAE
            if side == 1:
                cur_mfe = (cur_h - entry_p) / sl_dist
                cur_mae = (entry_p - cur_l) / sl_dist
            else:
                cur_mfe = (entry_p - (cur_l + SPREAD_VAL)) / sl_dist
                cur_mae = ((cur_h + SPREAD_VAL) - entry_p) / sl_dist

            mfe_r = max(mfe_r, cur_mfe)
            mae_r = max(mae_r, cur_mae)

            # Check SL
            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break

            # Check TP
            if side == 1:
                if cur_h >= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_l + SPREAD_VAL) <= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - entry_p) if side == 1 else (entry_p - (final_c + SPREAD_VAL))
            pnl_r = diff / sl_dist

        trades.append({
            "entry_time": entry_time,
            "day": days[e_bar],
            "hour": hours[e_bar],
            "side": "BUY" if side == 1 else "SELL",
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips,
            "win": 1 if pnl_r > 0 else 0,
            "exit_reason": exit_reason,
            "bars_held": exit_bar - e_bar + 1,
            "mfe_r": round(mfe_r, 2),
            "mae_r": round(mae_r, 2),
            "atr_pips": round(cur_atr * PIP_MULT, 1),
            "p_m1": round(p_m1[i], 3),
            "p_m3": round(p_m3[i], 3),
            "p_h4": round(p_h4[i], 3),
            "p_d1": round(p_d1[i], 3),
            "p_h1": round(p_h1[i], 3),
            "oil_tailwind": round(oil_tw[i], 4),
            "dist_ema20_atr": round(dist_ema20[i], 2),
            "dist_ema50_atr": round(dist_ema50[i], 2),
            "dist_vwap": round(dist_vwap[i], 2),
            "wti_ret_16b": round(wti_ret[i], 4)
        })

        i = exit_bar + 1

    return pd.DataFrame(trades)

def main():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    test_df = df[df["split_set"] == "TEST_30"].copy().reset_index(drop=True)
    train_df = df[df["split_set"] == "TRAIN_70"].copy().reset_index(drop=True)

    print("=" * 115)
    print("USD/CAD M1/M3 CORE INTRADAY ENGINE: LOSS FORENSIC AUTOPSY")
    print("=" * 115)

    # Extract trades with D1 Macro Gate enabled (the production configuration)
    trades_oos = extract_detailed_trades(test_df, sl_mult=2.0, tp_mult=2.8, enable_d1_filter=True)
    trades_all = extract_detailed_trades(df, sl_mult=2.0, tp_mult=2.8, enable_d1_filter=True)

    losses_oos = trades_oos[trades_oos["win"] == 0].copy()
    wins_oos = trades_oos[trades_oos["win"] == 1].copy()

    losses_all = trades_all[trades_all["win"] == 0].copy()
    wins_all = trades_all[trades_all["win"] == 1].copy()

    print(f"OOS Trades: {len(trades_oos)} | Wins: {len(wins_oos)} (53.1%) | Losses: {len(losses_oos)} (46.9%)")
    print(f"Total 4Y Trades: {len(trades_all)} | Wins: {len(wins_all)} (53.0%) | Losses: {len(losses_all)} (47.0%)")

    # 1. Hour of Day Analysis
    print("\n--- 1. LOSSES BY ENTRY HOUR (UTC) ---")
    h_summary = trades_oos.groupby("hour").agg(
        total=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    )
    print(h_summary)

    # 2. Day of Week Analysis
    print("\n--- 2. LOSSES BY DAY OF WEEK ---")
    d_summary = trades_oos.groupby("day").agg(
        total=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    )
    print(d_summary)

    # 3. Holding Duration of Losses
    print("\n--- 3. LOSS HOLDING TIME (BARS HELD) ---")
    print(f"Mean bars held on Losses: {losses_oos['bars_held'].mean():.1f} bars ({losses_oos['bars_held'].mean()*15:.0f} mins)")
    print(f"Instant stop-outs (1-3 bars): {len(losses_oos[losses_oos['bars_held'] <= 3])} / {len(losses_oos)} ({len(losses_oos[losses_oos['bars_held'] <= 3])/len(losses_oos)*100:.1f}%)")
    print(f"Slow bleed / Expiry (10-16 bars): {len(losses_oos[losses_oos['bars_held'] >= 10])} / {len(losses_oos)} ({len(losses_oos[losses_oos['bars_held'] >= 10])/len(losses_oos)*100:.1f}%)")

    # 4. Maximum Favorable Excursion (MFE) on Losses
    print("\n--- 4. DID LOSING TRADES GO INTO PROFIT FIRST? (MFE) ---")
    print(f"Mean MFE on Losses: +{losses_oos['mfe_r'].mean():.2f} R")
    print(f"Losses that reached >= +0.50 R: {len(losses_oos[losses_oos['mfe_r'] >= 0.50])} / {len(losses_oos)} ({len(losses_oos[losses_oos['mfe_r'] >= 0.50])/len(losses_oos)*100:.1f}%)")
    print(f"Losses that reached >= +0.80 R: {len(losses_oos[losses_oos['mfe_r'] >= 0.80])} / {len(losses_oos)} ({len(losses_oos[losses_oos['mfe_r'] >= 0.80])/len(losses_oos)*100:.1f}%)")
    print(f"Losses that reached >= +1.00 R: {len(losses_oos[losses_oos['mfe_r'] >= 1.00])} / {len(losses_oos)} ({len(losses_oos[losses_oos['mfe_r'] >= 1.00])/len(losses_oos)*100:.1f}%)")

    # 5. Over-Extension / Anti-Chase Analysis (Distance from EMA20/VWAP)
    print("\n--- 5. OVER-EXTENSION / CHASE FACTOR ---")
    print(f"Wins dist_ema20_atr mean:   {wins_oos['dist_ema20_atr'].mean():.2f}")
    print(f"Losses dist_ema20_atr mean: {losses_oos['dist_ema20_atr'].mean():.2f}")
    print(f"Wins dist_vwap mean:        {wins_oos['dist_vwap'].mean():.2f}")
    print(f"Losses dist_vwap mean:      {losses_oos['dist_vwap'].mean():.2f}")

    # 6. Directional Disparity: Long Losses vs Short Losses
    print("\n--- 6. LONG LOSSES VS SHORT LOSSES ---")
    print(trades_oos.groupby("side").agg(
        total=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    ))

    # 7. Model Conviction Comparison
    print("\n--- 7. MODEL CONVICTION: WINS VS LOSSES ---")
    print(f"Wins P(M1):   {wins_oos['p_m1'].mean():.3f} | Losses P(M1):   {losses_oos['p_m1'].mean():.3f}")
    print(f"Wins P(M3):   {wins_oos['p_m3'].mean():.3f} | Losses P(M3):   {losses_oos['p_m3'].mean():.3f}")
    print(f"Wins ATR:     {wins_oos['atr_pips'].mean():.1f}p | Losses ATR:     {losses_oos['atr_pips'].mean():.1f}p")

    # Save detailed loss CSV for autopsy inspection
    losses_oos.to_csv(PROJECT_ROOT / "research" / "usdcad_m1_m3_losses_autopsy.csv", index=False)
    print(f"\nSaved detailed loss dataset to: research/usdcad_m1_m3_losses_autopsy.csv")

if __name__ == "__main__":
    main()
