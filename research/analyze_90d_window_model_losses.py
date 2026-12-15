"""
Forensic Autopsy: 43% Losing Trades of the 90-Day Window Model (USD/CAD)
========================================================================
Analyzes the 36 losing trades out of 84 total out-of-sample trades:
1. Hourly & Day-of-Week breakdown
2. Directional breakdown (BUY losses vs SELL losses)
3. MFE (Maximum Favorable Excursion) - how far did they go into profit?
4. Holding duration & Stop-out velocity (Fast shakeouts vs Slow bleed)
5. Over-extension & Chasing factors (dist_ema20, dist_ema50, dist_vwap)
6. Macro & Commodity concordance (WTI crude oil tailwind, yield spread)
7. Model conviction levels P(M1), P(M3), P(H4), P(D1)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def extract_detailed_90d_trades():
    data_path = PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet"
    df = pd.read_parquet(data_path)

    # Load 90d window models
    m1_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M1.joblib")
    m3_bundle = joblib.load(PROJECT_ROOT / "models" / "live" / "USDCAD_M3.joblib")

    clf_m1 = m1_bundle["model"]
    m1_features = m1_bundle["feature_cols"]

    clf_m3 = m3_bundle["model"]
    m3_features = m3_bundle["feature_cols"]

    # Filter strictly to trading window: Hours 12, 13, 15, 16, 17 (Excluding H14 and H18+)
    window_mask = df["hour"].isin([12, 13, 15, 16, 17]) & (~df["is_blackout"]) & (~df["is_ny_deadzone_18utc"])
    test_df = df[(df["split_set"] == "TEST_30") & window_mask].copy().reset_index(drop=True)

    # Generate M1 probabilities
    p_m1 = clf_m1.predict_proba(test_df[m1_features].values)[:, 1]
    test_df["p_m1"] = p_m1
    test_df["m1_conviction"] = np.abs(p_m1 - 0.50)
    test_df["m1_direction"] = np.where(p_m1 >= 0.50, 1, -1)
    test_df["oil_tailwind"] = test_df["m1_direction"] * (-test_df["wti_ret_16b"])
    test_df["gold_tailwind"] = test_df["m1_direction"] * (-test_df["gold_ret_16b"])
    test_df["rate_spread_tailwind"] = test_df["m1_direction"] * test_df["us_ca_2y_chg_4b"]
    test_df["usd_leg_tailwind"] = test_df["m1_direction"] * test_df["usd_ex_cad_ret_4b"]
    test_df["driver_concordance"] = test_df["m1_direction"] * test_df["cad_vs_usd_driver"]
    test_df["anti_chase_dist_ema20"] = -test_df["m1_direction"] * test_df["dist_m15_ema20_atr"]
    test_df["anti_chase_dist_ema50"] = -test_df["m1_direction"] * test_df["dist_m15_ema50_atr"]

    # Generate M3 probabilities
    p_m3 = clf_m3.predict_proba(test_df[m3_features].values)[:, 1]
    test_df["p_m3"] = p_m3

    p_h4 = test_df["p_h4"].values
    p_d1 = test_df["p_d1"].values
    oil_tw = test_df["oil_tailwind"].values

    sl_mult = 2.0
    tp_mult = 2.8
    max_hold_bars = 16
    long_thr = 0.54
    short_thr = 0.46
    m3_thr = 0.48
    min_short_oil_tw = 0.001

    raw_longs = (p_m1 >= long_thr) & (p_m3 >= m3_thr) & (oil_tw >= 0.0) & (p_h4 >= 0.50) & (p_d1 >= 0.50)
    raw_shorts = (p_m1 <= short_thr) & (p_m3 >= m3_thr) & (oil_tw >= min_short_oil_tw) & (p_h4 <= 0.50) & (p_d1 <= 0.50)

    n = len(test_df)
    signals = np.zeros(n, dtype=int)
    signals[raw_longs] = 1
    signals[raw_shorts] = -1

    opens = test_df["open"].values
    highs = test_df["high"].values
    lows = test_df["low"].values
    closes = test_df["close"].values
    atrs = test_df["atr_15"].values
    times = pd.to_datetime(test_df["time"], utc=True)
    days = times.dt.day_name().values
    hours = test_df["hour"].values
    dist_ema20 = test_df["dist_m15_ema20_atr"].values
    dist_ema50 = test_df["dist_m15_ema50_atr"].values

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

            if side == 1:
                cur_mfe = (cur_h - entry_p) / sl_dist
                cur_mae = (entry_p - cur_l) / sl_dist
            else:
                cur_mfe = (entry_p - (cur_l + SPREAD_VAL)) / sl_dist
                cur_mae = ((cur_h + SPREAD_VAL) - entry_p) / sl_dist

            mfe_r = max(mfe_r, cur_mfe)
            mae_r = max(mae_r, cur_mae)

            if side == 1:
                if cur_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif cur_h >= tp_p:
                    pnl_r = tp_mult / sl_mult
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (cur_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cur_l + SPREAD_VAL) <= tp_p:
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
            "oil_tailwind": round(oil_tw[i], 4),
            "dist_ema20_atr": round(dist_ema20[i], 2),
            "dist_ema50_atr": round(dist_ema50[i], 2),
        })

        i = exit_bar + 1

    return pd.DataFrame(trades)

def main():
    tdf = extract_detailed_90d_trades()
    total = len(tdf)
    wins = tdf[tdf["win"] == 1].copy()
    losses = tdf[tdf["win"] == 0].copy()

    print("=" * 105)
    print(f"90-DAY WINDOW MODEL: FORENSIC LOSS AUTOPSY (1.22-YEAR OUT-OF-SAMPLE)")
    print(f"Total Trades: {total} | Wins: {len(wins)} (57.1%) | Losses: {len(losses)} (42.9%)")
    print(f"Total Net Return: +{tdf['net_r'].sum():.2f} R (+{tdf['pips'].sum():.1f} pips) | Profit Factor: {round(wins['net_r'].sum() / abs(losses['net_r'].sum()), 2)}")
    print("=" * 105)

    # 1. Losses by Side
    print("\n--- 1. LOSSES BY TRADE DIRECTION ---")
    side_sum = tdf.groupby("side").agg(
        trades=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2)),
        net_pips=("pips", lambda x: round(x.sum(), 1))
    )
    print(side_sum)

    # 2. Losses by Entry Hour
    print("\n--- 2. LOSSES BY ENTRY HOUR (UTC) ---")
    hour_sum = tdf.groupby("hour").agg(
        trades=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    )
    print(hour_sum)

    # 3. Losses by Day of Week
    print("\n--- 3. LOSSES BY DAY OF WEEK ---")
    day_sum = tdf.groupby("day").agg(
        trades=("win", "count"),
        wins=("win", lambda x: (x == 1).sum()),
        losses=("win", lambda x: (x == 0).sum()),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    )
    print(day_sum)

    # 4. Holding Duration & Exit Reasons
    print("\n--- 4. LOSS EXIT REASONS & DURATION ---")
    print(losses["exit_reason"].value_counts())
    print(f"Mean bars held on Losses: {losses['bars_held'].mean():.1f} bars ({losses['bars_held'].mean()*15:.0f} mins)")
    print(f"Fast Stop-Outs (1-3 bars): {len(losses[losses['bars_held'] <= 3])} / {len(losses)} ({len(losses[losses['bars_held'] <= 3])/len(losses)*100:.1f}%)")
    print(f"Full Max-Hold Expiry (16 bars): {len(losses[losses['bars_held'] == 16])} / {len(losses)} ({len(losses[losses['bars_held'] == 16])/len(losses)*100:.1f}%)")

    # 5. MFE Analysis
    print("\n--- 5. MAXIMUM FAVORABLE EXCURSION (MFE) ON LOSSES ---")
    print(f"Mean MFE on Losses: +{losses['mfe_r'].mean():.2f} R")
    print(f"Losses with MFE < +0.30 R (Immediate Reversals): {len(losses[losses['mfe_r'] < 0.30])} / {len(losses)} ({len(losses[losses['mfe_r'] < 0.30])/len(losses)*100:.1f}%)")
    print(f"Losses with MFE >= +0.50 R: {len(losses[losses['mfe_r'] >= 0.50])} / {len(losses)} ({len(losses[losses['mfe_r'] >= 0.50])/len(losses)*100:.1f}%)")
    print(f"Losses with MFE >= +1.00 R: {len(losses[losses['mfe_r'] >= 1.00])} / {len(losses)} ({len(losses[losses['mfe_r'] >= 1.00])/len(losses)*100:.1f}%)")

    # 6. Chasing vs Pullback (Distance from EMA20)
    print("\n--- 6. DISTANCE FROM M15 EMA20 AT ENTRY ---")
    print(f"Wins mean dist_ema20_atr:   {wins['dist_ema20_atr'].mean():.2f}")
    print(f"Losses mean dist_ema20_atr: {losses['dist_ema20_atr'].mean():.2f}")

    # Overextended threshold test
    # If BUY and dist_ema20 > +1.0 ATR (chasing high), or SELL and dist_ema20 < -1.0 ATR (chasing low)
    tdf["is_extended"] = (
        ((tdf["side"] == "BUY") & (tdf["dist_ema20_atr"] > 0.8)) |
        ((tdf["side"] == "SELL") & (tdf["dist_ema20_atr"] < -0.8))
    )
    print("\nTrades by Price Extension (>0.8 ATR stretch from EMA20):")
    print(tdf.groupby("is_extended").agg(
        trades=("win", "count"),
        wr=("win", lambda x: round(x.mean() * 100, 1)),
        net_r=("net_r", lambda x: round(x.sum(), 2))
    ))

    # 7. Model Conviction
    print("\n--- 7. MODEL CONVICTION METRICS ---")
    print(f"Wins P(M1):   {wins['p_m1'].mean():.3f} | Losses P(M1):   {losses['p_m1'].mean():.3f}")
    print(f"Wins P(M3):   {wins['p_m3'].mean():.3f} | Losses P(M3):   {losses['p_m3'].mean():.3f}")
    print(f"Wins ATR:     {wins['atr_pips'].mean():.1f}p | Losses ATR:     {losses['atr_pips'].mean():.1f}p")

    # Save detailed loss CSV
    out_csv = PROJECT_ROOT / "research" / "usdcad_90d_losses_autopsy.csv"
    losses.to_csv(out_csv, index=False)
    print(f"\nSaved detailed 36-loss dataset to: {out_csv}")

if __name__ == "__main__":
    main()
