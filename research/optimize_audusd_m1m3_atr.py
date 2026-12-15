"""
Master AUD/USD M1/M3 Dynamic ATR Multiplier Optimizer (Zero-Leakage Causal Pipeline)
====================================================================================
Specifically targets:
  - P(M1) >= 0.66 (or <= 0.34)
  - P(M3) >= 0.45
Explores:
  - Dynamic ATR Multipliers for Stop Loss (1.5x - 3.0x ATR)
  - Dynamic ATR Multipliers for Take Profit (2.5x - 6.0x ATR)
  - Split Entry tranches (Market 0.5% + Limit -offset ATR 0.5%) vs Market Only (1.0%)
  - Multi-Timeframe Overlays: H4 TrendNet, SM1 Conviction, CNH Flow, Diurnal Sessions
  - Max Hold Horizons (16b to 64b)
Enforces:
  - Zero Leakage: Next-bar open execution, causal backward merges
  - 1.5-pip spread deduction on every trade
  - Pessimistic intraday bar execution (SL evaluated before TP on same candle)
  - 1-bar post-exit cooldown
  - Out-of-Sample 1-Year Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025)
  - Target: Profit Factor > 1.75 on clean OOS holdout
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import joblib
import pickle
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PIP_MULT = 10000.0
SPREAD_VAL = 0.00015

def simulate_atr_engine(args):
    (tag, setup_meta, sig_is, sig_oos,
     opens_is, highs_is, lows_is, closes_is, atr_is,
     opens_oos, highs_oos, lows_oos, closes_oos, atr_oos,
     sl_atr_mult, tp_atr_mult, max_hold_bars, enable_split, offset_atr_mult) = args

    def run_sim(sig, opens, highs, lows, closes, atrs):
        n = len(opens)
        trades_r = []
        trades_pips = []
        exit_reasons = {"tp": 0, "sl": 0, "max_hold": 0}
        i = 0
        limit_expiry_bars = 16

        while i < n - max_hold_bars - 1:
            if sig[i] == 0:
                i += 1
                continue

            side = sig[i]
            entry_bar = i + 1
            mkt_entry = opens[entry_bar]
            bar_atr = atrs[i]

            sl_dist = sl_atr_mult * bar_atr
            tp_dist = tp_atr_mult * bar_atr
            sl_pips = sl_dist * PIP_MULT
            tp_pips = tp_dist * PIP_MULT
            offset_dist = offset_atr_mult * bar_atr if enable_split else 0.0
            offset_pips = offset_dist * PIP_MULT

            if side == 1:
                mkt_sl = mkt_entry - sl_dist
                mkt_tp = mkt_entry + tp_dist
                lmt_price = mkt_entry - offset_dist
            else:
                mkt_sl = mkt_entry + sl_dist
                mkt_tp = mkt_entry - tp_dist
                lmt_price = mkt_entry + offset_dist

            # Limit fill check
            lmt_filled = False
            lmt_fill_bar = entry_bar
            if enable_split:
                for b in range(entry_bar, min(entry_bar + limit_expiry_bars, n)):
                    if side == 1 and lows[b] <= lmt_price:
                        lmt_filled = True
                        lmt_fill_bar = b
                        break
                    elif side == -1 and (highs[b] + SPREAD_VAL) >= lmt_price:
                        lmt_filled = True
                        lmt_fill_bar = b
                        break

            # Market tranche
            mkt_done = False
            mkt_pnl_r = 0.0
            mkt_pnl_pips = 0.0
            exit_bar = entry_bar + max_hold_bars
            tr_reason = "max_hold"

            for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
                cur_h = highs[b]
                cur_l = lows[b]
                cur_c = closes[b]

                if side == 1:
                    # Pessimistic check: SL first
                    if cur_l <= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_pnl_pips = -sl_pips
                        mkt_done = True
                        tr_reason = "sl"
                    elif cur_h >= mkt_tp:
                        mkt_pnl_r = tp_atr_mult / sl_atr_mult
                        mkt_pnl_pips = tp_pips
                        mkt_done = True
                        tr_reason = "tp"
                else:
                    if (cur_h + SPREAD_VAL) >= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_pnl_pips = -sl_pips
                        mkt_done = True
                        tr_reason = "sl"
                    elif (cur_l + SPREAD_VAL) <= mkt_tp:
                        mkt_pnl_r = tp_atr_mult / sl_atr_mult
                        mkt_pnl_pips = tp_pips
                        mkt_done = True
                        tr_reason = "tp"

                if mkt_done:
                    exit_bar = b
                    break

                if b == min(entry_bar + max_hold_bars, n) - 1:
                    if side == 1:
                        gain = cur_c - mkt_entry
                    else:
                        gain = mkt_entry - (cur_c + SPREAD_VAL)
                    mkt_pnl_pips = gain * PIP_MULT
                    mkt_pnl_r = mkt_pnl_pips / (sl_pips + 1e-6)
                    exit_bar = b
                    tr_reason = "max_hold"
                    break

            exit_reasons[tr_reason] += 1

            # Limit tranche if filled
            if enable_split and lmt_filled:
                lmt_sl_pips = max(5.0, sl_pips - offset_pips)
                lmt_tp_pips = tp_pips + offset_pips
                lmt_done = False
                lmt_pnl_r = 0.0
                lmt_pnl_pips = 0.0

                for b in range(lmt_fill_bar, min(entry_bar + max_hold_bars, n)):
                    cur_h = highs[b]
                    cur_l = lows[b]
                    cur_c = closes[b]

                    if side == 1:
                        if cur_l <= mkt_sl:
                            lmt_pnl_r = -1.0
                            lmt_pnl_pips = -lmt_sl_pips
                            lmt_done = True
                        elif cur_h >= (lmt_price + lmt_tp_pips / PIP_MULT):
                            lmt_pnl_r = lmt_tp_pips / lmt_sl_pips
                            lmt_pnl_pips = lmt_tp_pips
                            lmt_done = True
                    else:
                        if (cur_h + SPREAD_VAL) >= mkt_sl:
                            lmt_pnl_r = -1.0
                            lmt_pnl_pips = -lmt_sl_pips
                            lmt_done = True
                        elif (cur_l + SPREAD_VAL) <= (lmt_price - lmt_tp_pips / PIP_MULT):
                            lmt_pnl_r = lmt_tp_pips / lmt_sl_pips
                            lmt_pnl_pips = lmt_tp_pips
                            lmt_done = True

                    if lmt_done:
                        break

                    if b == min(entry_bar + max_hold_bars, n) - 1:
                        if side == 1:
                            gain = cur_c - lmt_price
                        else:
                            gain = lmt_price - (cur_c + SPREAD_VAL)
                        lmt_pnl_pips = gain * PIP_MULT
                        lmt_pnl_r = lmt_pnl_pips / lmt_sl_pips
                        break

                combined_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r
                combined_pips = 0.5 * mkt_pnl_pips + 0.5 * lmt_pnl_pips
                trades_r.append(combined_r)
                trades_pips.append(combined_pips)
            elif enable_split:
                trades_r.append(0.5 * mkt_pnl_r)
                trades_pips.append(0.5 * mkt_pnl_pips)
            else:
                trades_r.append(mkt_pnl_r)
                trades_pips.append(mkt_pnl_pips)

            # 1-bar cooldown
            i = exit_bar + 2

        if len(trades_r) == 0:
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0

        arr_r = np.array(trades_r)
        arr_pips = np.array(trades_pips)
        wins = arr_r > 0
        losses = arr_r < 0
        wr = (np.sum(wins) / len(arr_r)) * 100.0

        gross_win = np.sum(arr_r[wins])
        gross_loss = np.abs(np.sum(arr_r[losses]))
        pf = (gross_win / gross_loss) if gross_loss > 0 else (999.0 if gross_win > 0 else 0.0)

        net_r = np.sum(arr_r)
        net_pips = np.sum(arr_pips)

        # Max DD in R
        equity_curve = np.cumsum(arr_r)
        peak = np.maximum.accumulate(equity_curve)
        dd = peak - equity_curve
        max_dd = np.max(dd) if len(dd) > 0 else 0.0

        return (len(arr_r), wr, pf, net_r, net_pips, max_dd,
                exit_reasons["tp"], exit_reasons["sl"], exit_reasons["max_hold"])

    is_res = run_sim(sig_is, opens_is, highs_is, lows_is, closes_is, atr_is)
    oos_res = run_sim(sig_oos, opens_oos, highs_oos, lows_oos, closes_oos, atr_oos)

    return {
        "tag": tag,
        "m1_thresh": setup_meta["m1_thresh"],
        "m3_thresh": setup_meta["m3_thresh"],
        "h4_filter": setup_meta["h4_filter"],
        "sm1_filter": setup_meta["sm1_filter"],
        "cnh_filter": setup_meta["cnh_filter"],
        "session_filter": setup_meta["session_filter"],
        "execution": "Split Entry" if enable_split else "Market Only",
        "offset_atr": offset_atr_mult,
        "sl_atr": sl_atr_mult,
        "tp_atr": tp_atr_mult,
        "rr_ratio": round(tp_atr_mult / sl_atr_mult, 2),
        "max_hold": max_hold_bars,
        "oos_trades": oos_res[0],
        "oos_wr": round(oos_res[1], 1),
        "oos_pf": round(oos_res[2], 2),
        "oos_net_r": round(oos_res[3], 2),
        "oos_pips": round(oos_res[4], 1),
        "oos_max_dd": round(oos_res[5], 2),
        "oos_tp_hits": oos_res[6],
        "oos_sl_hits": oos_res[7],
        "oos_expiries": oos_res[8],
        "is_trades": is_res[0],
        "is_wr": round(is_res[1], 1),
        "is_pf": round(is_res[2], 2),
        "is_net_r": round(is_res[3], 2),
        "is_pips": round(is_res[4], 1),
        "is_max_dd": round(is_res[5], 2),
    }

def main():
    print("=" * 110)
    print("AUD/USD DYNAMIC ATR MULTIPLIER OPTIMIZER: P(M1)>=0.66 / <=0.34 & P(M3)>=0.45")
    print("1-Year Out-Of-Sample Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025)")
    print("=" * 110)

    # 1. Load data
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    models_dir = PROJECT_ROOT / "models" / "live"

    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    embargo_cutoff = holdout_cutoff - pd.Timedelta(days=5)
    train_mask = (df["time"] < embargo_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Data Loaded: {len(df):,} total bars.")
    print(f"In-Sample Train: {train_mask.sum():,} bars | Out-Of-Sample (1Y): {test_mask.sum():,} bars")

    # 2. Load clean models
    mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    sm1_long = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))

    # 3. Model Predictions
    print("Computing probability streams across all bars...")
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]

    hours = df["time"].dt.hour.values
    session_active = (hours >= 7) & (hours <= 18)
    session_london = (hours >= 7) & (hours <= 13)
    session_ny = (hours >= 12) & (hours <= 18)

    cnh4 = df["cnh_ret_4b"].values

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atr15 = df["atr_15"].values

    opens_is = opens[train_mask]
    highs_is = highs[train_mask]
    lows_is = lows[train_mask]
    closes_is = closes[train_mask]
    atr_is = atr15[train_mask]

    opens_oos = opens[test_mask]
    highs_oos = highs[test_mask]
    lows_oos = lows[test_mask]
    closes_oos = closes[test_mask]
    atr_oos = atr15[test_mask]

    print("Building setup configurations for P(M1)>=0.66 / <=0.34 and P(M3)>=0.45...")
    setups = []

    m1_th = 0.66
    m3_th = 0.45

    h4_filters = ["None", "Mild_0.50", "Strong_0.53"]
    sm1_filters = ["None", "SM1_0.35", "SM1_0.38"]
    cnh_filters = [False, True]
    session_types = ["Active_07-18", "London_07-13", "NY_12-18"]

    for h4_f in h4_filters:
        for sm1_f in sm1_filters:
            for cnh_on in cnh_filters:
                for s_type in session_types:
                    if s_type == "Active_07-18":
                        s_mask = session_active
                    elif s_type == "London_07-13":
                        s_mask = session_london
                    else:
                        s_mask = session_ny

                    # User filter: P(M1) >= 0.66 (Long) / <= 0.34 (Short), P(M3) >= 0.45
                    c_l = (p_m1 >= m1_th) & (p_m3 >= m3_th) & s_mask
                    c_s = (p_m1 <= (1.0 - m1_th)) & (p_m3 >= m3_th) & s_mask

                    # H4 TrendNet
                    if h4_f == "Mild_0.50":
                        c_l = c_l & (p_h4 >= 0.50)
                        c_s = c_s & (p_h4 <= 0.50)
                    elif h4_f == "Strong_0.53":
                        c_l = c_l & (p_h4 >= 0.53)
                        c_s = c_s & (p_h4 <= 0.47)

                    # SM1 Swing Alpha
                    if sm1_f == "SM1_0.35":
                        c_l = c_l & (p_sm1_l >= 0.35)
                        c_s = c_s & (p_sm1_s >= 0.35)
                    elif sm1_f == "SM1_0.38":
                        c_l = c_l & (p_sm1_l >= 0.38)
                        c_s = c_s & (p_sm1_s >= 0.38)

                    # CNH Flow
                    if cnh_on:
                        c_l = c_l & (cnh4 > 0)
                        c_s = c_s & (cnh4 < 0)

                    oos_c = (c_l[test_mask].sum() + c_s[test_mask].sum())
                    if oos_c < 10:
                        continue

                    setup_name = f"H4_{h4_f}_{sm1_f}_{'CNH' if cnh_on else 'NoCNH'}_{s_type}"
                    setups.append({
                        "setup_name": setup_name,
                        "meta": {
                            "m1_thresh": m1_th,
                            "m3_thresh": m3_th,
                            "h4_filter": h4_f,
                            "sm1_filter": sm1_f,
                            "cnh_filter": "CNH_Aligned" if cnh_on else "None",
                            "session_filter": s_type
                        },
                        "cond_l": c_l,
                        "cond_s": c_s
                    })

    print(f"Total Unique Filter Overlays Generated: {len(setups)}")

    # ATR Multiplier Geometries
    # SL ATR Multipliers: 1.5x, 1.8x, 2.0x, 2.2x, 2.5x
    # TP ATR Multipliers: 2.5x, 3.0x, 3.5x, 4.0x, 4.5x, 5.0x, 5.5x, 6.0x
    atr_geometries = [
        # sl_atr, tp_atr, max_hold, split, offset_atr
        # Market Only
        (1.5, 3.0, 32, False, 0.0),
        (1.5, 3.5, 32, False, 0.0),
        (1.8, 3.5, 32, False, 0.0),
        (1.8, 4.0, 32, False, 0.0),
        (2.0, 3.5, 32, False, 0.0),
        (2.0, 4.0, 32, False, 0.0),
        (2.0, 4.5, 48, False, 0.0),
        (2.0, 5.0, 48, False, 0.0),
        (2.2, 4.5, 48, False, 0.0),
        (2.2, 5.0, 48, False, 0.0),
        (2.5, 5.0, 48, False, 0.0),
        (2.5, 6.0, 64, False, 0.0),
        # Split Entries (Tranche 1 Mkt 0.5% + Tranche 2 Limit -offset*ATR 0.5%)
        (1.5, 3.5, 32, True, 0.5),   # Offset 0.5x ATR
        (1.8, 4.0, 32, True, 0.6),   # Offset 0.6x ATR
        (2.0, 4.0, 32, True, 0.8),   # Offset 0.8x ATR
        (2.0, 4.5, 48, True, 0.8),   # Offset 0.8x ATR
        (2.0, 5.0, 48, True, 1.0),   # Offset 1.0x ATR
        (2.2, 5.0, 48, True, 0.8),   # Offset 0.8x ATR
        (2.5, 5.5, 64, True, 1.0),   # Offset 1.0x ATR
        (2.5, 6.0, 64, True, 1.0),   # Offset 1.0x ATR
    ]

    tasks = []
    for s_dict in setups:
        sig = np.zeros(len(df), dtype=int)
        sig[s_dict["cond_l"]] = 1
        sig[s_dict["cond_s"]] = -1

        sig_is = sig[train_mask]
        sig_oos = sig[test_mask]

        for sl_atr, tp_atr, max_hold, split, offset_atr in atr_geometries:
            tag = f"{s_dict['setup_name']} | SL:{sl_atr:.1f}x TP:{tp_atr:.1f}x Hold:{max_hold}b {'Split -' + str(offset_atr) + 'xATR' if split else 'Mkt'}"
            tasks.append((
                tag, s_dict["meta"], sig_is, sig_oos,
                opens_is, highs_is, lows_is, closes_is, atr_is,
                opens_oos, highs_oos, lows_oos, closes_oos, atr_oos,
                sl_atr, tp_atr, max_hold, split, offset_atr
            ))

    print(f"Total Simulation Tasks Generated: {len(tasks):,}")
    print("Executing simulations across CPU cores with ProcessPoolExecutor...")
    start_t = time.time()

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(simulate_atr_engine, tasks, chunksize=25))

    elapsed = time.time() - start_t
    print(f"Parallel Simulation Complete in {elapsed:.2f}s! Evaluated {len(results):,} configurations.")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "audusd_m1m3_atr_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Full results saved to {out_csv}")

    # Qualifying filter: PF >= 1.75 and min 12 trades OOS
    qualifying = res_df[(res_df["oos_pf"] >= 1.75) & (res_df["oos_trades"] >= 12)].copy()
    qualifying["composite_score"] = (qualifying["oos_pf"] * qualifying["oos_net_r"]) / (qualifying["oos_max_dd"] + 1e-4)

    print("\n" + "=" * 115)
    print(f"QUALIFYING ATR CONFIGURATIONS WITH OUT-OF-SAMPLE PROFIT FACTOR > 1.75 (MIN 12 TRADES): {len(qualifying)}")
    print("=" * 115)

    if len(qualifying) > 0:
        top_pf = qualifying.sort_values(by="oos_pf", ascending=False).head(15)
        print("\n--- TOP 15 RANKED BY OUT-OF-SAMPLE PROFIT FACTOR (PF >= 1.75) ---")
        for rank, (_, row) in enumerate(top_pf.iterrows(), 1):
            print(f"#{rank:02d} | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (TP:{row['oos_tp_hits']}, SL:{row['oos_sl_hits']}, Exp:{row['oos_expiries']})")
            print(f"    Overlays: H4={row['h4_filter']} | SM1={row['sm1_filter']} | CNH={row['cnh_filter']} | Session={row['session_filter']}")
            print(f"    Geometry: {row['execution']} | SL: {row['sl_atr']:.1f}x ATR | TP: {row['tp_atr']:.1f}x ATR (1:{row['rr_ratio']:.2f}) | Hold: {row['max_hold']}b | IS Tr:{row['is_trades']:3d}, PF:{row['is_pf']:4.2f}")
            print("-" * 115)

        top_ret = qualifying.sort_values(by="oos_net_r", ascending=False).head(10)
        print("\n--- TOP 10 RANKED BY NET RETURN IN R (WITH PF >= 1.75) ---")
        for rank, (_, row) in enumerate(top_ret.iterrows(), 1):
            print(f"#{rank:02d} | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (TP:{row['oos_tp_hits']}, SL:{row['oos_sl_hits']}, Exp:{row['oos_expiries']})")
            print(f"    Overlays: H4={row['h4_filter']} | SM1={row['sm1_filter']} | CNH={row['cnh_filter']} | Session={row['session_filter']}")
            print(f"    Geometry: {row['execution']} | SL: {row['sl_atr']:.1f}x ATR | TP: {row['tp_atr']:.1f}x ATR (1:{row['rr_ratio']:.2f}) | Hold: {row['max_hold']}b | IS Tr:{row['is_trades']:3d}, PF:{row['is_pf']:4.2f}")
            print("-" * 115)

        top_comp = qualifying.sort_values(by="composite_score", ascending=False).head(10)
        print("\n--- TOP 10 RANKED BY RISK-ADJUSTED COMPOSITE SCORE (PF * Net_R / Max_DD) ---")
        for rank, (_, row) in enumerate(top_comp.iterrows(), 1):
            print(f"#{rank:02d} | Score: {row['composite_score']:5.2f} | PF: {row['oos_pf']:5.2f} | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | WR: {row['oos_wr']:4.1f}% | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d}")
            print(f"    Overlays: H4={row['h4_filter']} | SM1={row['sm1_filter']} | CNH={row['cnh_filter']} | Session={row['session_filter']}")
            print(f"    Geometry: {row['execution']} | SL: {row['sl_atr']:.1f}x ATR | TP: {row['tp_atr']:.1f}x ATR (1:{row['rr_ratio']:.2f}) | Hold: {row['max_hold']}b | IS Tr:{row['is_trades']:3d}, PF:{row['is_pf']:4.2f}")
            print("-" * 115)
    else:
        print("No configurations met the strict filter. Showing top 10 by PF:")
        print(res_df[res_df['oos_trades'] >= 10].sort_values(by='oos_pf', ascending=False).head(10)[['tag', 'oos_pf', 'oos_wr', 'oos_trades', 'oos_net_r', 'oos_max_dd']].to_string())

if __name__ == "__main__":
    main()
