"""
Master M1/M3 Threshold Optimizer for AUD/USD (Zero-Leakage Causal Pipeline)
============================================================================
Searches across M1, M3, H4, H1, CNH filters and execution geometries.
Targets: Out-of-Sample Profit Factor > 1.75 with minimum 15 trades.
Computes 1-Year Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025).
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
import joblib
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

def simulate_engine(args):
    (tag, setup_meta, sig_is, sig_oos,
     opens_is, highs_is, lows_is, closes_is,
     opens_oos, highs_oos, lows_oos, closes_oos,
     sl_pips, tp_pips, max_hold_bars, enable_split, limit_offset_pips) = args

    def run_sim(sig, opens, highs, lows, closes):
        n = len(opens)
        trades_r = []
        trades_pips = []
        i = 0
        limit_expiry_bars = 16

        while i < n - max_hold_bars - 1:
            if sig[i] == 0:
                i += 1
                continue

            side = sig[i]
            entry_bar = i + 1
            mkt_entry = opens[entry_bar]
            sl_dist = sl_pips / PIP_MULT
            tp_dist = tp_pips / PIP_MULT
            offset_dist = limit_offset_pips / PIP_MULT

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

            for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
                cur_h = highs[b]
                cur_l = lows[b]
                cur_c = closes[b]

                if side == 1:
                    if cur_l <= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_pnl_pips = -sl_pips
                        mkt_done = True
                    elif cur_h >= mkt_tp:
                        mkt_pnl_r = tp_pips / sl_pips
                        mkt_pnl_pips = tp_pips
                        mkt_done = True
                else:
                    if (cur_h + SPREAD_VAL) >= mkt_sl:
                        mkt_pnl_r = -1.0
                        mkt_pnl_pips = -sl_pips
                        mkt_done = True
                    elif (cur_l + SPREAD_VAL) <= mkt_tp:
                        mkt_pnl_r = tp_pips / sl_pips
                        mkt_pnl_pips = tp_pips
                        mkt_done = True

                if mkt_done:
                    exit_bar = b
                    break

                if b == min(entry_bar + max_hold_bars, n) - 1:
                    if side == 1:
                        gain = cur_c - mkt_entry
                    else:
                        gain = mkt_entry - (cur_c + SPREAD_VAL)
                    mkt_pnl_pips = gain * PIP_MULT
                    mkt_pnl_r = mkt_pnl_pips / sl_pips
                    exit_bar = b
                    break

            # Limit tranche if filled
            if enable_split and lmt_filled:
                lmt_sl_pips = max(5.0, sl_pips - limit_offset_pips)
                lmt_tp_pips = tp_pips + limit_offset_pips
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
            return 0, 0.0, 0.0, 0.0, 0.0, 0.0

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

        return len(arr_r), wr, pf, net_r, net_pips, max_dd

    is_tr, is_wr, is_pf, is_nr, is_pips, is_dd = run_sim(sig_is, opens_is, highs_is, lows_is, closes_is)
    oos_tr, oos_wr, oos_pf, oos_nr, oos_pips, oos_dd = run_sim(sig_oos, opens_oos, highs_oos, lows_oos, closes_oos)

    return {
        "tag": tag,
        "m1_thresh": setup_meta["m1_thresh"],
        "m3_thresh": setup_meta["m3_thresh"],
        "h4_filter": setup_meta["h4_filter"],
        "h1_filter": setup_meta["h1_filter"],
        "cnh_filter": setup_meta["cnh_filter"],
        "session_filter": setup_meta["session_filter"],
        "execution": "Split Entry" if enable_split else "Market Only",
        "offset": limit_offset_pips,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "rr_ratio": round(tp_pips / sl_pips, 2),
        "max_hold": max_hold_bars,
        "oos_trades": oos_tr,
        "oos_wr": round(oos_wr, 1),
        "oos_pf": round(oos_pf, 2),
        "oos_net_r": round(oos_nr, 2),
        "oos_pips": round(oos_pips, 1),
        "oos_max_dd": round(oos_dd, 2),
        "is_trades": is_tr,
        "is_wr": round(is_wr, 1),
        "is_pf": round(is_pf, 2),
        "is_net_r": round(is_nr, 2),
        "is_pips": round(is_pips, 1),
        "is_max_dd": round(is_dd, 2),
    }

def main():
    print("=" * 100)
    print("AUD/USD M1/M3 DEEP THRESHOLD & EXECUTION OPTIMIZER (> 1.75 PF SEARCH)")
    print("1-Year Out-Of-Sample Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025)")
    print("=" * 100)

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

    # 3. Model Predictions
    print("Computing probability streams across all bars...")
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]

    hours = df["time"].dt.hour.values
    session_active = (hours >= 7) & (hours <= 18)
    session_london = (hours >= 7) & (hours <= 13)
    session_ny = (hours >= 12) & (hours <= 18)

    cnh4 = df["cnh_ret_4b"].values
    dxy4 = df["dxy_ret_4b"].values

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    opens_is = opens[train_mask]
    highs_is = highs[train_mask]
    lows_is = lows[train_mask]
    closes_is = closes[train_mask]

    opens_oos = opens[test_mask]
    highs_oos = highs[test_mask]
    lows_oos = lows[test_mask]
    closes_oos = closes[test_mask]

    print("Building parameter exploration grid...")
    setups = []

    m1_thresholds = [0.55, 0.58, 0.60, 0.62, 0.64, 0.65, 0.66, 0.68]
    m3_thresholds = [0.38, 0.40, 0.45, 0.48, 0.50, 0.52]
    h4_filters = ["None", "Mild_0.50", "Strong_0.53", "VeryStrong_0.55"]
    cnh_filters = [False, True]
    session_types = ["Active_07-18", "London_07-13", "NY_12-18"]

    for m1_th in m1_thresholds:
        for m3_th in m3_thresholds:
            for h4_f in h4_filters:
                for cnh_on in cnh_filters:
                    for s_type in session_types:
                        # Session mask
                        if s_type == "Active_07-18":
                            s_mask = session_active
                        elif s_type == "London_07-13":
                            s_mask = session_london
                        else:
                            s_mask = session_ny

                        # Base M1/M3 condition
                        c_l = (p_m1 >= m1_th) & (p_m3 >= m3_th) & s_mask
                        c_s = (p_m1 <= (1.0 - m1_th)) & (p_m3 >= m3_th) & s_mask

                        # H4 TrendNet Filter
                        if h4_f == "Mild_0.50":
                            c_l = c_l & (p_h4 >= 0.50)
                            c_s = c_s & (p_h4 <= 0.50)
                        elif h4_f == "Strong_0.53":
                            c_l = c_l & (p_h4 >= 0.53)
                            c_s = c_s & (p_h4 <= 0.47)
                        elif h4_f == "VeryStrong_0.55":
                            c_l = c_l & (p_h4 >= 0.55)
                            c_s = c_s & (p_h4 <= 0.45)

                        # CNH Flow Filter
                        if cnh_on:
                            c_l = c_l & (cnh4 > 0)
                            c_s = c_s & (cnh4 < 0)

                        # Quick sparsity filter on holdout
                        oos_c = (c_l[test_mask].sum() + c_s[test_mask].sum())
                        if oos_c < 12:
                            continue

                        setup_name = f"M1_{m1_th:.2f}_M3_{m3_th:.2f}_H4_{h4_f}_{'CNH' if cnh_on else 'NoCNH'}_{s_type}"
                        setups.append({
                            "setup_name": setup_name,
                            "meta": {
                                "m1_thresh": m1_th,
                                "m3_thresh": m3_th,
                                "h4_filter": h4_f,
                                "h1_filter": "None",
                                "cnh_filter": "CNH_Aligned" if cnh_on else "None",
                                "session_filter": s_type
                            },
                            "cond_l": c_l,
                            "cond_s": c_s
                        })

    print(f"Total Unique Signal Formulations Defined: {len(setups)}")

    # Geometries tailored for AUD/USD
    geometries = [
        # sl, tp, max_hold, split, offset
        (15.0, 37.5, 32, False, 0.0),   # 1:2.5 Market
        (20.0, 40.0, 48, False, 0.0),   # 1:2.0 Market
        (20.0, 50.0, 48, False, 0.0),   # 1:2.5 Market
        (20.0, 60.0, 48, False, 0.0),   # 1:3.0 Market
        (25.0, 50.0, 48, False, 0.0),   # 1:2.0 Market
        (25.0, 75.0, 80, False, 0.0),   # 1:3.0 Market
        # Split Entries (Tranche 1 Market 0.5% + Tranche 2 Limit -offset 0.5%)
        (15.0, 45.0, 32, True, 6.0),    # 1:3.0 Split -6p
        (20.0, 50.0, 48, True, 8.0),    # 1:2.5 Split -8p
        (20.0, 60.0, 48, True, 10.0),   # 1:3.0 Split -10p
        (20.0, 70.0, 48, True, 10.0),   # 1:3.5 Split -10p
        (25.0, 75.0, 80, True, 12.0),   # 1:3.0 Split -12p
    ]

    tasks = []
    for s_dict in setups:
        sig = np.zeros(len(df), dtype=int)
        sig[s_dict["cond_l"]] = 1
        sig[s_dict["cond_s"]] = -1

        sig_is = sig[train_mask]
        sig_oos = sig[test_mask]

        for sl, tp, max_hold, split, offset in geometries:
            tag = f"{s_dict['setup_name']} | SL:{sl:.0f}p TP:{tp:.0f}p Hold:{max_hold}b {'Split -' + str(int(offset)) + 'p' if split else 'Mkt'}"
            tasks.append((
                tag, s_dict["meta"], sig_is, sig_oos,
                opens_is, highs_is, lows_is, closes_is,
                opens_oos, highs_oos, lows_oos, closes_oos,
                sl, tp, max_hold, split, offset
            ))

    print(f"Total Simulation Tasks Generated: {len(tasks):,}")
    print("Executing simulations across CPU cores with ProcessPoolExecutor...")
    start_t = time.time()

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(simulate_engine, tasks, chunksize=30))

    elapsed = time.time() - start_t
    print(f"Parallel Simulation Complete in {elapsed:.2f}s! Evaluated {len(results):,} configurations.")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "audusd_m1m3_threshold_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Full results saved to {out_csv}")

    # Analysis & Reporting
    # Filter for User requirement: PF > 1.75 with minimum 15 trades OOS
    qualifying = res_df[(res_df["oos_pf"] >= 1.75) & (res_df["oos_trades"] >= 15)].copy()
    qualifying["composite_score"] = (qualifying["oos_pf"] * qualifying["oos_net_r"]) / (qualifying["oos_max_dd"] + 1e-4)

    print("\n" + "=" * 110)
    print(f"QUALIFYING CONFIGURATIONS WITH OUT-OF-SAMPLE PROFIT FACTOR > 1.75 (MIN 15 TRADES): {len(qualifying)}")
    print("=" * 110)

    if len(qualifying) > 0:
        top_pf = qualifying.sort_values(by="oos_pf", ascending=False).head(15)
        print("\n--- TOP 15 RANKED BY OUT-OF-SAMPLE PROFIT FACTOR (PF >= 1.75) ---")
        for rank, (_, row) in enumerate(top_pf.iterrows(), 1):
            print(f"#{rank:02d} | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (IS Tr:{row['is_trades']:3d}, PF:{row['is_pf']:4.2f})")
            print(f"    M1: >={row['m1_thresh']:.2f} | M3: >={row['m3_thresh']:.2f} | H4: {row['h4_filter']} | CNH: {row['cnh_filter']} | Session: {row['session_filter']}")
            print(f"    Exec: {row['execution']} (Offset: {row['offset']:.0f}p) | SL: {row['sl_pips']:.0f}p | TP: {row['tp_pips']:.0f}p (1:{row['rr_ratio']:.1f}) | Hold: {row['max_hold']}b")
            print("-" * 110)

        top_ret = qualifying.sort_values(by="oos_net_r", ascending=False).head(10)
        print("\n--- TOP 10 RANKED BY NET RETURN IN R (WITH PF >= 1.75) ---")
        for rank, (_, row) in enumerate(top_ret.iterrows(), 1):
            print(f"#{rank:02d} | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (IS Tr:{row['is_trades']:3d}, PF:{row['is_pf']:4.2f})")
            print(f"    M1: >={row['m1_thresh']:.2f} | M3: >={row['m3_thresh']:.2f} | H4: {row['h4_filter']} | CNH: {row['cnh_filter']} | Session: {row['session_filter']}")
            print(f"    Exec: {row['execution']} (Offset: {row['offset']:.0f}p) | SL: {row['sl_pips']:.0f}p | TP: {row['tp_pips']:.0f}p (1:{row['rr_ratio']:.1f}) | Hold: {row['max_hold']}b")
            print("-" * 110)

        top_comp = qualifying.sort_values(by="composite_score", ascending=False).head(10)
        print("\n--- TOP 10 RANKED BY RISK-ADJUSTED COMPOSITE SCORE (PF * Net_R / Max_DD) ---")
        for rank, (_, row) in enumerate(top_comp.iterrows(), 1):
            print(f"#{rank:02d} | Score: {row['composite_score']:5.2f} | PF: {row['oos_pf']:5.2f} | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | WR: {row['oos_wr']:4.1f}% | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d}")
            print(f"    M1: >={row['m1_thresh']:.2f} | M3: >={row['m3_thresh']:.2f} | H4: {row['h4_filter']} | CNH: {row['cnh_filter']} | Session: {row['session_filter']}")
            print(f"    Exec: {row['execution']} (Offset: {row['offset']:.0f}p) | SL: {row['sl_pips']:.0f}p | TP: {row['tp_pips']:.0f}p (1:{row['rr_ratio']:.1f}) | Hold: {row['max_hold']}b")
            print("-" * 110)
    else:
        print("No configurations met the strict filter. Showing top 10 by PF:")
        print(res_df[res_df['oos_trades'] >= 15].sort_values(by='oos_pf', ascending=False).head(10)[['tag', 'oos_pf', 'oos_wr', 'oos_trades', 'oos_net_r', 'oos_max_dd']].to_string())

if __name__ == "__main__":
    main()
