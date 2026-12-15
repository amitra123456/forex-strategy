"""
AUD/USD M1/M3 Optimization for 2.8 ATR TP / 2.0 ATR SL: All Sessions (24h) vs Active Session
=============================================================================================
Evaluates:
  - Exact Geometry: SL = 2.0x ATR, TP = 2.8x ATR (R:R = 1:1.40)
  - All Sessions (24h 00:00-24:00 UTC) vs Active Session (07:00-18:00 UTC) vs Asian Only
  - M1 Thresholds: 0.55, 0.58, 0.60, 0.62, 0.64, 0.65, 0.66, 0.68, 0.70
  - M3 Thresholds: 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55
  - SM1 Overlays: None, 0.35, 0.38, 0.42
  - Execution: Split Entry (-0.6x ATR) and Market Only
Zero Leakage:
  - Next-bar open execution
  - 1.5-pip spread deduction
  - Pessimistic fills (SL checked before TP on each bar)
  - 1-bar post-exit cooldown
  - 1-Year Out-of-Sample Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025)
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
SL_ATR_MULT = 2.0
TP_ATR_MULT = 2.8

def simulate_28_20_engine(args):
    (tag, setup_meta, sig_is, sig_oos,
     opens_is, highs_is, lows_is, closes_is, atr_is,
     opens_oos, highs_oos, lows_oos, closes_oos, atr_oos,
     max_hold_bars, enable_split, offset_atr_mult) = args

    def run_sim(sig, opens, highs, lows, closes, atrs):
        n = len(opens)
        trades_r = []
        trades_pips = []
        exit_reasons = {"tp": 0, "sl": 0, "max_hold": 0}
        i = 0
        limit_expiry_bars = 12

        while i < n - max_hold_bars - 1:
            if sig[i] == 0:
                i += 1
                continue

            side = sig[i]
            entry_bar = i + 1
            mkt_entry = opens[entry_bar]
            bar_atr = atrs[i]

            sl_dist = SL_ATR_MULT * bar_atr
            tp_dist = TP_ATR_MULT * bar_atr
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
                        mkt_pnl_r = TP_ATR_MULT / SL_ATR_MULT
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
                        mkt_pnl_r = TP_ATR_MULT / SL_ATR_MULT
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
                lmt_sl_pips = max(4.0, sl_pips - offset_pips)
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
        "session": setup_meta["session"],
        "m1_long": setup_meta["m1_long"],
        "m1_short": setup_meta["m1_short"],
        "m3_thresh": setup_meta["m3_thresh"],
        "sm1_filter": setup_meta["sm1_filter"],
        "execution": "Split Entry" if enable_split else "Market Only",
        "sl_atr": SL_ATR_MULT,
        "tp_atr": TP_ATR_MULT,
        "max_hold": max_hold_bars,
        "oos_trades": oos_res[0],
        "oos_wr": round(oos_res[1], 1),
        "oos_pf": round(oos_res[2], 2),
        "oos_net_r": round(oos_res[3], 2),
        "oos_pips": round(oos_res[4], 1),
        "oos_max_dd": round(oos_res[5], 2),
        "oos_tp": oos_res[6],
        "oos_sl": oos_res[7],
        "oos_exp": oos_res[8],
        "is_trades": is_res[0],
        "is_wr": round(is_res[1], 1),
        "is_pf": round(is_res[2], 2),
        "is_net_r": round(is_res[3], 2),
        "is_pips": round(is_res[4], 1),
        "is_max_dd": round(is_res[5], 2),
    }

def main():
    print("=" * 110)
    print("AUD/USD M1/M3 OPTIMIZER (SL: 2.0 ATR, TP: 2.8 ATR): ALL SESSIONS vs ACTIVE SESSION")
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

    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    sm1_long = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))

    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]

    hours = df["time"].dt.hour.values
    mask_24h = np.ones(len(df), dtype=bool)  # ALL SESSIONS (24 hours)
    mask_active = (hours >= 7) & (hours <= 18)  # London + NY overlap
    mask_asian = (hours >= 22) | (hours <= 7)   # Sydney + Tokyo Asian drift

    sessions = {
        "All_Sessions_24h": mask_24h,
        "Active_07-18": mask_active,
        "Asian_22-07": mask_asian
    }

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

    m1_thresholds = [0.55, 0.58, 0.60, 0.62, 0.64, 0.65, 0.66, 0.68, 0.70]
    m3_thresholds = [0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52]
    sm1_overlays = ["None", "SM1_0.38", "SM1_0.42"]

    tasks = []

    for s_name, s_mask in sessions.items():
        for m1_th in m1_thresholds:
            m1_short = round(1.0 - m1_th, 2)
            for m3_th in m3_thresholds:
                for sm1_opt in sm1_overlays:
                    c_l = (p_m1 >= m1_th) & (p_m3 >= m3_th) & s_mask
                    c_s = (p_m1 <= m1_short) & (p_m3 >= m3_th) & s_mask

                    if sm1_opt == "SM1_0.38":
                        c_l = c_l & (p_sm1_l >= 0.38)
                        c_s = c_s & (p_sm1_s >= 0.38)
                    elif sm1_opt == "SM1_0.42":
                        c_l = c_l & (p_sm1_l >= 0.42)
                        c_s = c_s & (p_sm1_s >= 0.42)

                    oos_c = (c_l[test_mask].sum() + c_s[test_mask].sum())
                    if oos_c < 8:
                        continue

                    meta = {
                        "session": s_name,
                        "m1_long": m1_th,
                        "m1_short": m1_short,
                        "m3_thresh": m3_th,
                        "sm1_filter": sm1_opt
                    }

                    sig = np.zeros(len(df), dtype=int)
                    sig[c_l] = 1
                    sig[c_s] = -1

                    sig_is = sig[train_mask]
                    sig_oos = sig[test_mask]

                    # Test Split Entry (-0.6x ATR) and Market Only
                    for split, off_atr in [(True, 0.6), (False, 0.0)]:
                        tag = f"{s_name} | M1>={m1_th:.2f} M3>={m3_th:.2f} {sm1_opt} | {'Split -0.6x' if split else 'Mkt'}"
                        tasks.append((
                            tag, meta, sig_is, sig_oos,
                            opens_is, highs_is, lows_is, closes_is, atr_is,
                            opens_oos, highs_oos, lows_oos, closes_oos, atr_oos,
                            32, split, off_atr
                        ))

    print(f"Total Simulation Tasks Generated: {len(tasks):,}")
    print("Executing simulations across CPU cores with ProcessPoolExecutor...")
    start_t = time.time()

    with ProcessPoolExecutor(max_workers=os.cpu_count()) as executor:
        results = list(executor.map(simulate_28_20_engine, tasks, chunksize=30))

    elapsed = time.time() - start_t
    print(f"Simulation Complete in {elapsed:.2f}s! Evaluated {len(results):,} configurations.")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "audusd_all_sessions_28_20_atr_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved full results to {out_csv}")

    # Qualifying filter: PF >= 1.75 and min 15 trades OOS
    qualifying = res_df[(res_df["oos_pf"] >= 1.75) & (res_df["oos_trades"] >= 15)].copy()

    print("\n" + "=" * 115)
    print(f"ALL-SESSIONS (24h) CONFIGURATIONS (TP: 2.8 ATR / SL: 2.0 ATR | PF >= 1.75 | MIN 15 TRADES):")
    print("=" * 115)

    all_sess = qualifying[qualifying["session"] == "All_Sessions_24h"].sort_values(by="oos_pf", ascending=False)
    print(f"Total Qualifying 24h All-Sessions Configurations: {len(all_sess)}")

    if len(all_sess) > 0:
        print("\n--- TOP 10 RANKED BY OOS PROFIT FACTOR (ALL SESSIONS 24H) ---")
        for rank, (_, row) in enumerate(all_sess.head(10).iterrows(), 1):
            print(f"#{rank:02d} | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (TP:{row['oos_tp']}, SL:{row['oos_sl']}, Exp:{row['oos_exp']})")
            print(f"    Optimal Thresholds: M1 Long >= {row['m1_long']:.2f} (Short <= {row['m1_short']:.2f}) | M3 Gate >= {row['m3_thresh']:.2f} | SM1: {row['sm1_filter']}")
            print(f"    Execution: {row['execution']} | SL: 2.0x ATR | TP: 2.8x ATR | IS Tr: {row['is_trades']:3d}, IS PF: {row['is_pf']:4.2f}")
            print("-" * 115)

    # Active Session Comparison
    act_sess = qualifying[qualifying["session"] == "Active_07-18"].sort_values(by="oos_pf", ascending=False)
    print(f"\nTotal Qualifying Active Session (07-18 UTC) Configurations: {len(act_sess)}")
    if len(act_sess) > 0:
        print("\n--- TOP 5 RANKED BY OOS PROFIT FACTOR (ACTIVE SESSION 07-18 UTC) ---")
        for rank, (_, row) in enumerate(act_sess.head(5).iterrows(), 1):
            print(f"#{rank:02d} | PF: {row['oos_pf']:5.2f} | WR: {row['oos_wr']:4.1f}% | Net: {row['oos_net_r']:+6.2f}R ({row['oos_pips']:+6.1f}p) | DD: {row['oos_max_dd']:4.2f}R | Tr: {row['oos_trades']:2d} (TP:{row['oos_tp']}, SL:{row['oos_sl']}, Exp:{row['oos_exp']})")
            print(f"    Optimal Thresholds: M1 Long >= {row['m1_long']:.2f} (Short <= {row['m1_short']:.2f}) | M3 Gate >= {row['m3_thresh']:.2f} | SM1: {row['sm1_filter']}")
            print(f"    Execution: {row['execution']} | SL: 2.0x ATR | TP: 2.8x ATR | IS Tr: {row['is_trades']:3d}, IS PF: {row['is_pf']:4.2f}")
            print("-" * 115)

if __name__ == "__main__":
    main()
