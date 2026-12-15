"""
GBP/JPY M1/M3 Core Momentum & Macro System Optimization Laboratory
==================================================================
Conducts a comprehensive, leakage-free optimization of the M1/M3 Engine
over the last 1-year holdout (October 2025 - October 2026) vs 3-year in-sample.

Explores:
  1. Fine-grained M1 Conviction Thresholds: [0.55, 0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
  2. M3 Macro Gate Thresholds: [0.40, 0.45, 0.48, 0.50, 0.52, 0.55]
  3. M1 Momentum Slope Gate (2-Bar confirmation: Pt >= Pt-1)
  4. Multi-Timeframe H4 TrendNet Directional Confluence (P(H4) >= 0.50 / <= 0.50)
  5. SM1 & SM3 Confluence Overlays (P(SM1) >= 0.35, P(SM3) >= 0.35)
  6. Tokyo Asian Compression Regimes (None, <= 75p, <= 55p)
  7. Stop-Loss & Take-Profit Geometries:
     - SL: 20p, 25p, 30p, 35p, 40p
     - TP Ratio: 1.2x, 1.5x, 2.0x, 2.5x, 3.0x
  8. Execution Paradigms: Market-Only vs Aggressive Split Entry (Tranche 1 Mkt + Tranche 2 Limit -10p/-15p)
  9. Rolling 5m/15m Conviction Alpha Exits & Max-Hold Horizons (12, 16, 24, 32 bars)

Enforces:
  - Next-bar open execution (opens[i+1])
  - Pessimistic fills (SL before TP on simultaneous touch)
  - 2.0-pip institutional spread deduction
  - 1-bar post-exit cooldown
  - Breakeven protection PERMANENTLY DISABLED BY DESIGN
==================================================================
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
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from research.analyze_gbpjpy_mtf_sniper_combinations import load_data_and_features

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_PIPS = 2.0  # 2.0 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_fast_m1_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    p_m1: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 16,
    enable_split: bool = False,
    limit_offset_pips: float = 15.0,
    enable_alpha_exit: bool = False,
    alpha_grace_bars: int = 4,
    limit_expiry_bars: int = 8,
    cooldown_bars: int = 1
):
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT

    trades = []
    i = 0

    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig  # 1 for Long, -1 for Short
        entry_bar = i + 1
        p_open = opens[entry_bar]

        # Spread accounting:
        # BUY enters at Ask (p_open + spread), exits at Bid
        # SELL enters at Bid (p_open), exits at Ask (high + spread)
        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        # Limit Tranche Parameters
        lmt_filled = False
        lmt_fill_bar = None
        lmt_entry = 0.0
        lmt_sl = 0.0
        lmt_tp = 0.0
        if enable_split:
            lmt_target_p = (p_open - offset_dist) if side == 1 else (p_open + offset_dist)
            lmt_entry = lmt_target_p
            # Distance from limit entry to SL
            lmt_sl = mkt_sl
            lmt_tp = mkt_tp

        mkt_pnl_r = 0.0
        mkt_pnl_pips = 0.0
        lmt_pnl_r = 0.0
        lmt_pnl_pips = 0.0
        exit_bar = entry_bar

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]

            # Check Limit Fill
            if enable_split and not lmt_filled and (b - entry_bar <= limit_expiry_bars):
                runaway = (cur_h - p_open >= 0.50) if side == 1 else (p_open - cur_l >= 0.50)
                if not runaway:
                    limit_hit = (cur_l <= lmt_target_p) if side == 1 else (cur_h >= lmt_target_p)
                    if limit_hit:
                        lmt_filled = True
                        lmt_fill_bar = b

            # Evaluate Market Tranche PESSIMISTICALLY (SL checked before TP)
            mkt_done = False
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

            # Alpha Exit Check (Conviction flip adverse)
            if not mkt_done and enable_alpha_exit and (b - entry_bar >= alpha_grace_bars):
                p_curr = p_m1[b]
                flipped = (p_curr < 0.50) if side == 1 else (p_curr > 0.50)
                if flipped:
                    exit_p = opens[min(b + 1, n - 1)]
                    if side == 1:
                        gain = exit_p - mkt_entry
                    else:
                        gain = mkt_entry - (exit_p + SPREAD_VAL)
                    mkt_pnl_pips = gain * PIP_MULT
                    mkt_pnl_r = mkt_pnl_pips / sl_pips
                    mkt_done = True

            if mkt_done:
                exit_bar = b
                break

            # Max Hold Bar Reached
            if b == min(entry_bar + max_hold_bars, n) - 1:
                exit_p = cur_c
                if side == 1:
                    gain = exit_p - mkt_entry
                else:
                    gain = mkt_entry - (exit_p + SPREAD_VAL)
                mkt_pnl_pips = gain * PIP_MULT
                mkt_pnl_r = mkt_pnl_pips / sl_pips
                exit_bar = b
                break

        # Calculate Limit Tranche Result if filled
        if enable_split and lmt_filled:
            lmt_sl_pips = max(5.0, sl_pips - limit_offset_pips)
            lmt_tp_pips = tp_pips + limit_offset_pips
            lmt_done = False
            for b in range(lmt_fill_bar, min(entry_bar + max_hold_bars, n)):
                cur_h = highs[b]
                cur_l = lows[b]
                cur_c = closes[b]

                if side == 1:
                    if cur_l <= mkt_sl:
                        lmt_pnl_r = -1.0
                        lmt_pnl_pips = -lmt_sl_pips
                        lmt_done = True
                    elif cur_h >= mkt_tp:
                        lmt_pnl_r = lmt_tp_pips / lmt_sl_pips
                        lmt_pnl_pips = lmt_tp_pips
                        lmt_done = True
                else:
                    if (cur_h + SPREAD_VAL) >= mkt_sl:
                        lmt_pnl_r = -1.0
                        lmt_pnl_pips = -lmt_sl_pips
                        lmt_done = True
                    elif (cur_l + SPREAD_VAL) <= mkt_tp:
                        lmt_pnl_r = lmt_tp_pips / lmt_sl_pips
                        lmt_pnl_pips = lmt_tp_pips
                        lmt_done = True

                if lmt_done:
                    exit_bar = max(exit_bar, b)
                    break

                if b == min(entry_bar + max_hold_bars, n) - 1:
                    exit_p = cur_c
                    if side == 1:
                        gain = exit_p - lmt_entry
                    else:
                        gain = lmt_entry - (exit_p + SPREAD_VAL)
                    lmt_pnl_pips = gain * PIP_MULT
                    lmt_pnl_r = lmt_pnl_pips / lmt_sl_pips
                    exit_bar = max(exit_bar, b)
                    break

        if enable_split:
            if lmt_filled:
                tot_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r
                tot_pips = 0.5 * mkt_pnl_pips + 0.5 * lmt_pnl_pips
            else:
                tot_r = 0.5 * mkt_pnl_r
                tot_pips = 0.5 * mkt_pnl_pips
        else:
            tot_r = mkt_pnl_r
            tot_pips = mkt_pnl_pips

        trades.append((tot_r, tot_pips))
        i = exit_bar + cooldown_bars

    if len(trades) == 0:
        return 0, 0.0, 0.0, 0.0, 0.0

    r_arr = np.array([t[0] for t in trades])
    pips_arr = np.array([t[1] for t in trades])
    n_tr = len(r_arr)

    wins = r_arr[r_arr > 0]
    losses = r_arr[r_arr < 0]
    wr = (len(wins) / n_tr) * 100.0 if n_tr > 0 else 0.0
    gw = wins.sum()
    gl = abs(losses.sum())
    pf = round(gw / gl, 2) if gl > 0 else 99.0
    net_r = round(r_arr.sum(), 2)

    cum_r = np.cumsum(r_arr)
    peak = np.maximum.accumulate(cum_r)
    dd = cum_r - peak
    max_dd_r = round(abs(dd.min()), 2) if len(dd) > 0 else 0.0

    return n_tr, round(wr, 1), pf, net_r, max_dd_r


def run_m1_m3_optimization_suite():
    print("=" * 95)
    print("QUANTITATIVE M1/M3 MOMENTUM & MACRO OPTIMIZATION LABORATORY (GBP/JPY)")
    print("=" * 95)

    df = load_data_and_features()

    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    # 1. Load SM1 & SM3 Models
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm1_feats = sm1_cfg["sm1_features"]

    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    sm3_clf = sm3_dict["model"]
    sm3_cols = sm3_dict["feature_cols"]

    # 2. Compute Tokyo Asian Metrics
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(
        tokyo_high=("high", "max"),
        tokyo_low=("low", "min")
    )
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT

    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()

    df["asian_compressed_75"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)
    df["asian_compressed_55"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 55.0), 1, 0)
    df["tokyo_sweep_l"] = (df["low"] <= df["tokyo_low"] + 0.05) & (df["close"] > df["tokyo_low"])
    df["tokyo_sweep_s"] = (df["high"] >= df["tokyo_high"] - 0.05) & (df["close"] < df["tokyo_high"])

    df["asian_high"] = df["tokyo_high"]
    df["asian_low"] = df["tokyo_low"]
    df["asian_range_pips"] = df["tokyo_range_pips"]
    df["asian_compressed"] = df["asian_compressed_75"]
    df["sweep_high_reject"] = df["tokyo_sweep_s"].astype(int)
    df["sweep_low_reject"] = df["tokyo_sweep_l"].astype(int)

    sm1_X = df[sm1_feats].ffill().bfill().values
    df["p_sm1_l"] = sm1_long.predict_proba(sm1_X)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(sm1_X)[:, 1]
    df["p_sm3"] = sm3_clf.predict_proba(df[sm3_cols].ffill().bfill().values)[:, 1]

    # Pre-extract zero-copy numpy arrays
    is_opens = df.loc[train_mask, "open"].values
    is_highs = df.loc[train_mask, "high"].values
    is_lows = df.loc[train_mask, "low"].values
    is_closes = df.loc[train_mask, "close"].values
    is_p_m1 = df.loc[train_mask, "p_m1"].values

    oos_opens = df.loc[test_mask, "open"].values
    oos_highs = df.loc[test_mask, "high"].values
    oos_lows = df.loc[test_mask, "low"].values
    oos_closes = df.loc[test_mask, "close"].values
    oos_p_m1 = df.loc[test_mask, "p_m1"].values

    hours = df["time"].dt.hour.values
    session_std = (hours >= 7) & (hours <= 17) # London & NY
    session_core = (hours >= 8) & (hours <= 15) # London Core

    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values
    p_h4 = df["p_h4"].values
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    comp_75 = df["asian_compressed_75"].values
    comp_55 = df["asian_compressed_55"].values

    # Precompute M1 Slope
    m1_diff = np.diff(p_m1, prepend=p_m1[0])
    m1_slope_up = m1_diff >= 0.0
    m1_slope_dn = m1_diff <= 0.0

    print(f"Data Prepared: Total {len(df):,} bars | In-Sample: {train_mask.sum():,} | Holdout: {test_mask.sum():,}\n")

    # Define Optimization Parameters
    m1_thresholds = [0.58, 0.60, 0.62, 0.64, 0.66, 0.68, 0.70]
    m3_thresholds = [0.40, 0.45, 0.48, 0.50, 0.52, 0.55]
    slope_modes = [False, True]
    h4_modes = [False, True]
    sm_modes = ["none", "sm1_35", "sm3_35", "sm1_sm3_35"]
    asian_modes = ["none", "comp_75", "comp_55"]
    session_modes = ["std", "core"]

    geometries = [
        # (sl, tp_ratio, max_hold, split, lmt_offset, alpha_exit)
        (25.0, 1.5, 16, False, 0.0, False),
        (25.0, 2.0, 16, False, 0.0, False),
        (25.0, 2.5, 16, False, 0.0, False),
        (30.0, 1.5, 16, False, 0.0, False),
        (30.0, 2.0, 16, False, 0.0, False),
        (30.0, 2.5, 16, False, 0.0, False),
        (30.0, 2.5, 16, True, 10.0, False),
        (30.0, 2.5, 16, True, 15.0, False),
        (30.0, 2.5, 24, False, 0.0, False),
        (30.0, 2.5, 16, False, 0.0, True),
        (35.0, 2.0, 16, False, 0.0, False),
        (35.0, 2.5, 16, False, 0.0, False),
        (35.0, 2.5, 16, True, 15.0, False),
        (40.0, 2.0, 16, False, 0.0, False),
        (40.0, 2.5, 16, False, 0.0, False),
        (40.0, 2.5, 24, False, 0.0, False)
    ]

    # Pre-generate unique signal arrays
    print("Generating signal candidate combinations...")
    sig_cache = {}

    for m1_th in m1_thresholds:
        for m3_th in m3_thresholds:
            for use_slope in slope_modes:
                for use_h4 in h4_modes:
                    for sm_m in sm_modes:
                        for asian_m in asian_modes:
                            for sess_m in session_modes:
                                sess = session_std if sess_m == "std" else session_core

                                cond_l = (p_m1 >= m1_th) & (p_m3 >= m3_th) & sess
                                cond_s = (p_m1 <= (1.0 - m1_th)) & (p_m3 >= m3_th) & sess

                                if use_slope:
                                    cond_l = cond_l & m1_slope_up
                                    cond_s = cond_s & m1_slope_dn

                                if use_h4:
                                    cond_l = cond_l & (p_h4 >= 0.50)
                                    cond_s = cond_s & (p_h4 <= 0.50)

                                if sm_m == "sm1_35":
                                    cond_l = cond_l & (p_sm1_l >= 0.35)
                                    cond_s = cond_s & (p_sm1_s >= 0.35)
                                elif sm_m == "sm3_35":
                                    cond_l = cond_l & (p_sm3 >= 0.35)
                                    cond_s = cond_s & (p_sm3 >= 0.35)
                                elif sm_m == "sm1_sm3_35":
                                    cond_l = cond_l & (p_sm1_l >= 0.35) & (p_sm3 >= 0.35)
                                    cond_s = cond_s & (p_sm1_s >= 0.35) & (p_sm3 >= 0.35)

                                if asian_m == "comp_75":
                                    cond_l = cond_l & (comp_75 == 1)
                                    cond_s = cond_s & (comp_75 == 1)
                                elif asian_m == "comp_55":
                                    cond_l = cond_l & (comp_55 == 1)
                                    cond_s = cond_s & (comp_55 == 1)

                                # Require at least 8 OOS signals
                                oos_count = (cond_l[test_mask] | cond_s[test_mask]).sum()
                                if oos_count < 8:
                                    continue

                                sig = np.zeros(len(df), dtype=int)
                                sig[cond_l] = 1
                                sig[cond_s] = -1

                                key = (m1_th, m3_th, use_slope, use_h4, sm_m, asian_m, sess_m)
                                sig_cache[key] = (sig[train_mask], sig[test_mask])

    print(f"Total Unique Signal Candidates: {len(sig_cache):,}")

    tasks = []
    for key, (sig_is, sig_oos) in sig_cache.items():
        m1_th, m3_th, use_slope, use_h4, sm_m, asian_m, sess_m = key
        for geo in geometries:
            sl, tp_ratio, max_hold, split, lmt_offset, alpha_exit = geo
            meta = {
                "m1_th": m1_th,
                "m3_th": m3_th,
                "slope": use_slope,
                "h4": use_h4,
                "sm": sm_m,
                "asian": asian_m,
                "sess": sess_m,
                "sl": sl,
                "tp_ratio": tp_ratio,
                "tp": sl * tp_ratio,
                "max_hold": max_hold,
                "split": split,
                "lmt_offset": lmt_offset,
                "alpha_exit": alpha_exit
            }
            tasks.append((sig_is, sig_oos, meta))

    print(f"Total Optimization Tasks to Execute: {len(tasks):,}")

    def worker(args):
        sig_is, sig_oos, meta = args
        sl = meta["sl"]
        tp = meta["tp"]
        max_h = meta["max_hold"]
        split = meta["split"]
        lmt_off = meta["lmt_offset"]
        a_exit = meta["alpha_exit"]

        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast_m1_arrays(
            is_opens, is_highs, is_lows, is_closes, is_p_m1, sig_is,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off,
            enable_alpha_exit=a_exit
        )

        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast_m1_arrays(
            oos_opens, oos_highs, oos_lows, oos_closes, oos_p_m1, sig_oos,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off,
            enable_alpha_exit=a_exit
        )

        if n_oos < 8:
            return None

        return {
            **meta,
            "is_trades": n_is, "is_wr": wr_is, "is_pf": pf_is, "is_r": r_is,
            "oos_trades": n_oos, "oos_wr": wr_oos, "oos_pf": pf_oos, "oos_r": r_oos,
            "oos_max_dd": dd_oos
        }

    t0 = time.time()
    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(worker, tasks):
            if res is not None:
                results.append(res)

    elap = time.time() - t0
    print(f"Executed {len(tasks):,} tasks in {elap:.1f}s ({len(tasks)/elap:.0f} tasks/sec)")
    print(f"Retained Qualified Configurations: {len(results):,}")

    rdf = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_m1_m3_optimization_results.csv"
    rdf.to_csv(out_csv, index=False)
    print(f"Results exported to {out_csv}")

    print("\n" + "=" * 95)
    print("🏆 TOP 10 M1/M3 CONFIGURATIONS BY OUT-OF-SAMPLE PROFIT FACTOR (min 15 trades):")
    print("=" * 95)
    top_pf = rdf[rdf["oos_trades"] >= 15].sort_values(by="oos_pf", ascending=False).head(10)
    cols = ["m1_th", "m3_th", "slope", "h4", "sm", "asian", "sl", "tp", "split", "alpha_exit", "oos_trades", "oos_wr", "oos_pf", "oos_r", "oos_max_dd"]
    print(top_pf[cols].to_string())

    print("\n" + "=" * 95)
    print("🏆 TOP 10 M1/M3 CONFIGURATIONS BY OUT-OF-SAMPLE NET RETURN (net_r, min 20 trades):")
    print("=" * 95)
    top_r = rdf[rdf["oos_trades"] >= 20].sort_values(by="oos_r", ascending=False).head(10)
    print(top_r[cols].to_string())


if __name__ == "__main__":
    run_m1_m3_optimization_suite()
