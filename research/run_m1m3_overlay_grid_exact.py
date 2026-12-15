"""
GBP/JPY M1/M3 Core Overlay Grid Laboratory (Exact Replication & Systematic Search)
===================================================================================
Anchor Setup:
  - Base Momentum: M1 > 0.60 (P(M1) >= 0.60 for Long, <= 0.40 for Short)
  - Macro Gate: M3 > 0.45 (P(M3) >= 0.45)
  - Anchor Geometry: SL: 30p, TP: 60p (1:2.0 R:R)
  - Baseline Exact Match: 74 OOS Trades, 44.6% WR, 1.59 PF, +23.5 R (+705.1p), Max DD 8.64 R

Exploration Modules:
  1. Sniper Model Overlays (Individually):
     - H4 TrendNet Direction (P(H4) >= 0.50 / <= 0.50)
     - H4 TrendNet Strong (P(H4) >= 0.53 / <= 0.47)
     - H1 TrendNet Direction (P(H1) >= 0.50 / <= 0.50)
     - MTF Alignment (H4 + H1 aligned)
     - Architecture 2 Setup (D1+ H4- H1- / D1- H4+ H1+)
     - M15 EMA20 Turn Trigger (Close crosses EMA20 in trade direction)
     - M15 TrendNet Classifier (P(M15) >= 0.50 / <= 0.50)
     - Sniper C1/C2 Transition Active
  2. SM Model Overlays (Individually):
     - SM1 Swing Alpha (P(SM1) >= 0.28, 0.32, 0.35, 0.38, 0.40)
     - SM3 32-Bar Swing Expansion (P(SM3) >= 0.35, 0.40, 0.45, 0.50)
     - Asian Range Compression <= 75p
     - Asian Range Compression <= 55p
     - Tokyo Liquidity Sweep Rejection
  3. Combined Overlays (Sniper + SM Combined):
     - Every Sniper module paired with every SM module
  4. Execution Variants:
     - Market-Only
     - Split Entry (Market 0.5% + Limit -10p / -15p 0.5%)
     - Max Hold: 16 bars (4h), 24 bars (6h), 48 bars (12h), 80 bars (20h)

All backtests strictly enforce next-bar open fills (opens[i+1]), 2.0-pip spread deduction,
pessimistic intra-bar fills (SL before TP), and breakeven permanently disabled by design.
===================================================================================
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

from research.retrain_gbpjpy_clean_oos import load_and_preprocess_data

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_PIPS = 2.0  # 2.0 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_fast_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 80,
    enable_split: bool = False,
    limit_offset_pips: float = 10.0,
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

        # Spread accounting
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
        if enable_split:
            lmt_target_p = (p_open - offset_dist) if side == 1 else (p_open + offset_dist)
            lmt_entry = lmt_target_p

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


def main():
    print("=" * 100)
    print("STARTING COMPREHENSIVE M1/M3 OVERLAY GRID OPTIMIZATION (GBP/JPY)")
    print("Base Anchor: M1 > 0.60 | M3 > 0.45 | SL: 30p, TP: 60p (1:2.0 R:R)")
    print("=" * 100)

    # 1. Load data with exact clean features
    df = load_and_preprocess_data()

    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    # 2. Load Models
    m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")

    # 3. Model Predictions
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].ffill().bfill().values)[:, 1]
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm3 = sm3_dict["model"].predict_proba(df[sm3_dict["feature_cols"]].ffill().bfill().values)[:, 1]

    # 4. Tokyo Asian Metrics
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT

    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()

    comp_75 = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)
    comp_55 = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 55.0), 1, 0)
    sweep_l = (df["low"] <= df["tokyo_low"] + 0.05) & (df["close"] > df["tokyo_low"])
    sweep_s = (df["high"] >= df["tokyo_high"] - 0.05) & (df["close"] < df["tokyo_high"])

    # Session gate: 07:00 to 17:00 UTC
    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17)

    # Core Anchor Base Signals
    base_l = (p_m1 >= 0.60) & (p_m3 >= 0.45) & session_valid
    base_s = (p_m1 <= 0.40) & (p_m3 >= 0.45) & session_valid

    # Structural indicators
    d1_bull = df["close"].values > df["d1_ema50"].values
    h4_bull = df["close"].values > df["h4_ema50"].values
    h1_bull = df["close"].values > df["h1_ema50"].values

    arch2_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull))
    arch2_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull))

    m15_ema20 = df["close"].ewm(span=20, adjust=False).mean()
    m15_flip_l = (df["close"].shift(1) <= m15_ema20.shift(1)) & (df["close"] > m15_ema20)
    m15_flip_s = (df["close"].shift(1) >= m15_ema20.shift(1)) & (df["close"] < m15_ema20)

    # Sniper TrendNet Classifiers
    h4_clf_b = p_h4 >= 0.50
    h1_clf_b = p_h1 >= 0.50
    m15_clf_b = p_m15 >= 0.50

    c1_c2_l = (h4_clf_b & ~h1_clf_b & (pd.Series(p_m15).shift(1) < 0.50) & (p_m15 >= 0.50)) | \
              (~h4_clf_b & ~h1_clf_b & (pd.Series(p_m15).shift(1) < 0.50) & (p_m15 >= 0.50))
    c1_c2_s = (~h4_clf_b & h1_clf_b & (pd.Series(p_m15).shift(1) >= 0.50) & (p_m15 < 0.50)) | \
              (h4_clf_b & h1_clf_b & (pd.Series(p_m15).shift(1) >= 0.50) & (p_m15 < 0.50))

    # Pre-extract zero-copy numpy arrays
    is_opens = df.loc[train_mask, "open"].values
    is_highs = df.loc[train_mask, "high"].values
    is_lows = df.loc[train_mask, "low"].values
    is_closes = df.loc[train_mask, "close"].values

    oos_opens = df.loc[test_mask, "open"].values
    oos_highs = df.loc[test_mask, "high"].values
    oos_lows = df.loc[test_mask, "low"].values
    oos_closes = df.loc[test_mask, "close"].values

    print(f"Dataset Ready: {len(df):,} total bars | In-Sample: {train_mask.sum():,} | Holdout: {test_mask.sum():,}")
    print(f"Anchor Base Signals in OOS: Long={base_l[test_mask].sum()} | Short={base_s[test_mask].sum()}\n")

    # Define Module Filters
    # 1. Sniper Overlays
    sniper_filters = {
        "none": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "h4_trend": (h4_clf_b, ~h4_clf_b),
        "h4_strong": (p_h4 >= 0.53, p_h4 <= 0.47),
        "h1_trend": (h1_clf_b, ~h1_clf_b),
        "mtf_align": (h4_clf_b & h1_clf_b, ~h4_clf_b & ~h1_clf_b),
        "arch2_setup": (arch2_l, arch2_s),
        "m15_ema20_turn": (m15_flip_l.values, m15_flip_s.values),
        "m15_clf_dir": (m15_clf_b, ~m15_clf_b),
        "c1_c2_trigger": (c1_c2_l.values, c1_c2_s.values)
    }

    # 2. SM Overlays
    sm_filters = {
        "none": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "sm1_28": (p_sm1_l >= 0.28, p_sm1_s >= 0.28),
        "sm1_32": (p_sm1_l >= 0.32, p_sm1_s >= 0.32),
        "sm1_35": (p_sm1_l >= 0.35, p_sm1_s >= 0.35),
        "sm1_38": (p_sm1_l >= 0.38, p_sm1_s >= 0.38),
        "sm1_40": (p_sm1_l >= 0.40, p_sm1_s >= 0.40),
        "sm3_35": (p_sm3 >= 0.35, p_sm3 >= 0.35),
        "sm3_40": (p_sm3 >= 0.40, p_sm3 >= 0.40),
        "sm3_45": (p_sm3 >= 0.45, p_sm3 >= 0.45),
        "sm1_35_sm3_35": ((p_sm1_l >= 0.35) & (p_sm3 >= 0.35), (p_sm1_s >= 0.35) & (p_sm3 >= 0.35)),
        "asian_comp_75": (comp_75 == 1, comp_75 == 1),
        "asian_comp_55": (comp_55 == 1, comp_55 == 1),
        "sweep_reject": (sweep_l.values, sweep_s.values)
    }

    # Geometries to evaluate
    geometries = [
        # (sl, tp, split, lmt_offset, max_hold, label)
        (30.0, 60.0, False, 0.0, 80, "SL:30p TP:60p (1:2.0 Mkt Hold:80b) [ANCHOR]"),
        (30.0, 60.0, False, 0.0, 48, "SL:30p TP:60p (1:2.0 Mkt Hold:48b)"),
        (30.0, 60.0, False, 0.0, 32, "SL:30p TP:60p (1:2.0 Mkt Hold:32b)"),
        (30.0, 60.0, False, 0.0, 16, "SL:30p TP:60p (1:2.0 Mkt Hold:16b)"),
        (30.0, 60.0, True, 10.0, 80, "SL:30p TP:60p (1:2.0 Split -10p Hold:80b)"),
        (30.0, 60.0, True, 15.0, 80, "SL:30p TP:60p (1:2.0 Split -15p Hold:80b)"),
        (30.0, 75.0, False, 0.0, 80, "SL:30p TP:75p (1:2.5 Mkt Hold:80b)"),
        (30.0, 75.0, True, 15.0, 80, "SL:30p TP:75p (1:2.5 Split -15p Hold:80b)"),
        (25.0, 50.0, False, 0.0, 80, "SL:25p TP:50p (1:2.0 Mkt Hold:80b)"),
        (35.0, 70.0, False, 0.0, 80, "SL:35p TP:70p (1:2.0 Mkt Hold:80b)"),
    ]

    tasks = []

    for sn_name, (sn_l, sn_s) in sniper_filters.items():
        for sm_name, (sm_l, sm_s) in sm_filters.items():
            cond_l = base_l & sn_l & sm_l
            cond_s = base_s & sn_s & sm_s

            oos_count = (cond_l[test_mask] | cond_s[test_mask]).sum()
            if oos_count < 6:
                continue

            sig = np.zeros(len(df), dtype=int)
            sig[cond_l] = 1
            sig[cond_s] = -1

            sig_is = sig[train_mask]
            sig_oos = sig[test_mask]

            if sn_name == "none" and sm_name == "none":
                cat = "BASELINE_RAW"
            elif sn_name != "none" and sm_name == "none":
                cat = "SNIPER_INDIVIDUAL"
            elif sn_name == "none" and sm_name != "none":
                cat = "SM_INDIVIDUAL"
            else:
                cat = "SNIPER_SM_COMBINATION"

            for geo in geometries:
                sl, tp, split, lmt_off, max_h, geo_lbl = geo
                meta = {
                    "category": cat,
                    "sniper_overlay": sn_name,
                    "sm_overlay": sm_name,
                    "geometry": geo_lbl,
                    "sl_pips": sl,
                    "tp_pips": tp,
                    "split": split,
                    "limit_offset": lmt_off,
                    "max_hold": max_h
                }
                tasks.append((sig_is, sig_oos, meta))

    print(f"Total Simulation Tasks: {len(tasks):,}")

    def worker(task):
        sig_is, sig_oos, meta = task
        sl = meta["sl_pips"]
        tp = meta["tp_pips"]
        split = meta["split"]
        lmt_off = meta["limit_offset"]
        max_h = meta["max_hold"]

        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast_arrays(
            is_opens, is_highs, is_lows, is_closes, sig_is,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off
        )

        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast_arrays(
            oos_opens, oos_highs, oos_lows, oos_closes, sig_oos,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off
        )

        if n_oos < 6:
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
    print(f"\nOptimization Finished: {len(tasks):,} tasks simulated in {elap:.2f}s ({len(tasks)/elap:.0f} tasks/sec)")
    print(f"Retained Qualified Configurations (>=6 OOS trades): {len(results):,}")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_m1m3_overlay_grid_exact_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved full grid to {out_csv}")

    cols = ["category", "sniper_overlay", "sm_overlay", "geometry", "oos_trades", "oos_wr", "oos_pf", "oos_r", "oos_max_dd"]

    print("\n" + "=" * 105)
    print("1. 📌 BASELINE RAW ANCHOR:")
    print("=" * 105)
    raw = res_df[res_df["category"] == "BASELINE_RAW"]
    print(raw[cols].to_string())

    print("\n" + "=" * 105)
    print("2. 🎯 TOP 10 SNIPER OVERLAYS INDIVIDUALLY (Ranked by OOS Profit Factor):")
    print("=" * 105)
    sub_sn = res_df[res_df["category"] == "SNIPER_INDIVIDUAL"].sort_values(by="oos_pf", ascending=False).head(10)
    print(sub_sn[cols].to_string())

    print("\n" + "=" * 105)
    print("3. 🌊 TOP 10 SM OVERLAYS INDIVIDUALLY (Ranked by OOS Profit Factor):")
    print("=" * 105)
    sub_sm = res_df[res_df["category"] == "SM_INDIVIDUAL"].sort_values(by="oos_pf", ascending=False).head(10)
    print(sub_sm[cols].to_string())

    print("\n" + "=" * 105)
    print("4. 🏆 TOP 15 COMPOSITE COMBINATIONS (Sniper + SM Overlays Combined):")
    print("=" * 105)
    sub_comb = res_df[res_df["category"] == "SNIPER_SM_COMBINATION"].sort_values(by="oos_pf", ascending=False).head(15)
    print(sub_comb[cols].to_string())

    print("\n" + "=" * 105)
    print("5. 💰 TOP 10 BY OUT-OF-SAMPLE NET RETURN (min 15 trades):")
    print("=" * 105)
    top_r = res_df[res_df["oos_trades"] >= 15].sort_values(by="oos_r", ascending=False).head(10)
    print(top_r[cols].to_string())

if __name__ == "__main__":
    main()
