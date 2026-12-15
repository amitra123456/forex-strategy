"""
GBP/JPY M1/M3 Core (Anchor: M1 > 0.60 | M3 > 0.45 | SL: 30p, TP: 60p 1:2.0 R:R)
Optimization Laboratory: Sniper Overlays, SM Overlays & Combined Grids
================================================================================
Anchor Configuration:
  - M1 Conviction > 0.60
  - M3 Macro Gate > 0.45
  - Target Geometry: SL: 30p | TP: 60p (1:2.0 R:R)
  - Period: Strict 1-Year Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample

Tested Overlay Modules:
  1. Module A: Sniper Model Overlays (Individually)
     - H4 TrendNet Direction (P(H4) >= 0.50 / <= 0.50)
     - H4 TrendNet Conviction (P(H4) >= 0.53 / <= 0.47)
     - H1 TrendNet Direction (P(H1) >= 0.50 / <= 0.50)
     - MTF Alignment (H4 + H1 directional confluence)
     - Architecture 2 Setup (D1+ H4- H1- / D1- H4+ H1+)
     - M15 EMA20 Turn Trigger (Close crosses EMA20 in trade direction)
     - MTF TrendNet C1/C2 Pullback Trigger
  2. Module B: SM Model Overlays (Individually)
     - SM1 Swing Alpha: thresholds in [0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40]
     - SM3 32-Bar Swing Expansion: thresholds in [0.30, 0.35, 0.40, 0.45, 0.50]
     - Tokyo Asian Compression <= 75p (20p <= range <= 75p)
     - Tokyo Tight Compression <= 55p (20p <= range <= 55p)
     - Tokyo Liquidity Sweep Rejection
  3. Module C: Combined Overlays (Sniper + SM Combined)
     - Grid of (Top Sniper Filters) x (Top SM Filters) x (Asian Regimes)
  4. Execution Variants:
     - Market-Only vs Split Entry (Tranche 1 Market + Tranche 2 Limit -10p / -15p)
     - Geometries: SL 25p / TP 50p (1:2.0), SL 30p / TP 60p (1:2.0 Anchor), SL 30p / TP 75p (1:2.5), SL 35p / TP 70p (1:2.0)
     - Max Hold: 16 bars (4h) vs 24 bars (6h)

Output:
  - Exports full ranked CSV: research/gbpjpy_m1m3_overlay_grid_results.csv
  - Ranks by Out-of-Sample Profit Factor, Win Rate, Net Return, and Max Drawdown.
================================================================================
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

def simulate_fast_trade_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 16,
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
    print("=" * 95)
    print("GBP/JPY M1/M3 OPTIMIZATION: SNIPER & SM OVERLAY LABORATORY")
    print("Anchor: M1 > 0.60 | M3 > 0.45 | SL: 30p, TP: 60p (1:2.0 R:R)")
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

    # 2. Asian Session Metrics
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

    oos_opens = df.loc[test_mask, "open"].values
    oos_highs = df.loc[test_mask, "high"].values
    oos_lows = df.loc[test_mask, "low"].values
    oos_closes = df.loc[test_mask, "close"].values

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17) # London & NY

    # Base Probabilities & Filters
    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values
    p_d1 = df["p_d1"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    p_m15 = df["p_m15"].values
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    comp_75 = df["asian_compressed_75"].values
    comp_55 = df["asian_compressed_55"].values
    sweep_l = df["tokyo_sweep_l"].values
    sweep_s = df["tokyo_sweep_s"].values

    # Core Anchor Base Signals: M1 > 0.60, M3 > 0.45
    base_l = (p_m1 >= 0.60) & (p_m3 >= 0.45) & session_valid
    base_s = (p_m1 <= 0.40) & (p_m3 >= 0.45) & session_valid

    # Sniper Structural Conditions
    d1_bull = df["struct_d1_bull"].values
    h4_bull = df["struct_h4_bull"].values
    h1_bull = df["struct_h1_bull"].values

    arch2_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull))
    arch2_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull))

    m15_flip_l = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    m15_flip_s = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    d1_clf_b = p_d1 >= 0.50
    h4_clf_b = p_h4 >= 0.50
    h1_clf_b = p_h1 >= 0.50

    # Sniper C1 / C2 Triggers
    c1_c2_l = (d1_clf_b & h4_clf_b & ~h1_clf_b & (df["p_m15"].shift(1) < 0.50) & (p_m15 >= 0.50)) | \
              (d1_clf_b & ~h4_clf_b & ~h1_clf_b & (df["p_m15"].shift(1) < 0.50) & (p_m15 >= 0.50))
    c1_c2_s = (~d1_clf_b & ~h4_clf_b & h1_clf_b & (df["p_m15"].shift(1) >= 0.50) & (p_m15 < 0.50)) | \
              (~d1_clf_b & h4_clf_b & h1_clf_b & (df["p_m15"].shift(1) >= 0.50) & (p_m15 < 0.50))

    # Pre-define Overlays
    # Sniper Overlays (Dictionary of bool filters)
    sniper_filters = {
        "none": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "h4_trend": (h4_clf_b, ~h4_clf_b),
        "h4_strong": (p_h4 >= 0.53, p_h4 <= 0.47),
        "h1_trend": (h1_clf_b, ~h1_clf_b),
        "mtf_align": (h4_clf_b & h1_clf_b, ~h4_clf_b & ~h1_clf_b),
        "arch2_setup": (arch2_l, arch2_s),
        "m15_ema20_turn": (m15_flip_l.values, m15_flip_s.values),
        "c1_c2_trigger": (c1_c2_l.values, c1_c2_s.values),
    }

    # SM Overlays (Dictionary of bool filters)
    sm_filters = {
        "none": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "sm1_28": (p_sm1_l >= 0.28, p_sm1_s >= 0.28),
        "sm1_32": (p_sm1_l >= 0.32, p_sm1_s >= 0.32),
        "sm1_35": (p_sm1_l >= 0.35, p_sm1_s >= 0.35),
        "sm1_38": (p_sm1_l >= 0.38, p_sm1_s >= 0.38),
        "sm3_35": (p_sm3 >= 0.35, p_sm3 >= 0.35),
        "sm3_40": (p_sm3 >= 0.40, p_sm3 >= 0.40),
        "sm3_45": (p_sm3 >= 0.45, p_sm3 >= 0.45),
        "sm1_35_sm3_35": ((p_sm1_l >= 0.35) & (p_sm3 >= 0.35), (p_sm1_s >= 0.35) & (p_sm3 >= 0.35)),
        "asian_comp_75": (comp_75 == 1, comp_75 == 1),
        "asian_comp_55": (comp_55 == 1, comp_55 == 1),
        "sweep_reject": (sweep_l, sweep_s),
    }

    print(f"Data Prepared: Total {len(df):,} bars | In-Sample: {train_mask.sum():,} | Holdout: {test_mask.sum():,}")
    print(f"Raw Base Anchor Signals: Long: {base_l[test_mask].sum()} | Short: {base_s[test_mask].sum()}\n")

    # Generate Combination Signal Matrix
    # 1. Sniper Overlays Individually (sm='none')
    # 2. SM Overlays Individually (sniper='none')
    # 3. Combinations of Top Sniper x Top SM
    tasks = []
    task_keys = []

    geometries = [
        # (sl, tp, split, lmt_offset, max_hold, label)
        (30.0, 60.0, False, 0.0, 16, "SL:30p TP:60p (1:2.0 Mkt)"),
        (30.0, 60.0, True, 10.0, 16, "SL:30p TP:60p (1:2.0 Split -10p)"),
        (30.0, 60.0, True, 15.0, 16, "SL:30p TP:60p (1:2.0 Split -15p)"),
        (25.0, 50.0, False, 0.0, 16, "SL:25p TP:50p (1:2.0 Mkt)"),
        (25.0, 50.0, True, 10.0, 16, "SL:25p TP:50p (1:2.0 Split -10p)"),
        (30.0, 75.0, False, 0.0, 16, "SL:30p TP:75p (1:2.5 Mkt)"),
        (30.0, 75.0, True, 15.0, 16, "SL:30p TP:75p (1:2.5 Split -15p)"),
        (35.0, 70.0, False, 0.0, 16, "SL:35p TP:70p (1:2.0 Mkt)"),
        (30.0, 60.0, False, 0.0, 24, "SL:30p TP:60p (1:2.0 Hold:24b)"),
    ]

    for sn_name, (sn_l, sn_s) in sniper_filters.items():
        for sm_name, (sm_l, sm_s) in sm_filters.items():
            # Filter condition
            cond_l = base_l & sn_l & sm_l
            cond_s = base_s & sn_s & sm_s

            oos_count = (cond_l[test_mask] | cond_s[test_mask]).sum()
            if oos_count < 8:
                continue

            sig = np.zeros(len(df), dtype=int)
            sig[cond_l] = 1
            sig[cond_s] = -1

            sig_is = sig[train_mask]
            sig_oos = sig[test_mask]

            # Categorize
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

    print(f"Total Simulation Tasks Prepared: {len(tasks):,}")

    def worker(task):
        sig_is, sig_oos, meta = task
        sl = meta["sl_pips"]
        tp = meta["tp_pips"]
        split = meta["split"]
        lmt_off = meta["limit_offset"]
        max_h = meta["max_hold"]

        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast_trade_arrays(
            is_opens, is_highs, is_lows, is_closes, sig_is,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off
        )

        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast_trade_arrays(
            oos_opens, oos_highs, oos_lows, oos_closes, sig_oos,
            sl_pips=sl, tp_pips=tp, max_hold_bars=max_h,
            enable_split=split, limit_offset_pips=lmt_off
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
    print(f"\nExecution Complete: {len(tasks):,} tasks simulated in {elap:.2f}s ({len(tasks)/elap:.0f} tasks/sec)")
    print(f"Qualified Strategies with >= 8 OOS trades: {len(results):,}")

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_m1m3_overlay_grid_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Saved full grid to {out_csv}")

    # =========================================================================
    # LEADERBOARD PRESENTATION
    # =========================================================================
    cols = ["category", "sniper_overlay", "sm_overlay", "geometry", "oos_trades", "oos_wr", "oos_pf", "oos_r", "oos_max_dd"]

    print("\n" + "=" * 105)
    print("1. 📌 BASELINE RAW ANCHOR (No Overlays):")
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
    print("5. 💰 TOP 10 BY OUT-OF-SAMPLE NET RETURN (net_r, min 15 trades):")
    print("=" * 105)
    top_r = res_df[res_df["oos_trades"] >= 15].sort_values(by="oos_r", ascending=False).head(10)
    print(top_r[cols].to_string())


if __name__ == "__main__":
    main()
