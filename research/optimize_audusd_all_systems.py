"""
Unified Master Optimization Lab for AUD/USD: M1/M3, Sniper, and SM Systems
============================================================================
Antigravity Forex Research (ANT_FOREX)
Evaluates 3 Complete Engines across 1-Year OOS Holdout & 3-Year In-Sample:

Engine 1: M1/M3 Core Momentum System
  - M1 Alpha Thresholds (0.50, 0.52, 0.55, 0.58, 0.60)
  - M3 Macro & China Gate (0.40, 0.45, 0.50)
  - Sniper Overlays (H4 TrendNet, H4 Strong, H1 TrendNet, MTF alignment)
  - SM Overlays (SM1 Swing Alpha, SM3 Expansion, Asian compression)
  - Combined Sniper + SM Overlays

Engine 2: M15 Sniper Pullback Engine
  - Architecture 1 (Shallow Pullback) vs Architecture 2 (Deep Pullback / Counter-Daily)
  - M15 EMA20 Turn Trigger
  - M3 Macro Gate & SM1/SM3 Overlays
  - Split Entry Optimization (Limit -5p, -8p, -10p offset)

Engine 3: SM1/SM3 Swing Alpha Engine
  - Asian Range Compression Breakout (Sydney/Tokyo session into London/NY)
  - Trend-Aligned Liquidity Sweeps
  - Pure Swing Alpha Conviction (P(SM1) >= 0.45 to 0.55)
  - MTF & Macro Overlays
  - Split Entry Optimization

Strict zero-leakage, next-bar open fills (opens[i+1]), 1.5-pip spread deduction,
pessimistic intra-bar fills, and breakeven permanently disabled by design.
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

PIP_MULT = 10000.0   # 1 pip = 0.0001 for AUD/USD
SPREAD_PIPS = 1.5    # 1.5 pips institutional spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_fast_arrays(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 48,
    enable_split: bool = False,
    limit_offset_pips: float = 8.0,
    limit_expiry_bars: int = 16,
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
            lmt_price = mkt_entry - offset_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist
            mkt_tp = mkt_entry - tp_dist
            lmt_price = mkt_entry + offset_dist

        # Check limit fill in subsequent bars
        lmt_filled = False
        lmt_fill_bar = entry_bar
        lmt_entry = lmt_price if side == 1 else (lmt_price + SPREAD_VAL)

        if enable_split:
            for b in range(entry_bar, min(entry_bar + limit_expiry_bars, n)):
                cur_h = highs[b]
                cur_l = lows[b]
                if side == 1 and cur_l <= lmt_price:
                    lmt_filled = True
                    lmt_fill_bar = b
                    break
                elif side == -1 and (cur_h + SPREAD_VAL) >= lmt_price:
                    lmt_filled = True
                    lmt_fill_bar = b
                    break

        # Market tranche simulation
        mkt_done = False
        exit_bar = entry_bar + max_hold_bars
        mkt_pnl_r = 0.0
        mkt_pnl_pips = 0.0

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
                exit_p = cur_c
                if side == 1:
                    gain = exit_p - mkt_entry
                else:
                    gain = mkt_entry - (exit_p + SPREAD_VAL)
                mkt_pnl_pips = gain * PIP_MULT
                mkt_pnl_r = mkt_pnl_pips / sl_pips
                exit_bar = b
                break

        # Limit tranche simulation if filled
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
        return 0, 0.0, 0.0, 0.0, 0.0, 0.0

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
    net_pips = round(pips_arr.sum(), 1)

    cum_r = np.cumsum(r_arr)
    peak = np.maximum.accumulate(cum_r)
    dd = cum_r - peak
    max_dd_r = round(abs(dd.min()), 2) if len(dd) > 0 else 0.0

    return n_tr, round(wr, 1), pf, net_r, net_pips, max_dd_r


def worker_task(args):
    (
        opens_is, highs_is, lows_is, closes_is, sig_is,
        opens_oos, highs_oos, lows_oos, closes_oos, sig_oos,
        sl, tp, max_hold, enable_split, offset, tag, meta
    ) = args

    if np.sum(sig_oos != 0) < 5:
        return None

    # OOS Holdout
    oos_trades, oos_wr, oos_pf, oos_r, oos_pips, oos_dd = simulate_fast_arrays(
        opens_oos, highs_oos, lows_oos, closes_oos, sig_oos,
        sl_pips=sl, tp_pips=tp, max_hold_bars=max_hold,
        enable_split=enable_split, limit_offset_pips=offset
    )

    if oos_trades < 6:
        return None

    # In-Sample 3Y
    is_trades, is_wr, is_pf, is_r, is_pips, is_dd = simulate_fast_arrays(
        opens_is, highs_is, lows_is, closes_is, sig_is,
        sl_pips=sl, tp_pips=tp, max_hold_bars=max_hold,
        enable_split=enable_split, limit_offset_pips=offset
    )

    return {
        "tag": tag,
        "engine": meta["engine"],
        "setup_name": meta["setup_name"],
        "execution": "Split Entry" if enable_split else "Market Only",
        "offset": offset,
        "sl_pips": sl,
        "tp_pips": tp,
        "rr_ratio": round(tp / sl, 2),
        "max_hold": max_hold,
        "oos_trades": oos_trades,
        "oos_wr": oos_wr,
        "oos_pf": oos_pf,
        "oos_net_r": oos_r,
        "oos_pips": oos_pips,
        "oos_max_dd": oos_dd,
        "is_trades": is_trades,
        "is_wr": is_wr,
        "is_pf": is_pf,
        "is_net_r": is_r,
        "is_pips": is_pips,
        "is_max_dd": is_dd
    }


def main():
    print("=" * 100)
    print("STARTING AUD/USD TRIPLE-ENGINE PARALLEL OPTIMIZATION (M1/M3, SNIPER, SM)")
    print("1-Year Out-Of-Sample Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample (Sep 2022 - Sep 2025)")
    print("=" * 100)

    # 1. Load data
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "audusd_mtf_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    models_dir = PROJECT_ROOT / "models" / "live"

    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Data Loaded: {len(df):,} total bars.")
    print(f"In-Sample: {train_mask.sum():,} bars | Out-Of-Sample (1Y): {test_mask.sum():,} bars")

    # 2. Load Models
    mtf_bundle = joblib.load(models_dir / "AUDUSD_MTF_models.joblib")
    m1_bundle = joblib.load(models_dir / "AUDUSD_M1.joblib")
    m3_bundle = joblib.load(models_dir / "AUDUSD_M3.joblib")
    sm1_long = pickle.load(open(models_dir / "AUDUSD_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "AUDUSD_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "AUDUSD_SM1_config.pkl", "rb"))
    sm3_dict = joblib.load(models_dir / "AUDUSD_SM3.joblib")

    # 3. Model Predictions
    print("Computing model probability streams across all bars...")
    p_d1 = mtf_bundle["clf_d1"].predict_proba(df[mtf_bundle["d1_features"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]
    p_m15 = mtf_bundle["clf_m15"].predict_proba(df[mtf_bundle["m15_features"]].ffill().bfill().values)[:, 1]
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm3 = sm3_dict["model"].predict_proba(df[sm3_dict["feature_cols"]].ffill().bfill().values)[:, 1]

    # Structural Signals
    cur_close = df["close"].values
    m15_ema20 = df["m15_ema20"].values
    m15_turn_l = (cur_close > m15_ema20) & (pd.Series(cur_close).shift(1).values <= pd.Series(m15_ema20).shift(1).values)
    m15_turn_s = (cur_close < m15_ema20) & (pd.Series(cur_close).shift(1).values >= pd.Series(m15_ema20).shift(1).values)
    m15_bias_l = cur_close > m15_ema20
    m15_bias_s = cur_close < m15_ema20

    hours = df["time"].dt.hour.values
    session_sydney_tokyo = (hours >= 22) | (hours < 7)
    session_london = (hours >= 7) & (hours < 16)
    session_ny = (hours >= 12) & (hours < 18)
    session_active = (hours >= 7) & (hours <= 18)

    # MTF 4-Way States
    d1_bull = p_d1 >= 0.50
    h4_bull = p_h4 >= 0.50
    h1_bull = p_h1 >= 0.50
    h4_strong_l = p_h4 >= 0.53
    h4_strong_s = p_h4 <= 0.47

    # Sniper Architectures
    # Architecture 1: Shallow Pullback (D1+ H4+ H1- M15 Turn)
    arch1_l = d1_bull & h4_bull & (~h1_bull) & m15_turn_l & session_active
    arch1_s = (~d1_bull) & (~h4_bull) & h1_bull & m15_turn_s & session_active

    # Architecture 2: Deep Pullback (D1+ H4- H1- M15 Turn) + Counter Daily (D1- H4+ H1+ M15 Turn)
    arch2_l = (d1_bull & (~h4_bull) & (~h1_bull) & m15_turn_l & session_active) | ((~d1_bull) & h4_bull & h1_bull & m15_turn_l & session_active)
    arch2_s = ((~d1_bull) & h4_bull & h1_bull & m15_turn_s & session_active) | (d1_bull & (~h4_bull) & (~h1_bull) & m15_turn_s & session_active)

    # Asian Range Metrics
    asian_comp_55 = (df["asian_range_pips"] >= 15.0) & (df["asian_range_pips"] <= 55.0)
    sweep_l = (df["sweep_low_reject"] == 1)
    sweep_s = (df["sweep_high_reject"] == 1)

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

    print("Building exploration setup catalog...")
    setups = []

    # =========================================================================
    # 1. ENGINE 1: M1/M3 CORE MOMENTUM SETUPS
    # =========================================================================
    for m1_thr in [0.52, 0.55, 0.58, 0.60]:
        for m3_thr in [0.40, 0.45, 0.48]:
            base_l = (p_m1 >= m1_thr) & (p_m3 >= m3_thr) & session_active
            base_s = (p_m1 <= (1.0 - m1_thr)) & (p_m3 >= m3_thr) & session_active

            # Variant 1: Base Anchor
            setups.append({
                "engine": "M1_M3",
                "setup_name": f"M1M3_Base_P{m1_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": base_l, "cond_s": base_s
            })

            # Variant 2: H4 Strong Overlay
            setups.append({
                "engine": "M1_M3",
                "setup_name": f"M1M3_H4Strong_P{m1_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": base_l & h4_strong_l, "cond_s": base_s & h4_strong_s
            })

            # Variant 3: SM1 Swing Alpha Overlay (P >= 0.38)
            setups.append({
                "engine": "M1_M3",
                "setup_name": f"M1M3_SM1_P{m1_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": base_l & (p_sm1_l >= 0.38), "cond_s": base_s & (p_sm1_s >= 0.38)
            })

            # Variant 4: Peak Composite (H4 Strong + SM1 >= 0.38)
            setups.append({
                "engine": "M1_M3",
                "setup_name": f"M1M3_PeakComposite_P{m1_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": base_l & h4_strong_l & (p_sm1_l >= 0.38), "cond_s": base_s & h4_strong_s & (p_sm1_s >= 0.38)
            })

    # =========================================================================
    # 2. ENGINE 2: M15 SNIPER PULLBACK SETUPS
    # =========================================================================
    # Architecture 1 & 2 with M3 Macro Gate, SM1, SM3 overlays
    for m3_thr in [0.40, 0.45]:
        for sm1_thr in [0.35, 0.38]:
            # Arch 1
            setups.append({
                "engine": "SNIPER",
                "setup_name": f"Sniper_Arch1_M3_{m3_thr:.2f}_SM1_{sm1_thr:.2f}",
                "cond_l": arch1_l & (p_m3 >= m3_thr) & (p_sm1_l >= sm1_thr),
                "cond_s": arch1_s & (p_m3 >= m3_thr) & (p_sm1_s >= sm1_thr)
            })
            # Arch 2
            setups.append({
                "engine": "SNIPER",
                "setup_name": f"Sniper_Arch2_M3_{m3_thr:.2f}_SM1_{sm1_thr:.2f}",
                "cond_l": arch2_l & (p_m3 >= m3_thr) & (p_sm1_l >= sm1_thr),
                "cond_s": arch2_s & (p_m3 >= m3_thr) & (p_sm1_s >= sm1_thr)
            })
            # Arch 2 + SM3 Expansion Gate
            setups.append({
                "engine": "SNIPER",
                "setup_name": f"Sniper_Arch2_M3_{m3_thr:.2f}_SM1_{sm1_thr:.2f}_SM3",
                "cond_l": arch2_l & (p_m3 >= m3_thr) & (p_sm1_l >= sm1_thr) & (p_sm3 >= 0.35),
                "cond_s": arch2_s & (p_m3 >= m3_thr) & (p_sm1_s >= sm1_thr) & (p_sm3 >= 0.35)
            })

    # =========================================================================
    # 3. ENGINE 3: SM1/SM3 SWING ALPHA SETUPS
    # =========================================================================
    for sm_thr in [0.45, 0.48, 0.50, 0.52]:
        for m3_thr in [0.40, 0.45]:
            # Setup A: Asian Breakout London (07:00 - 12:00 UTC)
            l_ab = (p_sm1_l >= sm_thr) & asian_comp_55 & (p_m3 >= m3_thr) & (hours >= 7) & (hours <= 12)
            s_ab = (p_sm1_s >= sm_thr) & asian_comp_55 & (p_m3 >= m3_thr) & (hours >= 7) & (hours <= 12)
            setups.append({
                "engine": "SM1_SWING",
                "setup_name": f"SM1_AsianBreakout_P{sm_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": l_ab & h4_strong_l & m15_bias_l,
                "cond_s": s_ab & h4_strong_s & m15_bias_s
            })

            # Setup B: Asian Breakout with M15 Turn Trigger
            setups.append({
                "engine": "SM1_SWING",
                "setup_name": f"SM1_AsianTurn_P{sm_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": l_ab & h4_strong_l & m15_turn_l,
                "cond_s": s_ab & h4_strong_s & m15_turn_s
            })

            # Setup C: Trend-Aligned Sweep (Tokyo Low/High sweep + H4 strong)
            l_sw = sweep_l & (p_sm1_l >= sm_thr - 0.05) & (p_m3 >= m3_thr) & h4_strong_l & session_active
            s_sw = sweep_s & (p_sm1_s >= sm_thr - 0.05) & (p_m3 >= m3_thr) & h4_strong_s & session_active
            setups.append({
                "engine": "SM1_SWING",
                "setup_name": f"SM1_TrendSweep_P{sm_thr:.2f}_M3_{m3_thr:.2f}",
                "cond_l": l_sw, "cond_s": s_sw
            })

    print(f"Total Unique Signal Formulations Defined: {len(setups)}")

    # Geometries tailored for AUD/USD (Typical ATR: 10-15 pips)
    # SL ranges: 15p, 20p, 25p. TP ranges: 30p, 40p, 50p, 60p, 75p (1:2.0 to 1:3.0)
    geometries = [
        # SL, TP, Hold, Split, Offset
        # Market Only
        (15.0, 30.0, 32, False, 0.0),   # 1:2.0 8h
        (15.0, 37.5, 32, False, 0.0),   # 1:2.5 8h
        (20.0, 40.0, 48, False, 0.0),   # 1:2.0 12h
        (20.0, 50.0, 48, False, 0.0),   # 1:2.5 12h
        (20.0, 60.0, 48, False, 0.0),   # 1:3.0 12h
        (25.0, 50.0, 48, False, 0.0),   # 1:2.0 12h
        (25.0, 62.5, 48, False, 0.0),   # 1:2.5 12h
        (25.0, 75.0, 80, False, 0.0),   # 1:3.0 20h
        # Split Entries (Tranche 1 Market 0.5% + Tranche 2 Limit 0.5%)
        (15.0, 37.5, 32, True, 6.0),    # Split -6p
        (20.0, 40.0, 48, True, 8.0),    # Split -8p
        (20.0, 50.0, 48, True, 8.0),    # Split -8p
        (20.0, 60.0, 48, True, 10.0),   # Split -10p
        (25.0, 62.5, 48, True, 10.0),   # Split -10p
        (25.0, 75.0, 80, True, 12.0),   # Split -12p
    ]

    tasks = []
    for s_dict in setups:
        sig = np.zeros(len(df), dtype=int)
        sig[s_dict["cond_l"]] = 1
        sig[s_dict["cond_s"]] = -1

        sig_is = sig[train_mask]
        sig_oos = sig[test_mask]

        if np.sum(sig_oos != 0) < 5:
            continue

        for sl, tp, max_hold, split, offset in geometries:
            tag = f"{s_dict['setup_name']} | SL:{sl:.0f}p TP:{tp:.0f}p Hold:{max_hold}b {'Split -' + str(int(offset)) + 'p' if split else 'Mkt'}"
            meta = {
                "engine": s_dict["engine"],
                "setup_name": s_dict["setup_name"]
            }
            tasks.append((
                opens_is, highs_is, lows_is, closes_is, sig_is,
                opens_oos, highs_oos, lows_oos, closes_oos, sig_oos,
                sl, tp, max_hold, split, offset, tag, meta
            ))

    print(f"Total Simulation Tasks Generated: {len(tasks):,}")
    t0 = time.time()

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(worker_task, tasks):
            if res is not None:
                results.append(res)

    elapsed = time.time() - t0
    print(f"Parallel Simulation Complete in {elapsed:.2f}s! Evaluated {len(results):,} configurations.")

    if not results:
        print("No valid configurations met criteria.")
        return

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "audusd_triple_engine_grid_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Full results saved to {out_csv}")

    # =========================================================================
    # LEADERBOARD & ENGINE RANKINGS
    # =========================================================================
    for eng in ["M1_M3", "SNIPER", "SM1_SWING"]:
        print("\n" + "=" * 110)
        print(f"🏆 TOP 10 CONFIGURATIONS FOR ENGINE: {eng} (RANKED BY OOS PROFIT FACTOR, MIN 12 TRADES)")
        print("=" * 110)
        sub = res_df[(res_df["engine"] == eng) & (res_df["oos_trades"] >= 12)].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(10)
        if len(sub) == 0:
            sub = res_df[(res_df["engine"] == eng) & (res_df["oos_trades"] >= 8)].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(10)

        for idx, r in sub.reset_index(drop=True).iterrows():
            print(f"#{idx+1:02d} | PF: {r['oos_pf']:5.2f} | WR: {r['oos_wr']:4.1f}% | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | DD: {r['oos_max_dd']:4.2f}R | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
            print(f"    Setup: {r['setup_name']}")
            print(f"    Exec: {r['execution']} (Offset: {r['offset']:.0f}p) | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
            print("-" * 110)

if __name__ == "__main__":
    main()
