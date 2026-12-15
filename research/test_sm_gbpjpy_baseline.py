"""
Test and Benchmark the Baseline SM System on GBP/JPY
=====================================================
Evaluates the existing baseline and explores key dimensions:
1. Asian Range Compression Breakout / Expansion
2. Asian Liquidity Sweep Rejection (High/Low wicks)
3. Macro Confluence Gate (M3 / SM3)
4. MTF TrendNet Overlays (H4 / H1)
5. SL / TP Geometries & Horizons
"""

import sys
import os
import time
from pathlib import Path
from datetime import datetime, timezone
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
SPREAD_PIPS = 2.0  # 2.0 pips broker spread
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def simulate_fast(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    signals: np.ndarray,
    sl_pips: float,
    tp_pips: float,
    max_hold_bars: int = 80,
    cooldown_bars: int = 1
):
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT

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

        # Spread accounting: Buy enters at ask (p_open + spread), exits at bid
        # Sell enters at bid (p_open), exits at ask (price + spread)
        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist
            mkt_tp = mkt_entry - tp_dist

        mkt_done = False
        exit_bar = entry_bar + max_hold_bars
        mkt_pnl_r = 0.0
        mkt_pnl_pips = 0.0

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]

            # Pessimistic evaluation: SL checked before TP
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

        trades.append((entry_bar, mkt_pnl_r, mkt_pnl_pips))
        i = exit_bar + cooldown_bars

    if len(trades) == 0:
        return {
            "trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0
        }

    r_arr = np.array([t[1] for t in trades])
    pips_arr = np.array([t[2] for t in trades])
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

    return {
        "trades": n_tr,
        "wr": round(wr, 1),
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd_r
    }

def main():
    print("=" * 90)
    print("ANALYZING GBP/JPY SM (SWING ALPHA) SYSTEM")
    print("1-Year Out-Of-Sample Holdout (Oct 2025 - Oct 2026) vs In-Sample (Sep 2022 - Sep 2025)")
    print("=" * 90)

    # 1. Load data
    df = load_and_preprocess_data()

    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Data Loaded: {len(df):,} total bars.")
    print(f"In-Sample: {train_mask.sum():,} bars | Out-Of-Sample (1Y): {test_mask.sum():,} bars")

    # 2. Load live models
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")

    # 3. Model Predictions
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm3 = sm3_dict["model"].predict_proba(df[sm3_dict["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]

    # 4. Asian Metrics & Sweep Detection
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * PIP_MULT

    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()

    asian_comp_75 = (df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0)
    asian_comp_55 = (df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 55.0)

    # Tokyo High/Low Pierced and Rejected (Liquidity Sweep)
    # Long sweep: Low dips below tokyo_low, but close finishes above tokyo_low with lower rejection wick
    sweep_l = (df["low"] < df["tokyo_low"]) & (df["close"] > df["tokyo_low"]) & (df["lower_wick_ratio"] >= 0.25)
    sweep_s = (df["high"] > df["tokyo_high"]) & (df["close"] < df["tokyo_high"]) & (df["upper_wick_ratio"] >= 0.25)

    hours = df["time"].dt.hour.values
    session_london = (hours >= 7) & (hours <= 12)
    session_full = (hours >= 7) & (hours <= 17)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values

    # Test Baseline: As recorded in dual_config.json
    # "PROB_THRESH": 0.55, "ASIAN_RANGE_MIN_PIPS": 20.0, "ASIAN_RANGE_MAX_PIPS": 75.0, "SL_PIPS": 45.0, "TP_PIPS": 68.0, "MAX_HOLD_BARS": 120
    sig_baseline = np.zeros(len(df), dtype=int)
    base_l = (p_sm1_l >= 0.55) & asian_comp_75 & session_london
    base_s = (p_sm1_s >= 0.55) & asian_comp_75 & session_london
    sig_baseline[base_l] = 1
    sig_baseline[base_s] = -1

    # Simulate Baseline on In-Sample and Holdout
    res_base_oos = simulate_fast(opens[test_mask], highs[test_mask], lows[test_mask], closes[test_mask],
                                 sig_baseline[test_mask], sl_pips=45.0, tp_pips=68.0, max_hold_bars=120)
    res_base_is = simulate_fast(opens[train_mask], highs[train_mask], lows[train_mask], closes[train_mask],
                                sig_baseline[train_mask], sl_pips=45.0, tp_pips=68.0, max_hold_bars=120)

    print("\n--- BASELINE REPLICATION (From dual_config.json: SL: 45p, TP: 68p, Prob >= 0.55, 120 bars) ---")
    print(f"OOS 1Y : Trades: {res_base_oos['trades']} | WR: {res_base_oos['wr']}% | PF: {res_base_oos['pf']} | Net: {res_base_oos['net_r']} R ({res_base_oos['net_pips']}p) | Max DD: {res_base_oos['max_dd_r']} R")
    print(f"IS 3Y  : Trades: {res_base_is['trades']} | WR: {res_base_is['wr']}% | PF: {res_base_is['pf']} | Net: {res_base_is['net_r']} R ({res_base_is['net_pips']}p) | Max DD: {res_base_is['max_dd_r']} R")

    # Now let's explore different triggering paradigms:
    print("\n" + "=" * 90)
    print("EXPLORING SM PARADIGMS ON 1-YEAR OOS HOLDOUT")
    print("=" * 90)

    paradigms = [
        # Paradigm 1: Asian Compression Breakout (London Open 07:00-12:00)
        ("1. Asian Breakout (P>=0.50, Comp<=75p, London)", (p_sm1_l >= 0.50) & asian_comp_75 & session_london, (p_sm1_s >= 0.50) & asian_comp_75 & session_london),
        ("2. Asian Breakout (P>=0.52, Comp<=75p, London)", (p_sm1_l >= 0.52) & asian_comp_75 & session_london, (p_sm1_s >= 0.52) & asian_comp_75 & session_london),
        ("3. Asian Breakout (P>=0.55, Comp<=75p, London)", (p_sm1_l >= 0.55) & asian_comp_75 & session_london, (p_sm1_s >= 0.55) & asian_comp_75 & session_london),
        
        # Paradigm 2: Asian Tight Compression (Comp <= 55p)
        ("4. Tight Asian Breakout (P>=0.50, Comp<=55p, London)", (p_sm1_l >= 0.50) & asian_comp_55 & session_london, (p_sm1_s >= 0.50) & asian_comp_55 & session_london),
        ("5. Tight Asian Breakout (P>=0.52, Comp<=55p, London)", (p_sm1_l >= 0.52) & asian_comp_55 & session_london, (p_sm1_s >= 0.52) & asian_comp_55 & session_london),

        # Paradigm 3: Asian Liquidity Sweep Rejection (Sweep Tokyo High/Low + Rejection Wick)
        ("6. Liquidity Sweep Rejection (Sweep + P>=0.35, Full Session)", sweep_l & (p_sm1_l >= 0.35) & session_full, sweep_s & (p_sm1_s >= 0.35) & session_full),
        ("7. Liquidity Sweep Rejection (Sweep + P>=0.40, Full Session)", sweep_l & (p_sm1_l >= 0.40) & session_full, sweep_s & (p_sm1_s >= 0.40) & session_full),
        ("8. Liquidity Sweep Rejection (Sweep + P>=0.45, Full Session)", sweep_l & (p_sm1_l >= 0.45) & session_full, sweep_s & (p_sm1_s >= 0.45) & session_full),

        # Paradigm 4: Pure Swing Alpha Conviction (Full London + NY Session 07:00-17:00)
        ("9. Pure Swing Conviction (P>=0.40, Full Session)", (p_sm1_l >= 0.40) & session_full, (p_sm1_s >= 0.40) & session_full),
        ("10. Pure Swing Conviction (P>=0.45, Full Session)", (p_sm1_l >= 0.45) & session_full, (p_sm1_s >= 0.45) & session_full),
        ("11. Pure Swing Conviction (P>=0.50, Full Session)", (p_sm1_l >= 0.50) & session_full, (p_sm1_s >= 0.50) & session_full),
        ("12. Pure Swing Conviction (P>=0.55, Full Session)", (p_sm1_l >= 0.55) & session_full, (p_sm1_s >= 0.55) & session_full),
    ]

    # Test across SL: 30p, 35p, 40p with 1:2.0 R:R and 1:2.5 R:R
    for name, cond_l, cond_s in paradigms:
        sig = np.zeros(len(df), dtype=int)
        sig[cond_l] = 1
        sig[cond_s] = -1

        for sl, tp in [(30.0, 60.0), (35.0, 70.0), (35.0, 87.5), (40.0, 80.0)]:
            res = simulate_fast(opens[test_mask], highs[test_mask], lows[test_mask], closes[test_mask],
                                sig[test_mask], sl_pips=sl, tp_pips=tp, max_hold_bars=80)
            if res["trades"] >= 5:
                print(f"{name:55s} | SL:{sl:.0f}p TP:{tp:.0f}p | Tr:{res['trades']:2d} | WR:{res['wr']:4.1f}% | PF:{res['pf']:5.2f} | Net:{res['net_r']:+6.2f}R ({res['net_pips']:+6.1f}p) | DD:{res['max_dd_r']:4.2f}R")

if __name__ == "__main__":
    main()
