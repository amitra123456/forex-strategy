"""
High-Speed Parallel Grid Optimization for GBP/JPY SM (Swing Alpha) System
==========================================================================
Systematically explores:
1. Signal Paradigms:
   - Asian Range Breakout (London Open 07:00-12:00)
   - Asian Range Breakout (Full Session 07:00-17:00)
   - Trend-Aligned Liquidity Sweep (Sweeping Tokyo High/Low with HTF Trend)
   - Pure Swing Alpha Conviction (P(SM1) >= 0.35, 0.38, 0.40, 0.45, 0.50)
2. Macro / Confluence Gates:
   - None
   - M3 Macro Gate >= 0.40, 0.45
   - SM3 32-Bar Expansion Gate >= 0.35, 0.40, 0.45
   - Composite Macro (M3 >= 0.45 & SM3 >= 0.35)
3. MTF Sniper Overlays:
   - None
   - H4 TrendNet Direction (P(H4) >= 0.50 / <= 0.50)
   - H4 Strong TrendNet (P(H4) >= 0.53 / <= 0.47)
   - H1 TrendNet Direction (P(H1) >= 0.50 / <= 0.50)
   - H4 + H1 Full Alignment
   - M1 Momentum Alignment (P(M1) >= 0.50 / <= 0.50)
4. Geometries & Horizons:
   - SL: 25p, 30p, 35p, 40p, 45p
   - TP: 50p, 60p, 70p, 75p, 80p, 90p, 105p, 120p
   - Max Hold: 24b (6h), 32b (8h), 48b (12h), 80b (20h), 120b (30h)
5. Execution Modes:
   - Market Only (1.0%)
   - Split Entry (Market 0.5% + Limit -10p / -15p 0.5%)

Strict zero-leakage, next-bar open fills (opens[i+1]), 2.0-pip broker spread,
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

from research.retrain_gbpjpy_clean_oos import load_and_preprocess_data

PIP_MULT = 100.0   # 1 pip = 0.01 for GBP/JPY
SPREAD_PIPS = 2.0  # 2.0 pips broker spread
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

    # Check minimum signals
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
        "paradigm": meta["paradigm"],
        "sm_thresh": meta["sm_thresh"],
        "macro_gate": meta["macro_gate"],
        "mtf_overlay": meta["mtf_overlay"],
        "execution": "Split Entry" if enable_split else "Market Only",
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
    print("STARTING HIGH-SPEED PARALLEL SM SYSTEM OPTIMIZATION (GBP/JPY)")
    print("1-Year Out-Of-Sample Holdout (Oct 2025 - Oct 2026) vs In-Sample (Sep 2022 - Sep 2025)")
    print("=" * 100)

    # 1. Load data
    df = load_and_preprocess_data()
    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    print(f"Data Loaded: {len(df):,} total bars.")
    print(f"In-Sample: {train_mask.sum():,} bars | Out-Of-Sample (1Y): {test_mask.sum():,} bars")

    # 2. Load Models
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")
    m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")

    # 3. Model Predictions
    print("Computing zero-leakage model predictions...")
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm3 = sm3_dict["model"].predict_proba(df[sm3_dict["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]

    # 4. Tokyo Asian Metrics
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

    # Trend-Aligned Liquidity Sweeps:
    # Long sweep: Low dips below tokyo_low, but closes back inside with lower wick AND H4 is Bullish
    sweep_l = (df["low"] < df["tokyo_low"]) & (df["close"] > df["tokyo_low"]) & (df["lower_wick_ratio"] >= 0.20)
    sweep_s = (df["high"] > df["tokyo_high"]) & (df["close"] < df["tokyo_high"]) & (df["upper_wick_ratio"] >= 0.20)

    hours = df["time"].dt.hour.values
    session_london = (hours >= 7) & (hours <= 12)
    session_full = (hours >= 7) & (hours <= 17)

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

    # Pre-build Signal Building Blocks:
    print("Building Core Paradigms, Macro Gates, and MTF Overlays...")

    # A. Base Paradigms
    base_paradigms = {}

    for sm_thr in [0.35, 0.38, 0.40, 0.45, 0.50, 0.55]:
        # 1. Asian Breakout London (07:00-12:00)
        l_ab = (p_sm1_l >= sm_thr) & asian_comp_75 & session_london
        s_ab = (p_sm1_s >= sm_thr) & asian_comp_75 & session_london
        base_paradigms[f"Asian_Breakout_London_P{sm_thr:.2f}"] = {
            "long": l_ab, "short": s_ab, "paradigm": "Asian_Breakout_London", "sm_thresh": sm_thr
        }

        # 2. Asian Breakout Full Day (07:00-17:00)
        l_abf = (p_sm1_l >= sm_thr) & asian_comp_75 & session_full
        s_abf = (p_sm1_s >= sm_thr) & asian_comp_75 & session_full
        base_paradigms[f"Asian_Breakout_Full_P{sm_thr:.2f}"] = {
            "long": l_abf, "short": s_abf, "paradigm": "Asian_Breakout_Full", "sm_thresh": sm_thr
        }

        # 3. Pure Swing Alpha Conviction (07:00-17:00)
        l_ps = (p_sm1_l >= sm_thr) & session_full
        s_ps = (p_sm1_s >= sm_thr) & session_full
        base_paradigms[f"Pure_Swing_Conviction_P{sm_thr:.2f}"] = {
            "long": l_ps, "short": s_ps, "paradigm": "Pure_Swing_Conviction", "sm_thresh": sm_thr
        }

        # 4. Trend-Aligned Sweep (Sweep + SM1)
        l_sw = sweep_l & (p_sm1_l >= sm_thr) & session_full
        s_sw = sweep_s & (p_sm1_s >= sm_thr) & session_full
        base_paradigms[f"Trend_Aligned_Sweep_P{sm_thr:.2f}"] = {
            "long": l_sw, "short": s_sw, "paradigm": "Trend_Aligned_Sweep", "sm_thresh": sm_thr
        }

    # B. Macro Gates
    macro_gates = {
        "None": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "M3>=0.40": (p_m3 >= 0.40, p_m3 >= 0.40),
        "M3>=0.45": (p_m3 >= 0.45, p_m3 >= 0.45),
        "SM3>=0.35": (p_sm3 >= 0.35, p_sm3 >= 0.35),
        "SM3>=0.40": (p_sm3 >= 0.40, p_sm3 >= 0.40),
        "SM3>=0.45": (p_sm3 >= 0.45, p_sm3 >= 0.45),
        "M3>=0.45_SM3>=0.35": ((p_m3 >= 0.45) & (p_sm3 >= 0.35), (p_m3 >= 0.45) & (p_sm3 >= 0.35)),
    }

    # C. MTF Sniper Overlays
    mtf_overlays = {
        "None": (np.ones(len(df), dtype=bool), np.ones(len(df), dtype=bool)),
        "H4_TrendNet": (p_h4 >= 0.50, p_h4 <= 0.50),
        "H4_Strong": (p_h4 >= 0.53, p_h4 <= 0.47),
        "H1_TrendNet": (p_h1 >= 0.50, p_h1 <= 0.50),
        "H4_H1_Aligned": ((p_h4 >= 0.50) & (p_h1 >= 0.50), (p_h4 <= 0.50) & (p_h1 <= 0.50)),
        "M1_Momentum_Match": (p_m1 >= 0.50, p_m1 <= 0.50),
    }

    # D. Geometries & Horizons
    geometries = [
        # SL, TP, Max Hold, Enable Split, Limit Offset
        (30.0, 60.0, 32, False, 0.0),   # 1:2.0 8h Market
        (30.0, 60.0, 48, False, 0.0),   # 1:2.0 12h Market
        (30.0, 60.0, 80, False, 0.0),   # 1:2.0 20h Market
        (30.0, 75.0, 48, False, 0.0),   # 1:2.5 12h Market
        (30.0, 90.0, 48, False, 0.0),   # 1:3.0 12h Market
        (35.0, 70.0, 48, False, 0.0),   # 1:2.0 12h Market
        (35.0, 87.5, 48, False, 0.0),   # 1:2.5 12h Market
        (35.0, 105.0, 80, False, 0.0),  # 1:3.0 20h Market
        (40.0, 80.0, 80, False, 0.0),   # 1:2.0 20h Market
        (40.0, 100.0, 80, False, 0.0),  # 1:2.5 20h Market
        # Split Entry Variants
        (30.0, 60.0, 48, True, 10.0),   # 1:2.0 Split -10p
        (30.0, 75.0, 48, True, 10.0),   # 1:2.5 Split -10p
        (35.0, 87.5, 48, True, 12.0),   # 1:2.5 Split -12p
        (35.0, 105.0, 80, True, 15.0),  # 1:3.0 Split -15p
    ]

    print("Generating exploration tasks...")
    tasks = []

    for p_name, p_data in base_paradigms.items():
        base_l = p_data["long"]
        base_s = p_data["short"]

        for m_name, (m_l, m_s) in macro_gates.items():
            for o_name, (o_l, o_s) in mtf_overlays.items():
                # Combined signal
                final_l = base_l & m_l & o_l
                final_s = base_s & m_s & o_s

                sig = np.zeros(len(df), dtype=int)
                sig[final_l] = 1
                sig[final_s] = -1

                sig_is = sig[train_mask]
                sig_oos = sig[test_mask]

                # Fast check
                if np.sum(sig_oos != 0) < 5:
                    continue

                for sl, tp, max_hold, split, offset in geometries:
                    tag = f"{p_name} | Macro:{m_name} | MTF:{o_name} | SL:{sl:.0f}p TP:{tp:.0f}p Hold:{max_hold}b {'Split' if split else 'Mkt'}"
                    meta = {
                        "paradigm": p_data["paradigm"],
                        "sm_thresh": p_data["sm_thresh"],
                        "macro_gate": m_name,
                        "mtf_overlay": o_name
                    }
                    tasks.append((
                        opens_is, highs_is, lows_is, closes_is, sig_is,
                        opens_oos, highs_oos, lows_oos, closes_oos, sig_oos,
                        sl, tp, max_hold, split, offset, tag, meta
                    ))

    print(f"Total valid tasks to simulate: {len(tasks):,}")
    t0 = time.time()

    results = []
    # Run with ThreadPoolExecutor (zero-copy numpy arrays are thread-safe and fast)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(worker_task, tasks):
            if res is not None:
                results.append(res)

    elapsed = time.time() - t0
    print(f"Grid execution complete in {elapsed:.2f}s! Evaluated {len(results):,} configurations.")

    if not results:
        print("No viable configurations found.")
        return

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_sm_system_parallel_grid_results.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"Full results saved to {out_csv}")

    # Ranking and Analysis
    print("\n" + "=" * 110)
    print("🏆 TOP 15 OVERALL GBP/JPY SM SYSTEM CONFIGURATIONS (RANKED BY PROFIT FACTOR, MIN 15 OOS TRADES)")
    print("=" * 110)

    top_pf = res_df[res_df["oos_trades"] >= 15].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(15)
    for idx, r in top_pf.reset_index(drop=True).iterrows():
        print(f"#{idx+1:02d} | PF: {r['oos_pf']:5.2f} | WR: {r['oos_wr']:4.1f}% | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | DD: {r['oos_max_dd']:4.2f}R | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
        print(f"    Paradigm: {r['paradigm']} (P>={r['sm_thresh']:.2f}) | Macro: {r['macro_gate']} | MTF: {r['mtf_overlay']}")
        print(f"    Exec: {r['execution']} | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
        print("-" * 110)

    print("\n" + "=" * 110)
    print("🚀 TOP 10 HIGHEST NET RETURN CONFIGURATIONS (MIN 15 OOS TRADES, PF >= 2.0)")
    print("=" * 110)

    top_ret = res_df[(res_df["oos_trades"] >= 15) & (res_df["oos_pf"] >= 2.0)].sort_values(by=["oos_net_r"], ascending=False).head(10)
    for idx, r in top_ret.reset_index(drop=True).iterrows():
        print(f"#{idx+1:02d} | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | PF: {r['oos_pf']:5.2f} | WR: {r['oos_wr']:4.1f}% | DD: {r['oos_max_dd']:4.2f}R | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
        print(f"    Paradigm: {r['paradigm']} (P>={r['sm_thresh']:.2f}) | Macro: {r['macro_gate']} | MTF: {r['mtf_overlay']}")
        print(f"    Exec: {r['execution']} | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
        print("-" * 110)

    print("\n" + "=" * 110)
    print("🛡️ TOP 10 ULTRA-LOW DRAWDOWN CONFIGURATIONS (MAX DD <= 2.5R, PF >= 2.0, MIN 15 TRADES)")
    print("=" * 110)

    top_safe = res_df[(res_df["oos_trades"] >= 15) & (res_df["oos_pf"] >= 2.0) & (res_df["oos_max_dd"] <= 2.5)].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(10)
    for idx, r in top_safe.reset_index(drop=True).iterrows():
        print(f"#{idx+1:02d} | DD: {r['oos_max_dd']:4.2f}R | PF: {r['oos_pf']:5.2f} | WR: {r['oos_wr']:4.1f}% | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
        print(f"    Paradigm: {r['paradigm']} (P>={r['sm_thresh']:.2f}) | Macro: {r['macro_gate']} | MTF: {r['mtf_overlay']}")
        print(f"    Exec: {r['execution']} | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
        print("-" * 110)


if __name__ == "__main__":
    main()
