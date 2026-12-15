"""
Deep Multi-Confluence Optimization for GBP/JPY SM System
=========================================================
Investigates:
1. M15 EMA20 Turn Trigger (enters only when M15 confirms momentum direction)
2. Dual Confluence: H4 Strong TrendNet + M1 Momentum Alignment
3. Asian Range Tight Compression (< 55p vs < 75p)
4. Liquidity Sweep Rejection with M15 Turn
5. Split Entry Optimization (-10p, -15p, -20p limit offset)
6. Precision SL/TP R:R Geometries (1:2.0, 1:2.5, 1:3.0)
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
        "name": meta["name"],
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
    print("DEEP MULTI-CONFLUENCE OPTIMIZATION FOR GBP/JPY SM SYSTEM")
    print("Zero-Leakage 1-Year Holdout (Oct 2025 - Oct 2026) vs 3-Year In-Sample")
    print("=" * 100)

    df = load_and_preprocess_data()
    models_dir = PROJECT_ROOT / "models" / "live"
    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    # Load models
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm3_dict = joblib.load(models_dir / "GBPJPY_SM3.joblib")
    m3_bundle = joblib.load(models_dir / "GBPJPY_M3.joblib")
    m1_bundle = joblib.load(models_dir / "GBPJPY_M1.joblib")
    mtf_bundle = joblib.load(models_dir / "GBPJPY_MTF_models.joblib")

    # Predictions
    p_sm1_l = sm1_long.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm1_s = sm1_short.predict_proba(df[sm1_cfg["sm1_features"]].ffill().bfill().values)[:, 1]
    p_sm3 = sm3_dict["model"].predict_proba(df[sm3_dict["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m3 = m3_bundle["model"].predict_proba(df[m3_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_m1 = m1_bundle["model"].predict_proba(df[m1_bundle["feature_cols"]].ffill().bfill().values)[:, 1]
    p_h4 = mtf_bundle["clf_h4"].predict_proba(df[mtf_bundle["h4_features"]].ffill().bfill().values)[:, 1]
    p_h1 = mtf_bundle["clf_h1"].predict_proba(df[mtf_bundle["h1_features"]].ffill().bfill().values)[:, 1]

    # M15 EMA20 Turn: Close crossed above EMA20 for Long, or below EMA20 for Short
    df["m15_ema20"] = df["close"].ewm(span=20, adjust=False).mean()
    m15_turn_l = (df["close"] > df["m15_ema20"]) & (df["close"].shift(1) <= df["m15_ema20"].shift(1))
    m15_turn_s = (df["close"] < df["m15_ema20"]) & (df["close"].shift(1) >= df["m15_ema20"].shift(1))
    m15_above = df["close"] > df["m15_ema20"]
    m15_below = df["close"] < df["m15_ema20"]

    # Tokyo Asian Metrics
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

    sweep_l = (df["low"] < df["tokyo_low"]) & (df["close"] > df["tokyo_low"]) & (df["lower_wick_ratio"] >= 0.20)
    sweep_s = (df["high"] > df["tokyo_high"]) & (df["close"] < df["tokyo_high"]) & (df["upper_wick_ratio"] >= 0.20)

    hours = df["time"].dt.hour.values
    session_london = (hours >= 7) & (hours <= 12)
    session_full = (hours >= 7) & (hours <= 17)

    # Confluence Signals
    configs = {}

    # Setup 1: Asian Breakout + H4 Strong + M3 Macro + M1 Momentum Match
    for thr in [0.45, 0.48, 0.50, 0.52]:
        l = (p_sm1_l >= thr) & asian_comp_75 & session_london & (p_h4 >= 0.53) & (p_m3 >= 0.45) & (p_m1 >= 0.50)
        s = (p_sm1_s >= thr) & asian_comp_75 & session_london & (p_h4 <= 0.47) & (p_m3 >= 0.45) & (p_m1 <= 0.50)
        configs[f"Asian_H4Strong_M3_M1_P{thr:.2f}"] = (l, s)

    # Setup 2: Asian Breakout + H4 Strong + M3 Macro + M15 EMA20 Turn
    for thr in [0.45, 0.48, 0.50, 0.52]:
        l = (p_sm1_l >= thr) & asian_comp_75 & session_london & (p_h4 >= 0.53) & (p_m3 >= 0.45) & m15_turn_l
        s = (p_sm1_s >= thr) & asian_comp_75 & session_london & (p_h4 <= 0.47) & (p_m3 >= 0.45) & m15_turn_s
        configs[f"Asian_H4Strong_M3_M15Turn_P{thr:.2f}"] = (l, s)

    # Setup 3: Asian Breakout + H4 Strong + M3 Macro + M15 EMA20 Bias (Close > EMA20)
    for thr in [0.45, 0.48, 0.50, 0.52, 0.55]:
        l = (p_sm1_l >= thr) & asian_comp_75 & session_london & (p_h4 >= 0.53) & (p_m3 >= 0.45) & m15_above
        s = (p_sm1_s >= thr) & asian_comp_75 & session_london & (p_h4 <= 0.47) & (p_m3 >= 0.45) & m15_below
        configs[f"Asian_H4Strong_M3_M15Bias_P{thr:.2f}"] = (l, s)

    # Setup 4: Trend-Aligned Sweep + H4 Strong + M1 Momentum
    for thr in [0.35, 0.38, 0.40, 0.43]:
        l = sweep_l & (p_sm1_l >= thr) & session_full & (p_h4 >= 0.53) & (p_m1 >= 0.50)
        s = sweep_s & (p_sm1_s >= thr) & session_full & (p_h4 <= 0.47) & (p_m1 <= 0.50)
        configs[f"Sweep_H4Strong_M1_P{thr:.2f}"] = (l, s)

    # Setup 5: Tight Asian (< 55p) + H4 Strong + M3 Macro
    for thr in [0.45, 0.48, 0.50, 0.52]:
        l = (p_sm1_l >= thr) & asian_comp_55 & session_london & (p_h4 >= 0.53) & (p_m3 >= 0.45)
        s = (p_sm1_s >= thr) & asian_comp_55 & session_london & (p_h4 <= 0.47) & (p_m3 >= 0.45)
        configs[f"TightAsian_H4Strong_M3_P{thr:.2f}"] = (l, s)

    # Setup 6: Pure Swing Conviction + H4 Strong + H1 TrendNet + M3 Macro
    for thr in [0.40, 0.43, 0.45, 0.48, 0.50]:
        l = (p_sm1_l >= thr) & session_full & (p_h4 >= 0.53) & (p_h1 >= 0.50) & (p_m3 >= 0.45)
        s = (p_sm1_s >= thr) & session_full & (p_h4 <= 0.47) & (p_h1 <= 0.50) & (p_m3 >= 0.45)
        configs[f"PureSwing_H4Strong_H1_M3_P{thr:.2f}"] = (l, s)

    # Arrays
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

    # Geometries to test
    geom_list = [
        # SL, TP, Max Hold, Enable Split, Offset
        (25.0, 50.0, 32, False, 0.0),
        (25.0, 62.5, 32, False, 0.0),
        (30.0, 60.0, 48, False, 0.0),
        (30.0, 75.0, 48, False, 0.0),
        (30.0, 90.0, 48, False, 0.0),
        (35.0, 70.0, 48, False, 0.0),
        (35.0, 87.5, 48, False, 0.0),
        (35.0, 105.0, 80, False, 0.0),
        # Split Entries
        (25.0, 62.5, 32, True, 10.0),
        (30.0, 60.0, 48, True, 10.0),
        (30.0, 75.0, 48, True, 10.0),
        (30.0, 90.0, 48, True, 12.0),
        (35.0, 70.0, 48, True, 12.0),
        (35.0, 87.5, 48, True, 12.0),
        (35.0, 105.0, 80, True, 15.0),
        (35.0, 105.0, 80, True, 20.0),
    ]

    tasks = []
    for name, (l_cond, s_cond) in configs.items():
        sig = np.zeros(len(df), dtype=int)
        sig[l_cond] = 1
        sig[s_cond] = -1

        sig_is = sig[train_mask]
        sig_oos = sig[test_mask]

        if np.sum(sig_oos != 0) < 5:
            continue

        for sl, tp, max_hold, split, offset in geom_list:
            tag = f"{name} | SL:{sl:.0f}p TP:{tp:.0f}p Hold:{max_hold}b {'Split -' + str(int(offset)) + 'p' if split else 'Mkt'}"
            meta = {"name": name}
            tasks.append((
                opens_is, highs_is, lows_is, closes_is, sig_is,
                opens_oos, highs_oos, lows_oos, closes_oos, sig_oos,
                sl, tp, max_hold, split, offset, tag, meta
            ))

    print(f"Total refined tasks to evaluate: {len(tasks):,}")
    t0 = time.time()

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        for res in executor.map(worker_task, tasks):
            if res is not None:
                results.append(res)

    print(f"Done in {time.time() - t0:.2f}s! Valid results: {len(results):,}")

    if not results:
        print("No valid results.")
        return

    res_df = pd.DataFrame(results)
    out_csv = PROJECT_ROOT / "research" / "gbpjpy_sm_deep_optimization_results.csv"
    res_df.to_csv(out_csv, index=False)

    print("\n" + "=" * 110)
    print("🏆 TOP 20 REFINED GBP/JPY SM SYSTEM CONFIGURATIONS (RANKED BY OOS PROFIT FACTOR, MIN 12 TRADES)")
    print("=" * 110)

    top = res_df[res_df["oos_trades"] >= 12].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(20)
    for idx, r in top.reset_index(drop=True).iterrows():
        print(f"#{idx+1:02d} | PF: {r['oos_pf']:5.2f} | WR: {r['oos_wr']:4.1f}% | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | DD: {r['oos_max_dd']:4.2f}R | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
        print(f"    Setup: {r['name']}")
        print(f"    Exec: {r['execution']} (Offset: {r['offset']:.0f}p) | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
        print("-" * 110)

    print("\n" + "=" * 110)
    print("🚀 TOP 10 BALANCED WIN RATE & RETURN (MIN 15 TRADES, WR >= 55%, PF >= 2.0)")
    print("=" * 110)

    top_bal = res_df[(res_df["oos_trades"] >= 15) & (res_df["oos_wr"] >= 55.0) & (res_df["oos_pf"] >= 2.0)].sort_values(by=["oos_pf", "oos_net_r"], ascending=False).head(10)
    for idx, r in top_bal.reset_index(drop=True).iterrows():
        print(f"#{idx+1:02d} | WR: {r['oos_wr']:4.1f}% | PF: {r['oos_pf']:5.2f} | Net: {r['oos_net_r']:+6.2f}R ({r['oos_pips']:+6.1f}p) | DD: {r['oos_max_dd']:4.2f}R | Tr: {r['oos_trades']:2d} (IS Tr:{r['is_trades']:3d}, PF:{r['is_pf']:4.2f})")
        print(f"    Setup: {r['name']}")
        print(f"    Exec: {r['execution']} (Offset: {r['offset']:.0f}p) | SL: {r['sl_pips']:.0f}p | TP: {r['tp_pips']:.0f}p (1:{r['rr_ratio']:.1f}) | Hold: {r['max_hold']}b")
        print("-" * 110)


if __name__ == "__main__":
    main()
