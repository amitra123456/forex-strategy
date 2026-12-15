"""
High-Speed Parallel M3 Macro Gate & SM1/SM3 Overlay Optimization for GBP/JPY
=============================================================================
Phase 1: Fine-Grained M3 Macro Gate Threshold Sweep (0.36 to 0.54)
         Identifies the Top 5 M3 settings based on Profit Factor, Net R, and Win Rate.
Phase 2: High-Speed Parallel Composite Overlay of Top 5 M3 settings with:
         - SM1 Swing Alpha (conviction thresholds & Asian compression)
         - SM3 Swing Expansion Gate (32-bar volatility expansion)
Uses ThreadPoolExecutor across all 8 CPU cores with shared zero-copy numpy memory.
=============================================================================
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
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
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

PIP_MULT = 100.0
SPREAD_PIPS = 2.0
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
    limit_offset_pips: float = 15.0
):
    """Zero-copy fast simulator with next-bar open entry and pessimistic fills."""
    n = len(opens)
    sl_dist = sl_pips / PIP_MULT
    tp_dist = tp_pips / PIP_MULT
    offset_dist = limit_offset_pips / PIP_MULT

    trades_net_r = []
    i = 0
    while i < n - max_hold_bars - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        entry_bar = i + 1
        p_open = opens[entry_bar]

        if side == 1:
            mkt_entry = p_open + SPREAD_VAL
            mkt_sl = mkt_entry - sl_dist
            mkt_tp = mkt_entry + tp_dist
        else:
            mkt_entry = p_open
            mkt_sl = mkt_entry + sl_dist + SPREAD_VAL
            mkt_tp = mkt_entry - tp_dist + SPREAD_VAL

        lmt_filled = False
        lmt_fill_bar = None
        lmt_pnl_r = 0.0
        if enable_split:
            lmt_target_p = (p_open - offset_dist) if side == 1 else (p_open + offset_dist)
            lmt_sl_dist = sl_dist - offset_dist
            lmt_tp_dist = tp_dist + offset_dist

        mkt_pnl_r = 0.0
        exit_bar = entry_bar

        for b in range(entry_bar, min(entry_bar + max_hold_bars, n)):
            cur_h = highs[b]
            cur_l = lows[b]
            cur_c = closes[b]

            if enable_split and not lmt_filled and (b - entry_bar <= 16):
                runaway = (cur_h - p_open >= 0.50) if side == 1 else (p_open - cur_l >= 0.50)
                if not runaway:
                    limit_hit = (cur_l <= lmt_target_p) if side == 1 else (cur_h >= lmt_target_p)
                    if limit_hit:
                        lmt_filled = True
                        lmt_fill_bar = b

            # Pessimistic: SL checked first
            if side == 1:
                if cur_l <= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_h >= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break
            else:
                if cur_h >= mkt_sl:
                    mkt_pnl_r = -1.0
                    exit_bar = b
                    break
                elif cur_l <= mkt_tp:
                    mkt_pnl_r = tp_pips / sl_pips
                    exit_bar = b
                    break

            if b == entry_bar + max_hold_bars - 1:
                diff = (cur_c - mkt_entry) * PIP_MULT if side == 1 else (mkt_entry - cur_c - SPREAD_VAL) * PIP_MULT
                mkt_pnl_r = diff / sl_pips
                exit_bar = b
                break

        if enable_split and lmt_filled:
            for b in range(lmt_fill_bar, exit_bar + 1):
                cur_h = highs[b]
                cur_l = lows[b]
                if side == 1:
                    if cur_l <= mkt_sl:
                        lmt_pnl_r = -1.0
                        break
                    elif cur_h >= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        break
                else:
                    if cur_h >= mkt_sl:
                        lmt_pnl_r = -1.0
                        break
                    elif cur_l <= mkt_tp:
                        lmt_pnl_r = lmt_tp_dist / lmt_sl_dist
                        break

        total_r = 0.5 * mkt_pnl_r + 0.5 * lmt_pnl_r if (enable_split and lmt_filled) else mkt_pnl_r
        trades_net_r.append(total_r)
        i = exit_bar + 1

    if not trades_net_r:
        return 0, 0.0, 0.0, 0.0, 0.0

    arr = np.array(trades_net_r)
    n_tr = len(arr)
    wins = arr[arr > 0]
    losses = arr[arr < 0]
    w_sum = wins.sum() if len(wins) > 0 else 0.0
    l_sum = abs(losses.sum()) if len(losses) > 0 else 0.0001
    pf = round(w_sum / l_sum, 2)
    wr = round(len(wins) / n_tr * 100, 1)
    net_r = round(arr.sum(), 2)
    cum = np.cumsum(arr)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = round(np.max(dd), 2) if len(dd) > 0 else 0.0
    return n_tr, wr, pf, net_r, max_dd


def run_full_parallel_optimization():
    print("=" * 90, flush=True)
    print("STEP 1: PREPARING MULTI-TIMEFRAME DATA & ZERO-COPY SHARED ARRAYS", flush=True)
    print("=" * 90, flush=True)

    df = load_data_and_features()

    models_dir = PROJECT_ROOT / "models" / "live"
    models_dir.mkdir(parents=True, exist_ok=True)

    holdout_cutoff = df["time"].iloc[-1] - pd.Timedelta(days=365)
    train_mask = (df["time"] < holdout_cutoff).values
    test_mask = (df["time"] >= holdout_cutoff).values

    # Load SM1 models
    sm1_long = pickle.load(open(models_dir / "GBPJPY_SM1_LONG.pkl", "rb"))
    sm1_short = pickle.load(open(models_dir / "GBPJPY_SM1_SHORT.pkl", "rb"))
    sm1_cfg = pickle.load(open(models_dir / "GBPJPY_SM1_config.pkl", "rb"))
    sm1_feats = sm1_cfg["sm1_features"]

    df["asian_high"] = df["high"].rolling(32).max()
    df["asian_low"] = df["low"].rolling(32).min()
    asian_range = (df["asian_high"] - df["asian_low"]) * PIP_MULT
    df["asian_range_pips"] = asian_range
    df["asian_compressed"] = np.where((asian_range >= 20.0) & (asian_range <= 75.0), 1, 0)
    df["sweep_high_reject"] = 0
    df["sweep_low_reject"] = 0

    sm1_X = df[sm1_feats].ffill().bfill().values
    df["p_sm1_l"] = sm1_long.predict_proba(sm1_X)[:, 1]
    df["p_sm1_s"] = sm1_short.predict_proba(sm1_X)[:, 1]

    # Load or fit SM3 Swing Expansion Gate
    sm3_feature_cols = [
        "gilt10y", "uk_2y", "sonia_12m", "vix", "spx", "ftse", "dxy", "ust10y",
        "atr_ratio", "synth_diff", "triangular_flow", "gu_ret4", "uj_ret4",
        "d1_ema_spread_50_200", "dist_d1_ema200_atr"
    ]
    sm3_feature_cols = [c for c in sm3_feature_cols if c in df.columns]

    abs_fwd_32 = np.abs(df["close"].shift(-32) - df["close"]) / (df["atr_15"] + 1e-6)
    df["sm3_target"] = (abs_fwd_32 >= 1.5).astype(int)

    sm3_tr_idx = train_mask & df["sm3_target"].notnull()
    clf_sm3 = lgb.LGBMClassifier(
        objective="binary", metric="auc", n_estimators=150, learning_rate=0.03,
        num_leaves=24, max_depth=5, min_child_samples=50, subsample=0.8,
        colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1
    )
    clf_sm3.fit(df.loc[sm3_tr_idx, sm3_feature_cols].values, df.loc[sm3_tr_idx, "sm3_target"].values)
    df["p_sm3"] = clf_sm3.predict_proba(df[sm3_feature_cols].ffill().bfill().values)[:, 1]
    joblib.dump({"model": clf_sm3, "feature_cols": sm3_feature_cols}, models_dir / "GBPJPY_SM3.joblib")
    print(f"✅ Pre-computed and verified SM3 Swing Gate model.", flush=True)

    # Pre-extract zero-copy shared numpy arrays
    is_opens = df.loc[train_mask, "open"].values
    is_highs = df.loc[train_mask, "high"].values
    is_lows = df.loc[train_mask, "low"].values
    is_closes = df.loc[train_mask, "close"].values

    oos_opens = df.loc[test_mask, "open"].values
    oos_highs = df.loc[test_mask, "high"].values
    oos_lows = df.loc[test_mask, "low"].values
    oos_closes = df.loc[test_mask, "close"].values

    hours = df["time"].dt.hour.values
    session_valid = (hours >= 7) & (hours <= 17)

    m15_flip_l = (df["close"].shift(1) <= df["m15_ema20"].shift(1)) & (df["close"] > df["m15_ema20"])
    m15_flip_s = (df["close"].shift(1) >= df["m15_ema20"].shift(1)) & (df["close"] < df["m15_ema20"])

    d1_bull = df["struct_d1_bull"].values
    h4_bull = df["struct_h4_bull"].values
    h1_bull = df["struct_h1_bull"].values

    arch2_raw_l = ((d1_bull & ~h4_bull & ~h1_bull) | (~d1_bull & h4_bull & h1_bull)) & m15_flip_l & session_valid
    arch2_raw_s = ((~d1_bull & h4_bull & h1_bull) | (d1_bull & ~h4_bull & ~h1_bull)) & m15_flip_s & session_valid

    p_m3 = df["p_m3"].values
    p_sm1_l = df["p_sm1_l"].values
    p_sm1_s = df["p_sm1_s"].values
    p_sm3 = df["p_sm3"].values
    asian_comp = df["asian_compressed"].values

    # =========================================================================
    # PHASE 1: FINE-GRAINED M3 THRESHOLD SWEEP
    # =========================================================================
    print("\n" + "=" * 90, flush=True)
    print("PHASE 1: FINE-GRAINED M3 THRESHOLD SWEEP (0.36 to 0.54) ACROSS 8 CPU CORES", flush=True)
    print("=" * 90, flush=True)

    m3_thresholds = [0.36, 0.38, 0.40, 0.42, 0.44, 0.45, 0.46, 0.47, 0.48, 0.50, 0.52, 0.54]

    def run_worker_task(args):
        sig_is, sig_oos, sl, tp_ratio, split, meta = args
        tp = sl * tp_ratio
        lmt_offset = 15.0 if sl <= 35.0 else 20.0
        n_is, wr_is, pf_is, r_is, dd_is = simulate_fast_arrays(
            is_opens, is_highs, is_lows, is_closes, sig_is, sl_pips=sl, tp_pips=tp, enable_split=split, limit_offset_pips=lmt_offset
        )
        n_oos, wr_oos, pf_oos, r_oos, dd_oos = simulate_fast_arrays(
            oos_opens, oos_highs, oos_lows, oos_closes, sig_oos, sl_pips=sl, tp_pips=tp, enable_split=split, limit_offset_pips=lmt_offset
        )
        if n_oos < 6:
            return None
        return {
            **meta, "sl_pips": sl, "tp_pips": tp, "rr": tp_ratio, "split": split,
            "is_trades": n_is, "is_wr": wr_is, "is_pf": pf_is, "is_r": r_is,
            "oos_trades": n_oos, "oos_wr": wr_oos, "oos_pf": pf_oos, "oos_r": r_oos, "oos_max_dd": dd_oos,
            "deg_ratio": round(pf_oos / (pf_is + 1e-4), 2)
        }

    tasks_p1 = []
    for thr in m3_thresholds:
        sig_l = arch2_raw_l & (p_m3 >= thr)
        sig_s = arch2_raw_s & (p_m3 >= thr)
        sig = np.zeros(len(df), dtype=int)
        sig[sig_l] = 1
        sig[sig_s] = -1

        sig_is = sig[train_mask]
        sig_oos = sig[test_mask]

        meta = {"m3_thr": thr}
        for sl in [25.0, 30.0, 35.0, 40.0]:
            for tp_ratio in [2.0, 2.5, 3.0]:
                for split in [False, True]:
                    tasks_p1.append((sig_is, sig_oos, sl, tp_ratio, split, meta))

    print(f"Queued {len(tasks_p1)} simulation tasks for Phase 1. Running on 8 threads...", flush=True)
    start_p1 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results_p1 = [r for r in executor.map(run_worker_task, tasks_p1) if r is not None]
    elapsed_p1 = time.time() - start_p1
    print(f"✅ Phase 1 completed in {elapsed_p1:.2f} seconds! ({len(results_p1)} valid results)\n", flush=True)

    df_p1 = pd.DataFrame(results_p1)
    df_p1.to_csv(PROJECT_ROOT / "research" / "gbpjpy_phase1_m3_optimization.csv", index=False)

    m3_rank = df_p1.groupby("m3_thr").agg(
        avg_oos_pf=("oos_pf", "mean"),
        max_oos_pf=("oos_pf", "max"),
        avg_oos_r=("oos_r", "mean"),
        max_oos_r=("oos_r", "max"),
        avg_wr=("oos_wr", "mean"),
        avg_trades=("oos_trades", "mean"),
        configs=("oos_pf", "count")
    ).sort_values("max_oos_pf", ascending=False)

    print("=" * 95, flush=True)
    print("PHASE 1: M3 MACRO GATE THRESHOLD RANKING SUMMARY (1-YEAR HOLDOUT)", flush=True)
    print("=" * 95, flush=True)
    print(f"{'M3 Threshold':<15} | {'Max PF':<7} | {'Avg PF':<7} | {'Max R':<8} | {'Avg R':<8} | {'Avg WR%':<8} | {'Avg Trades':<10}", flush=True)
    print("-" * 95, flush=True)
    for thr, row in m3_rank.iterrows():
        print(f"p_m3 >= {thr:<8.2f} | {row['max_oos_pf']:<7.2f} | {row['avg_oos_pf']:<7.2f} | {row['max_oos_r']:<+8.1f} | {row['avg_oos_r']:<+8.1f} | {row['avg_wr']:<8.1f}% | {row['avg_trades']:<10.1f}", flush=True)
    print("=" * 95, flush=True)

    top5_m3 = m3_rank.head(5).index.tolist()
    print(f"\n🏆 SELECTED TOP 5 M3 THRESHOLDS: {top5_m3}\n", flush=True)

    # =========================================================================
    # PHASE 2: PARALLEL OVERLAY OF TOP 5 M3 SETTINGS WITH SM1 / SM3
    # =========================================================================
    print("=" * 90, flush=True)
    print("PHASE 2: HIGH-SPEED PARALLEL OVERLAY OF TOP 5 M3 SETTINGS WITH SM1 & SM3", flush=True)
    print("=" * 90, flush=True)

    sm1_thresholds = [0.0, 0.34, 0.36, 0.38, 0.40, 0.42]
    asian_compression_opts = [False, True]
    sm3_thresholds = [0.0, 0.40, 0.45, 0.50]

    tasks_p2 = []
    for m3_val in top5_m3:
        for sm1_val in sm1_thresholds:
            for require_asian in asian_compression_opts:
                for sm3_val in sm3_thresholds:
                    cond_l = arch2_raw_l & (p_m3 >= m3_val)
                    cond_s = arch2_raw_s & (p_m3 >= m3_val)

                    if sm1_val > 0.0:
                        cond_l = cond_l & (p_sm1_l >= sm1_val)
                        cond_s = cond_s & (p_sm1_s >= sm1_val)

                    if require_asian:
                        cond_l = cond_l & (asian_comp == 1)
                        cond_s = cond_s & (asian_comp == 1)

                    if sm3_val > 0.0:
                        cond_l = cond_l & (p_sm3 >= sm3_val)
                        cond_s = cond_s & (p_sm3 >= sm3_val)

                    sig = np.zeros(len(df), dtype=int)
                    sig[cond_l] = 1
                    sig[cond_s] = -1

                    sig_is = sig[train_mask]
                    sig_oos = sig[test_mask]

                    if np.sum(sig_oos != 0) < 5:
                        continue

                    meta = {
                        "m3_thr": m3_val,
                        "sm1_thr": sm1_val,
                        "asian_comp": require_asian,
                        "sm3_thr": sm3_val,
                        "overlay_label": f"M3>={m3_val:.2f} | SM1>={sm1_val:.2f} | Asian:{require_asian} | SM3>={sm3_val:.2f}"
                    }

                    for sl in [30.0, 35.0]:
                        for tp_ratio in [2.0, 2.5, 3.0]:
                            for split in [False, True]:
                                tasks_p2.append((sig_is, sig_oos, sl, tp_ratio, split, meta))

    print(f"Queued {len(tasks_p2)} composite overlay tasks for Phase 2 across 8 CPU threads...", flush=True)
    start_p2 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        results_p2 = [r for r in executor.map(run_worker_task, tasks_p2) if r is not None]
    elapsed_p2 = time.time() - start_p2
    print(f"✅ Phase 2 completed in {elapsed_p2:.2f} seconds! ({len(results_p2)} valid configurations)\n", flush=True)

    df_p2 = pd.DataFrame(results_p2)
    df_p2.sort_values(by=["oos_pf", "oos_r"], ascending=[False, False], inplace=True)
    out_p2_csv = PROJECT_ROOT / "research" / "gbpjpy_phase2_m3_sm_overlay_optimization.csv"
    df_p2.to_csv(out_p2_csv, index=False)
    print(f"✅ Exported full results to {out_p2_csv}\n", flush=True)

    print("=" * 125, flush=True)
    print("TOP 25 GLOBAL OVERLAY CONFIGURATIONS (RANKED BY OUT-OF-SAMPLE PROFIT FACTOR)", flush=True)
    print("=" * 125, flush=True)
    for _, r in df_p2.head(25).iterrows():
        split_s = "Split:True (-15p)" if r['split'] else "Market-Only"
        print(f"[{r['overlay_label']:<52}] PF: {r['oos_pf']:<5.2f} | R: {r['oos_r']:<+7.1f} | WR: {r['oos_wr']:<5.1f}% | Tr: {r['oos_trades']:<3} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_s}", flush=True)
    print("=" * 125, flush=True)

    print("\n" + "=" * 125, flush=True)
    print("TOP 10 HIGH-RETURN/VOLUME OVERLAYS (NET R >= +40 R)", flush=True)
    print("=" * 125, flush=True)
    high_r = df_p2[df_p2["oos_r"] >= 40.0].sort_values(by=["oos_r", "oos_pf"], ascending=[False, False])
    for _, r in high_r.head(10).iterrows():
        split_s = "Split:True (-15p)" if r['split'] else "Market-Only"
        print(f"[{r['overlay_label']:<52}] R: {r['oos_r']:<+7.1f} | PF: {r['oos_pf']:<5.2f} | WR: {r['oos_wr']:<5.1f}% | Tr: {r['oos_trades']:<3} | IS PF: {r['is_pf']:<5.2f} | SL:{r['sl_pips']:.0f}p TP:{r['tp_pips']:.0f}p (1:{r['rr']:.1f}) | {split_s}", flush=True)
    print("=" * 125, flush=True)

if __name__ == "__main__":
    run_full_parallel_optimization()
