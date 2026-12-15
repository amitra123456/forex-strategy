r"""
Phase 3: Daily-Retrained M15 Models & Non-ML Baselines (DEV ONLY: 8 Dev Pairs, 2023-03 -> 2025-12)
==================================================================================================
Tests 11 pre-registered M15 strategies (3 Non-ML baselines + 6 daily-retrained ML models +
2 retraining-frequency ablations [Weekly vs Quarterly]) strictly on 2023-03-01 -> 2025-12-31
across the 8 Development Pairs at 1x, 2x, and 3x realistic ECN costs.

Locks all top selections cleanly BEFORE unlocking 2026 or the 8 Holdout pairs in Phase 5!
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.goal_m15_m1_microstructure.micro_features import (
    DATA_DIR,
    DEV_PAIRS,
    FEATURE_COLS_M15,
    load_panel_features,
)
from research.goal_m15_m1_microstructure.m15_engine_core import (
    precompute_m15_targets,
    simulate_intraday_portfolio,
    summary_metrics,
    walkforward_retrain_pooled,
)

DEV_START = pd.Timestamp("2023-03-01 00:00:00", tz="UTC")
DEV_END = pd.Timestamp("2025-12-31 23:59:59", tz="UTC")


def build_non_ml_signals(panel: dict, pairs: list):
    """Computes the 3 pre-registered Non-ML M15 microstructure / price-action baselines."""
    b1_sig, b1_sc = {}, {}
    b2_sig, b2_sc = {}, {}
    b3_sig, b3_sc = {}, {}

    for sym in pairs:
        df = panel[sym]
        n = len(df)
        c = df["close"].to_numpy(dtype=np.float64)
        mins = (df["time"].dt.hour * 60 + df["time"].dt.minute).to_numpy(dtype=np.int32)
        res4 = df["idiosyncratic_resid_4b"].to_numpy(dtype=np.float64)
        fac4 = df["factor_ret_4b"].to_numpy(dtype=np.float64)
        vwz = df["vwap_z"].to_numpy(dtype=np.float64)
        spz = df["spread_z96"].to_numpy(dtype=np.float64)
        l_hi = df["lon_orb_hi"].to_numpy(dtype=np.float64)
        l_lo = df["lon_orb_lo"].to_numpy(dtype=np.float64)
        n_hi = df["ny_orb_hi"].to_numpy(dtype=np.float64)
        n_lo = df["ny_orb_lo"].to_numpy(dtype=np.float64)

        # B1: Fade extreme single-pair idiosyncratic dislocation (|resid4| >= 2.0)
        s1 = np.where(res4 >= 2.0, -1, np.where(res4 <= -2.0, 1, 0)).astype(np.int32)
        b1_sig[sym] = s1
        b1_sc[sym] = np.abs(res4)

        # B2: Session Opening-Range Breakout confirmed by broad 4-bar Currency Factor (>= 0.50z)
        s2 = np.zeros(n, dtype=np.int32)
        sc2 = np.zeros(n, dtype=np.float64)
        for k in range(1, n):
            if 480 <= mins[k] < 720 and not np.isnan(l_hi[k]):
                if c[k] > l_hi[k] and c[k - 1] <= l_hi[k] and fac4[k] >= 0.50:
                    s2[k] = 1
                    sc2[k] = abs(fac4[k])
                elif c[k] < l_lo[k] and c[k - 1] >= l_lo[k] and fac4[k] <= -0.50:
                    s2[k] = -1
                    sc2[k] = abs(fac4[k])
            elif 840 <= mins[k] < 1080 and not np.isnan(n_hi[k]):
                if c[k] > n_hi[k] and c[k - 1] <= n_hi[k] and fac4[k] >= 0.50:
                    s2[k] = 1
                    sc2[k] = abs(fac4[k])
                elif c[k] < n_lo[k] and c[k - 1] >= n_lo[k] and fac4[k] <= -0.50:
                    s2[k] = -1
                    sc2[k] = abs(fac4[k])
        b2_sig[sym] = s2
        b2_sc[sym] = sc2

        # B3: VWAP extreme fade (|vwap_z| >= 2.2) when bar spread isn't blowing out (spread_z96 < 1.0)
        s3 = np.where((vwz >= 2.2) & (spz < 1.0), -1, np.where((vwz <= -2.2) & (spz < 1.0), 1, 0)).astype(np.int32)
        b3_sig[sym] = s3
        b3_sc[sym] = np.abs(vwz)

    return [
        ("B1_IDIO_RESID_REVERT", b1_sig, b1_sc, 2.0, 2.0, 8),
        ("B2_SESSION_ORB_FACTOR", b2_sig, b2_sc, 2.0, 3.0, 16),
        ("B3_VWAP_EXTREME_FADE", b3_sig, b3_sc, 2.0, 2.0, 8),
    ]


def preds_to_signals(preds: dict, thr: float) -> tuple[dict, dict]:
    sigs, scs = {}, {}
    for sym, p in preds.items():
        s = np.where(np.isnan(p), 0, np.where(p >= thr, 1, np.where(p <= -thr, -1, 0))).astype(np.int32)
        sigs[sym] = s
        scs[sym] = np.nan_to_num(p, copy=True, nan=0.0)
    return sigs, scs


def main():
    t_start = time.time()
    print("=" * 130, flush=True)
    print("PHASE 3: DAILY-RETRAINED M15 MODELS & NON-ML BASELINES (DEV: 8 PAIRS | 2023-03 -> 2025-12 ONLY)", flush=True)
    print("=" * 130, flush=True)

    with open(DATA_DIR / "mt5_16pair_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    # Strictly truncate BEFORE building anything
    panel = load_panel_features(DEV_PAIRS, tf="M15", max_time_utc=DEV_END)
    for sym in DEV_PAIRS:
        panel[sym] = precompute_m15_targets(panel[sym])

    print(f"Loaded features + causal targets for 8 Dev pairs in {time.time() - t_start:.1f}s.", flush=True)

    all_experiments = []

    # 1. Non-ML Baselines (3 trials)
    for nm, sigs, scs, sl_m, tp_m, mh in build_non_ml_signals(panel, DEV_PAIRS):
        all_experiments.append((nm, sigs, scs, sl_m, tp_m, mh))

    # 2. Daily-Retrained ML Models (6 trials)
    ml_specs = [
        ("M15_D_RIDGE_30D_H4",    dict(target_col="y_ret_4b",      train_days=30, purge_bars=6,  retrain_every_days=1, model_kind="ridge",       half_life_days=None), 1.50, 2.0, 2.0, 8),
        ("M15_D_RIDGE_30D_H16",   dict(target_col="y_ret_16b",     train_days=30, purge_bars=18, retrain_every_days=1, model_kind="ridge",       half_life_days=None), 1.50, 2.0, 2.5, 16),
        ("M15_D_LGBM_30D_H4",     dict(target_col="y_ret_4b",      train_days=30, purge_bars=6,  retrain_every_days=1, model_kind="lgbm_reg",    half_life_days=None), 1.50, 2.0, 2.0, 8),
        ("M15_D_LGBM_30D_H16",    dict(target_col="y_ret_16b",     train_days=30, purge_bars=18, retrain_every_days=1, model_kind="lgbm_reg",    half_life_days=None), 1.50, 2.0, 2.5, 16),
        ("M15_D_LGBM_EXP60D_H8",  dict(target_col="y_ret_8b",      train_days=60, purge_bars=10, retrain_every_days=1, model_kind="lgbm_reg",    half_life_days=12.0), 1.50, 2.0, 2.2, 12),
        ("M15_D_COST_AWARE_CLS_H16", dict(target_col="y_tb_long_16b", extra_target_short="y_tb_short_16b", train_days=60, purge_bars=18, retrain_every_days=1, model_kind="lgbm_tb_cls", half_life_days=20.0, z_thresh_cls_q=0.95), 1.00, 1.5, 2.0, 16),
    ]

    ml_results_map = {}
    for nm, kw, thr, sl_m, tp_m, mh in ml_specs:
        t0 = time.time()
        print(f"  Training {nm} across ~740 daily walk-forward folds...", flush=True)
        preds = walkforward_retrain_pooled(panel, DEV_PAIRS, FEATURE_COLS_M15, eval_start_utc=DEV_START, **kw)
        sigs, scs = preds_to_signals(preds, thr)
        all_experiments.append((nm, sigs, scs, sl_m, tp_m, mh))
        ml_results_map[nm] = (kw, thr, sl_m, tp_m, mh)
        print(f"    -> Done in {time.time() - t0:.1f}s.", flush=True)

    print("\n" + "=" * 130, flush=True)
    print("PHASE 3 DEV EVALUATION TABLE (8 DEV PAIRS | 2023-03-01 -> 2025-12-31 | 0.50% RISK/TRADE | ZERO OVERNIGHT SWAPS)", flush=True)
    print("=" * 130, flush=True)
    print(f"  {'Strategy':<28} | {'Tr':>5} | {'WR':>5} | {'NetR(1x)':>8} | {'PF':>4} | {'1x CAGR':>8} | {'2x CAGR':>8} | {'3x CAGR':>8} | {'MDD':>6} | {'SR(1x)':>6} ({'t':>5}) | {'Turn/yr':>7}", flush=True)
    print("  " + "-" * 124, flush=True)

    best_ml_name, best_ml_sr = None, -999.0
    summary_records = []

    for nm, sigs, scs, sl_m, tp_m, mh in all_experiments:
        eq1, t1, d1 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs, scs, DEV_START, DEV_END, sl_m, tp_m, mh, cost_mult=1.0)
        eq2, t2, d2 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs, scs, DEV_START, DEV_END, sl_m, tp_m, mh, cost_mult=2.0)
        eq3, t3, d3 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs, scs, DEV_START, DEV_END, sl_m, tp_m, mh, cost_mult=3.0)
        m1 = summary_metrics(eq1, t1, d1, nm)
        m2 = summary_metrics(eq2, t2, d2, nm)
        m3 = summary_metrics(eq3, t3, d3, nm)
        assert m1["rec_diff"] < 1e-8, f"Bookkeeping mismatch: {m1['rec_diff']}"
        print(
            f"  {nm:<28} | {m1['trades']:5d} | {m1['wr']:4.1f}% | {m1['net_r']:+8.1f} | {m1['pf']:4.2f} | "
            f"{m1['cagr']:+7.2f}% | {m2['cagr']:+7.2f}% | {m3['cagr']:+7.2f}% | {m1['mdd']:5.2f}% | {m1['sr']:+6.2f} ({m1['t_sr']:+5.2f}) | {m1['turn_x']:6.1f}x",
            flush=True,
        )
        summary_records.append({"name": nm, "m1": m1, "m2": m2, "m3": m3})
        if nm in ml_results_map and m1["sr"] > best_ml_sr:
            best_ml_sr = m1["sr"]
            best_ml_name = nm

    # 3. Retraining-Frequency Ablation on Best Daily ML Candidate (Weekly = 5d & Quarterly = 63d)
    print("\n" + "=" * 130, flush=True)
    print(f"RETRAINING FREQUENCY ABLATION ON BEST DEV ML MODEL: {best_ml_name} (Daily vs Weekly vs Quarterly)", flush=True)
    print("=" * 130, flush=True)
    kw_best, thr_best, sl_b, tp_b, mh_b = ml_results_map[best_ml_name]
    for freq_lbl, freq_days in [("DAILY (1d)", 1), ("WEEKLY (5d)", 5), ("QUARTERLY (63d)", 63)]:
        kw_run = dict(kw_best, retrain_every_days=freq_days)
        preds_f = walkforward_retrain_pooled(panel, DEV_PAIRS, FEATURE_COLS_M15, eval_start_utc=DEV_START, **kw_run)
        sigs_f, scs_f = preds_to_signals(preds_f, thr_best)
        eq1, t1, d1 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs_f, scs_f, DEV_START, DEV_END, sl_b, tp_b, mh_b, cost_mult=1.0)
        eq2, t2, d2 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs_f, scs_f, DEV_START, DEV_END, sl_b, tp_b, mh_b, cost_mult=2.0)
        eq3, t3, d3 = simulate_intraday_portfolio(panel, specs, DEV_PAIRS, sigs_f, scs_f, DEV_START, DEV_END, sl_b, tp_b, mh_b, cost_mult=3.0)
        m1 = summary_metrics(eq1, t1, d1)
        m2 = summary_metrics(eq2, t2, d2)
        m3 = summary_metrics(eq3, t3, d3)
        print(
            f"  {freq_lbl:<18} | Tr={m1['trades']:5d} WR={m1['wr']:4.1f}% NetR={m1['net_r']:+7.1f}R PF={m1['pf']:4.2f} | "
            f"CAGR(1x/2x/3x)=({m1['cagr']:+6.2f}% / {m2['cagr']:+6.2f}% / {m3['cagr']:+6.2f}%) | MDD={m1['mdd']:5.2f}% | SR={m1['sr']:+5.2f} (t={m1['t_sr']:+4.2f})",
            flush=True,
        )

    out_meta = {
        "best_dev_ml": best_ml_name,
        "best_dev_ml_sr": best_ml_sr,
        "dev_trials_count": len(all_experiments) + 2,  # +2 for Weekly & Quarterly ablations
        "dev_records": summary_records,
    }
    with open(DATA_DIR / "phase3_m15_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump(out_meta, f, indent=2)
    print(f"\nPhase 3 completed in {time.time() - t_start:.1f}s. Saved summary -> {DATA_DIR / 'phase3_m15_dev_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
