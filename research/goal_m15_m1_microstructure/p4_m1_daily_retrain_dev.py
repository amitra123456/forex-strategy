r"""
Phase 4: Daily-Retrained 1-Minute (M1) Microstructure Study (DEV ONLY: 2026-08-24 -> 2026-10-15)
================================================================================================
Strictly truncates M1 data at <= 2026-10-15 23:59:59 UTC so 2026-10-16 -> 2026-11-19 AND
all 8 Holdout Pairs stay 100% locked until Phase 5!

Tests:
  1. M1 feature Spearman IC vs future 5m, 15m, and 30m returns & signal-to-cost geometry (0.3-0.5p ECN slip).
  2. 4 Pre-Registered M1 Models (1 Non-ML dislocation fade + 3 Daily-Retrained 10-Day Pooled ML Models
     with strict >= 30-minute purge gap) at 1x, 2x, and 3x realistic ECN cost (zero overnight swap).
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
    FEATURE_COLS_M1,
    load_panel_features,
)
from research.goal_m15_m1_microstructure.m15_engine_core import (
    simulate_intraday_portfolio,
    summary_metrics,
    walkforward_retrain_pooled,
)
from research.goal_m15_m1_microstructure.p2_m15_feature_anatomy_dev import daily_clustered_ic
from research.goal_m15_m1_microstructure.p3_m15_daily_retrain_dev import preds_to_signals

M1_DEV_START = pd.Timestamp("2026-08-24 00:00:00", tz="UTC")
M1_DEV_END = pd.Timestamp("2026-10-15 23:59:59", tz="UTC")


def precompute_m1_targets(df: pd.DataFrame) -> pd.DataFrame:
    c = df["close"].to_numpy(dtype=np.float64)
    o = df["open"].to_numpy(dtype=np.float64)
    atr = df["atr15"].to_numpy(dtype=np.float64) + 1e-12
    n = len(df)
    for hb in [5, 15, 30]:
        fwd = np.full(n, np.nan, dtype=np.float64)
        if n > hb + 1:
            fwd[: n - hb - 1] = np.clip((c[1 + hb :] - o[1 : n - hb]) / atr[: n - hb - 1], -6.0, 6.0)
        df[f"y_ret_{hb}b"] = fwd
    return df


def main():
    t_start = time.time()
    print("=" * 126, flush=True)
    print("PHASE 4: 1-MINUTE (M1) MICROSTRUCTURE & DAILY-RETRAINED MODELS (DEV: 8 PAIRS | 2026-08-24 -> 2026-10-15 ONLY)", flush=True)
    print("=" * 126, flush=True)

    with open(DATA_DIR / "mt5_16pair_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    panel = load_panel_features(DEV_PAIRS, tf="M1", max_time_utc=M1_DEV_END)
    for sym in DEV_PAIRS:
        panel[sym] = precompute_m1_targets(panel[sym])

    print("\n--- 1. M1 SIGNAL-TO-COST GEOMETRY (Active Hours 06:00-18:00 UTC) ---", flush=True)
    pooled_ic_rows = []
    for sym in DEV_PAIRS:
        df = panel[sym]
        pm = 100.0 if sym.endswith("JPY") else 10000.0
        pt = specs[sym]["point"]
        hrs = df["time"].dt.hour
        sub = df[(df["time"] >= M1_DEV_START) & (df["time"] <= M1_DEV_END) & (hrs >= 6) & (hrs <= 18)].copy()
        fl_p = 0.9 if sym.endswith("JPY") else 0.6
        rt_1x = np.maximum(fl_p, sub["spread"].to_numpy(dtype=np.float64) * pt * pm + 0.4)
        atr15_p = sub["atr15"].to_numpy(dtype=np.float64) * pm
        mvs = [float(((sub["close"].shift(-hb) - sub["close"]).abs().dropna() * pm).median()) for hb in [5, 15, 30]]
        print(
            f"  {sym:<7} | ActiveM1={len(sub):6,} | MedATR(15mBarEst)={np.median(atr15_p)*np.sqrt(15):.2f}p | "
            f"MedM1_ATR={np.median(atr15_p):.2f}p | MedCost(1x)={np.median(rt_1x):.2f}p ({np.median(rt_1x)/np.median(atr15_p)*100:4.1f}% of M1 ATR) | "
            f"Med|Move|(5m/15m/30m)=({mvs[0]:.2f}p, {mvs[1]:.2f}p, {mvs[2]:.2f}p)",
            flush=True,
        )
        # Subsample every 5th bar cleanly for fast clustered IC summary
        sub_s = sub.iloc[::5].copy()
        sub_s["day"] = sub_s["time"].dt.floor("D")
        pooled_ic_rows.append(sub_s)

    pooled_ic = pd.concat(pooled_ic_rows, ignore_index=True)
    print(f"\n--- 2. TOP M1 FEATURES BY SPEARMAN IC (N_sampled={len(pooled_ic):,}) ---", flush=True)
    print(f"  {'Feature':<26} | {'5m IC (t)':<19} | {'15m IC (t)':<19} | {'30m IC (t)':<19}", flush=True)
    print("  " + "-" * 90, flush=True)
    ic_rows = []
    for feat in FEATURE_COLS_M1:
        vals = [daily_clustered_ic(pooled_ic, feat, f"y_ret_{hb}b") for hb in [5, 15, 30]]
        ic_rows.append((max(abs(x[1]) for x in vals), feat, vals))
    ic_rows.sort(key=lambda x: x[0], reverse=True)
    for _, feat, vals in ic_rows[:18]:
        scols = [f"{ic:+.4f} ({tc:+5.2f})" for ic, tc in vals]
        print(f"  {feat:<26} | {scols[0]:<19} | {scols[1]:<19} | {scols[2]:<19}", flush=True)

    # 3. Run M1 Strategies on Dev Window (2026-08-24 -> 2026-10-15)
    exps = []
    # M1_B1: Non-ML 1m cross-pair idiosyncratic residual revert (|resid_5b| >= 2.2)
    b_sig, b_sc = {}, {}
    for sym in DEV_PAIRS:
        r5 = panel[sym]["idiosyncratic_resid_5b"].to_numpy(dtype=np.float64)
        b_sig[sym] = np.where(r5 >= 2.2, -1, np.where(r5 <= -2.2, 1, 0)).astype(np.int32)
        b_sc[sym] = np.abs(r5)
    exps.append(("M1_B1_RESID_REVERT", b_sig, b_sc, 2.0, 2.0, 15))

    m1_models = [
        ("M1_D_RIDGE_10D_15M", dict(target_col="y_ret_15b", train_days=10, purge_bars=20, retrain_every_days=1, model_kind="ridge"),    1.75, 2.0, 2.2, 15),
        ("M1_D_LGBM_10D_15M",  dict(target_col="y_ret_15b", train_days=10, purge_bars=20, retrain_every_days=1, model_kind="lgbm_reg"), 1.75, 2.0, 2.2, 15),
        ("M1_D_LGBM_10D_30M",  dict(target_col="y_ret_30b", train_days=10, purge_bars=32, retrain_every_days=1, model_kind="lgbm_reg"), 1.75, 2.0, 2.5, 30),
    ]
    for nm, kw, thr, sl_m, tp_m, mh in m1_models:
        t0 = time.time()
        preds = walkforward_retrain_pooled(panel, DEV_PAIRS, FEATURE_COLS_M1, eval_start_utc=M1_DEV_START, **kw)
        sigs, scs = preds_to_signals(preds, thr)
        exps.append((nm, sigs, scs, sl_m, tp_m, mh))
        print(f"  Trained {nm} (39 daily folds) in {time.time() - t0:.1f}s.", flush=True)

    print("\n" + "=" * 126, flush=True)
    print("PHASE 4 M1 DEV EVALUATION TABLE (8 DEV PAIRS | 2026-08-24 -> 2026-10-15 | 0.50% RISK/TRADE)", flush=True)
    print("=" * 126, flush=True)
    print(f"  {'Strategy':<22} | {'Tr':>5} | {'WR':>5} | {'NetR(1x)':>8} | {'PF':>4} | {'1x Ret':>7} | {'2x Ret':>7} | {'3x Ret':>7} | {'MDD':>6} | {'SR':>6} ({'t':>5}) | {'WorstDay':>8} | {'Turn/yr':>7}", flush=True)
    print("  " + "-" * 120, flush=True)

    m1_recs = []
    for nm, sigs, scs, sl_m, tp_m, mh in exps:
        eq1, t1, d1 = simulate_intraday_portfolio(
            panel, specs, DEV_PAIRS, sigs, scs, M1_DEV_START, M1_DEV_END,
            sl_m, tp_m, mh, cost_mult=1.0, atr_col="atr15", slippage_floor_major=0.6, slippage_floor_jpy=0.9, comm_pips=0.4
        )
        eq2, t2, d2 = simulate_intraday_portfolio(
            panel, specs, DEV_PAIRS, sigs, scs, M1_DEV_START, M1_DEV_END,
            sl_m, tp_m, mh, cost_mult=2.0, atr_col="atr15", slippage_floor_major=0.6, slippage_floor_jpy=0.9, comm_pips=0.4
        )
        eq3, t3, d3 = simulate_intraday_portfolio(
            panel, specs, DEV_PAIRS, sigs, scs, M1_DEV_START, M1_DEV_END,
            sl_m, tp_m, mh, cost_mult=3.0, atr_col="atr15", slippage_floor_major=0.6, slippage_floor_jpy=0.9, comm_pips=0.4
        )
        m1 = summary_metrics(eq1, t1, d1, nm)
        m2 = summary_metrics(eq2, t2, d2, nm)
        m3 = summary_metrics(eq3, t3, d3, nm)
        r1_cum = (float(eq1.iloc[-1]) - 1.0) * 100.0 if len(eq1) else 0.0
        r2_cum = (float(eq2.iloc[-1]) - 1.0) * 100.0 if len(eq2) else 0.0
        r3_cum = (float(eq3.iloc[-1]) - 1.0) * 100.0 if len(eq3) else 0.0
        print(
            f"  {nm:<22} | {m1['trades']:5d} | {m1['wr']:4.1f}% | {m1['net_r']:+8.1f} | {m1['pf']:4.2f} | "
            f"{r1_cum:+6.2f}% | {r2_cum:+6.2f}% | {r3_cum:+6.2f}% | {m1['mdd']:5.2f}% | {m1['sr']:+6.2f} ({m1['t_sr']:+5.2f}) | {m1['worst_day_pct']:+7.2f}% | {m1['turn_x']:6.1f}x",
            flush=True,
        )
        m1_recs.append({"name": nm, "cum_1x": r1_cum, "cum_2x": r2_cum, "cum_3x": r3_cum, "m1": m1})

    with open(DATA_DIR / "phase4_m1_dev_summary.json", "w", encoding="utf-8") as f:
        json.dump({"m1_trials_count": len(exps), "m1_records": m1_recs}, f, indent=2)
    print(f"\nPhase 4 completed in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
