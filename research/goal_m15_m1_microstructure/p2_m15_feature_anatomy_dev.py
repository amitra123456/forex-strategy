r"""
Phase 2: M15 Microstructure & Cross-Pair Feature Anatomy (DEV ONLY: 8 Dev Pairs, 2023-03 -> 2025-12)
====================================================================================================
Strictly truncates data at <= 2025-12-31 23:59:59 UTC so 2026 time holdout and all 8 holdout pairs
remain 100% locked and unseen.

Computes:
  1. Pooled Spearman Information Coefficient (IC) and daily-clustered t-statistics across all 40 features
     against forward 1b (15m), 4b (1h), 8b (2h), and 16b (4h) vol-normalized returns.
  2. M15 ATR vs realistic ECN broker cost ratio (bar spread + 0.5p commission/slippage).
"""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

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

DEV_END = pd.Timestamp("2025-12-31 23:59:59", tz="UTC")
DEV_START = pd.Timestamp("2023-03-01 00:00:00", tz="UTC")


def daily_clustered_ic(df_sub: pd.DataFrame, feat: str, fwd_col: str) -> tuple[float, float]:
    """Computes pooled Spearman IC and daily-clustered t-stat across trading days."""
    valid = df_sub[[feat, fwd_col, "day"]].dropna()
    if len(valid) < 500:
        return 0.0, 0.0
    ic_overall = float(stats.spearmanr(valid[feat].values, valid[fwd_col].values).statistic)
    # Daily correlation t-stat (treats each day as 1 cluster so intraday autocorrelation doesn't inflate t!)
    f_arr = valid[feat].to_numpy(dtype=np.float64)
    y_arr = valid[fwd_col].to_numpy(dtype=np.float64)
    days = valid["day"].to_numpy()
    _, day_idx = np.unique(days, return_inverse=True)
    n_days = int(day_idx.max()) + 1
    daily_scores = []
    # Vectorized fast Pearson IC on ranked values inside each day
    fr = stats.rankdata(f_arr)
    yr = stats.rankdata(y_arr)
    for d in range(n_days):
        m = (day_idx == d)
        if m.sum() >= 20:
            x, y = fr[m], yr[m]
            sx, sy = x.std(), y.std()
            if sx > 1e-9 and sy > 1e-9:
                daily_scores.append(float(np.mean((x - x.mean()) * (y - y.mean())) / (sx * sy)))
    if len(daily_scores) < 20:
        return ic_overall, 0.0
    ds = np.array(daily_scores)
    t_clust = float(ds.mean() / (ds.std(ddof=1) / np.sqrt(len(ds)) + 1e-12))
    return ic_overall, t_clust


def main():
    print("=" * 120, flush=True)
    print("PHASE 2: M15 MICROSTRUCTURE & CROSS-PAIR FEATURE ANATOMY (8 DEV PAIRS | 2023-03-01 -> 2025-12-31 ONLY)", flush=True)
    print("=" * 120, flush=True)

    with open(DATA_DIR / "mt5_16pair_specs.json", "r", encoding="utf-8") as f:
        specs = json.load(f)

    # Strictly truncate at DEV_END BEFORE building panel!
    panel = load_panel_features(DEV_PAIRS, tf="M15", max_time_utc=DEV_END)

    print("\n--- 1. SIGNAL-TO-COST GEOMETRY BY DEV PAIR (Active Liquid Hours 06:00-18:00 UTC) ---", flush=True)
    pooled_list = []
    for sym in DEV_PAIRS:
        df = panel[sym].copy()
        pm = 100.0 if sym.endswith("JPY") else 10000.0
        pt = specs[sym]["point"]
        df["day"] = df["time"].dt.floor("D")
        hrs = df["time"].dt.hour
        df = df[(df["time"] >= DEV_START) & (df["time"] <= DEV_END) & (hrs >= 6) & (hrs <= 18)].copy()

        # Cost floor 0.7p majors / 1.0p JPY + bar spread + 0.5p ECN commission/slippage
        floor_p = 1.0 if sym.endswith("JPY") else 0.7
        bar_sp_pips = df["spread"].to_numpy(dtype=np.float64) * pt * pm
        rt_cost_1x = np.maximum(floor_p, bar_sp_pips + 0.5)
        atr_pips = df["atr16"].to_numpy(dtype=np.float64) * pm

        # Multi-horizon realized moves in pips
        for h_b in [1, 4, 8, 16]:
            df[f"fwd_{h_b}b"] = np.log(df["close"].shift(-h_b) / df["close"]) / (df["atr16"] / df["close"] + 1e-12)
        c_pips = []
        for h_b in [1, 4, 8, 16]:
            mv = (df["close"].shift(-h_b) - df["close"]).abs().dropna() * pm
            c_pips.append(float(mv.median()))

        med_atr = float(np.median(atr_pips))
        med_cost = float(np.median(rt_cost_1x))
        print(
            f"  {sym:<7} | ActiveBars={len(df):6,} | MedM15_ATR={med_atr:5.2f}p | MedCost(1x)={med_cost:4.2f}p ({med_cost/med_atr*100:4.1f}% of ATR) | "
            f"Med|Move|(15m/1h/2h/4h)=({c_pips[0]:.1f}p, {c_pips[1]:.1f}p, {c_pips[2]:.1f}p, {c_pips[3]:.1f}p)",
            flush=True,
        )
        pooled_list.append(df)

    pooled = pd.concat(pooled_list, ignore_index=True)

    print("\n--- 2. POOLED SPEARMAN IC & DAILY-CLUSTERED T-STAT ACROSS ALL 40 FEATURES (N_rows={:,}) ---".format(len(pooled)), flush=True)
    print(f"  {'Feature':<26} | {'15m (1b) IC (t)':<19} | {'1h (4b) IC (t)':<19} | {'2h (8b) IC (t)':<19} | {'4h (16b) IC (t)':<19}", flush=True)
    print("  " + "-" * 108, flush=True)

    rows_ic = []
    # Evaluate on every 2nd bar in clustered test for speed while preserving exact rank correlations
    for feat in FEATURE_COLS_M15:
        vals = []
        for h_b in [1, 4, 8, 16]:
            ic, tc = daily_clustered_ic(pooled, feat, f"fwd_{h_b}b")
            vals.append((ic, tc))
        max_abs_t = max(abs(x[1]) for x in vals)
        rows_ic.append((max_abs_t, feat, vals))

    rows_ic.sort(key=lambda x: x[0], reverse=True)
    for _, feat, vals in rows_ic:
        s_cols = [f"{ic:+.4f} ({tc:+5.2f})" for ic, tc in vals]
        print(f"  {feat:<26} | {s_cols[0]:<19} | {s_cols[1]:<19} | {s_cols[2]:<19} | {s_cols[3]:<19}", flush=True)


if __name__ == "__main__":
    main()
