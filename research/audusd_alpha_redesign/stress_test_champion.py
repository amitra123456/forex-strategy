"""
Full Institutional Stress Testing & Synthetic Monte Carlo for AUD/USD Champion System
Tests:
1. Real In-Sample (IS: 70% | 2022 - mid-2025)
2. Real Out-of-Sample (OOS: 30% | mid-2025 - 2026)
3. Synthetic In-Sample (Student-t fat-tail shock path)
4. Synthetic Out-of-Sample (Student-t fat-tail shock path)
"""

import sys
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 output on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from research.audusd_alpha_redesign.features import load_audusd_m15, build_audusd_features
from research.audusd_alpha_redesign.labeling import compute_triple_barrier_labels
from research.audusd_alpha_redesign.model_trainer import compute_sample_weights, train_lgbm_model, predict_probabilities
from research.audusd_alpha_redesign.phase3_precision_tuning import simulate_precision_trading


def generate_synthetic_path(df_base: pd.DataFrame, seed: int = 42, scale: float = 0.00008, vol_wobble: float = 0.02) -> pd.DataFrame:
    """Generates synthetic market path retaining diurnal session structure with Student-t perturbations."""
    rng = np.random.default_rng(seed)
    n = len(df_base)
    o = df_base["open"].values
    h = df_base["high"].values
    l = df_base["low"].values
    c = df_base["close"].values

    r_oc = np.log(c / o)
    h_ex = np.log(h / np.maximum(o, c))
    l_def = np.log(np.minimum(o, c) / l)
    g = np.zeros(n)
    g[1:] = np.log(o[1:] / c[:-1])

    vol_mult = 1.0 + rng.normal(0, vol_wobble)
    noise = rng.standard_t(df=4, size=n) * scale * vol_mult
    r_oc_pert = r_oc + noise

    o_s = np.zeros(n)
    c_s = np.zeros(n)
    h_s = np.zeros(n)
    l_s = np.zeros(n)
    o_s[0], c_s[0], h_s[0], l_s[0] = o[0], c[0], h[0], l[0]

    for t in range(1, n):
        o_s[t] = c_s[t - 1] * np.exp(g[t])
        c_s[t] = o_s[t] * np.exp(r_oc_pert[t])
        h_s[t] = max(o_s[t], c_s[t]) * np.exp(h_ex[t])
        l_s[t] = min(o_s[t], c_s[t]) * np.exp(-l_def[t])

    res = df_base.copy()
    res["open"] = o_s
    res["high"] = h_s
    res["low"] = l_s
    res["close"] = c_s
    return res


def run_stress_test():
    print("=" * 115)
    print("🔬 AUD/USD CHAMPION SYSTEM INSTITUTIONAL STRESS TEST (4 QUADRANTS)")
    print("=" * 115)

    df_raw = load_audusd_m15()
    df_feat, all_cols = build_audusd_features(df_raw)

    n_split = int(len(df_feat) * 0.70)
    df_is = df_feat.iloc[:n_split].copy().reset_index(drop=True)
    df_oos = df_feat.iloc[n_split:].copy().reset_index(drop=True)

    # 1. Train Model strictly on In-Sample
    print("Training Champion LightGBM Alpha Model strictly on In-Sample (first 70,000 bars)...")
    labels = compute_triple_barrier_labels(
        close=df_feat["close"].values, high=df_feat["high"].values, low=df_feat["low"].values,
        atr=df_feat["atr_14"].values, tp_mult=2.5, sl_mult=1.5, horizon=16
    )
    y_is = labels[:n_split]
    valid_is = ~np.isnan(y_is) & (np.arange(len(y_is)) >= 50)
    weights_365 = compute_sample_weights(df_is.loc[valid_is, "time"], 365.0)

    clf = train_lgbm_model(
        X_train=df_is.loc[valid_is, all_cols],
        y_train=y_is[valid_is],
        weights_train=weights_365,
        n_estimators=240,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=24
    )

    # 2. Build Synthetic Datasets
    print("Generating Student-t fat-tail synthetic market paths...")
    synth_raw_is = generate_synthetic_path(df_raw.iloc[:n_split].copy().reset_index(drop=True), seed=42)
    synth_feat_is, _ = build_audusd_features(synth_raw_is)

    synth_raw_oos = generate_synthetic_path(df_raw.iloc[n_split:].copy().reset_index(drop=True), seed=1042)
    synth_feat_oos, _ = build_audusd_features(synth_raw_oos)

    # 3. Predict probabilities for each quadrant
    probs_is = np.full(len(df_is), np.nan)
    probs_is[valid_is] = predict_probabilities(clf, df_is.loc[valid_is, all_cols])
    probs_oos = predict_probabilities(clf, df_oos[all_cols])
    probs_synth_is = predict_probabilities(clf, synth_feat_is[all_cols])
    probs_synth_oos = predict_probabilities(clf, synth_feat_oos[all_cols])

    quadrants = [
        ("1. Real In-Sample (Train: 2022 - mid-2025)", df_is, probs_is),
        ("2. Real Out-of-Sample (Test: mid-2025 - 2026)", df_oos, probs_oos),
        ("3. Synthetic In-Sample (Student-t Shocks)", synth_feat_is, probs_synth_is),
        ("4. Synthetic Out-of-Sample (Alt Reality)", synth_feat_oos, probs_synth_oos),
    ]

    print("\n" + "=" * 115)
    print(f"{'Quadrant':<45} | {'Trades':<6} | {'WR%':<7} | {'PF':<5} | {'Net Pips':<10} | {'Payoff':<6} | {'Max DD':<7} | {'Sharpe'}")
    print("-" * 115)

    # Test two configurations:
    # Config A: Balanced Precision (Thresh 0.68)
    # Config B: Ultra Precision (Thresh 0.72)
    for cfg_name, th in [("Config A: Balanced Precision (Thresh 0.68)", 0.68), ("Config B: Ultra Precision (Thresh 0.72)", 0.72)]:
        print(f"\n--- {cfg_name} ---")
        for label, df_quad, p_quad in quadrants:
            res = simulate_precision_trading(
                df=df_quad,
                probs=p_quad,
                long_thresh=th,
                short_thresh=round(1.0 - th, 2),
                tp_atr_mult=2.5,
                sl_atr_mult=1.5,
                max_hold_bars=16,
                lot_size=0.20,
                spread_pips=1.0,
                session_mode="All",
                use_pullback_filter=True,
                use_conviction_exit=True
            )
            print(f"{label:<45} | {res['trades']:<6d} | {res['win_rate']:<6.1f}% | {res['profit_factor']:<5.2f} | {res['total_pips']:<9.1f}p | {res['payoff_ratio']:<6.2f} | {res['max_dd_pct']:<6.2f}% | {res['sharpe']:<6.2f}")


if __name__ == "__main__":
    run_stress_test()
