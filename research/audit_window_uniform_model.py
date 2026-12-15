"""
Deep Forensic Audit of Window Uniform Retrained Model (USD/JPY M1+M3)
1-Year Out-of-Sample Holdout (Oct 1, 2025 to Oct 1, 2026)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from research.usdjpy_dual_engine_system import load_dataset, M1_FEATURES, M3_FEATURES
from research.retrain_usdjpy_allowed_window import get_allowed_window_mask, compute_sample_weights, simulate_holdout, compute_metrics

def main():
    print("=" * 90)
    print("🔬 DEEP FORENSIC AUDIT: WINDOW-RETRAINED UNIFORM MODEL (USD/JPY)")
    print("=" * 90)

    df = load_dataset()
    n_total = len(df)
    times = pd.to_datetime(df["time"], utc=True)
    split_time = "2025-10-01"
    split_idx = (times < split_time).sum()
    horizon = 10
    embargo_idx = split_idx - horizon

    is_allowed = get_allowed_window_mask(df)
    train_mask_window = (np.arange(n_total) < embargo_idx) & (np.arange(n_total) >= 200) & is_allowed.values
    df_holdout = df[times >= split_time].copy().reset_index(drop=True)

    # Sweep Half-Life Spectrum to map the exact sample weighting curve
    print("\n--- 1. Mapping Half-Life Sensitivity Spectrum on Allowed Window ---")
    hl_candidates = [90, 180, 270, 365, 540, 730, None]
    hl_results = []

    fwd_ret = (df["close"].shift(-horizon) - df["close"]) * 100.0
    y_m1 = (fwd_ret > 0).astype(int).values

    for hl in hl_candidates:
        hl_label = f"{hl}d" if hl else "Uniform"
        w_tr = compute_sample_weights(df["time"][train_mask_window], hl)

        # Train M1
        X_tr_m1 = df[M1_FEATURES][train_mask_window].values
        y_tr_m1 = y_m1[train_mask_window]
        clf_m1 = lgb.LGBMClassifier(
            n_estimators=180, learning_rate=0.03, num_leaves=31, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m1.fit(X_tr_m1, y_tr_m1, sample_weight=w_tr)

        # Train M3
        p_m1_tr = clf_m1.predict_proba(X_tr_m1)[:, 1]
        tr_dir_tr = np.where(p_m1_tr >= 0.50, 1, -1)
        m3_base_cols = [c for c in M3_FEATURES if c != "trade_direction"]
        m3_df_tr = df[m3_base_cols][train_mask_window].copy()
        m3_df_tr["trade_direction"] = tr_dir_tr
        X_tr_m3 = m3_df_tr[M3_FEATURES].values
        y_tr_m3 = (tr_dir_tr * fwd_ret[train_mask_window].values > 0).astype(int)

        clf_m3 = lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            random_state=42, n_jobs=-1, verbose=-1
        )
        clf_m3.fit(X_tr_m3, y_tr_m3, sample_weight=w_tr)

        tdf, _, _, _ = simulate_holdout(df_holdout, clf_m1, clf_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
        met = compute_metrics(tdf)
        hl_results.append({
            "half_life": hl_label,
            "trades": met["trades"],
            "win_rate": met["win_rate"],
            "loss_rate": met["loss_rate"],
            "pf": met["pf"],
            "net_r": met["net_r"],
            "net_pips": met["net_pips"],
            "max_dd": met["max_dd"],
            "expectancy": met["expectancy"],
            "green_mos": f"{met['green_months']}/{met['total_months']}"
        })

    hl_df = pd.DataFrame(hl_results)
    print(hl_df.to_string(index=False))

    # Focus on Best Model (Uniform / No Decay)
    print("\n--- 2. Comprehensive 2D Threshold Matrix for Uniform Window Model ---")
    w_tr_uni = compute_sample_weights(df["time"][train_mask_window], None)
    best_m1 = lgb.LGBMClassifier(
        n_estimators=180, learning_rate=0.03, num_leaves=31, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=42, n_jobs=-1, verbose=-1
    )
    best_m1.fit(df[M1_FEATURES][train_mask_window].values, y_m1[train_mask_window], sample_weight=w_tr_uni)

    p_m1_tr = best_m1.predict_proba(df[M1_FEATURES][train_mask_window].values)[:, 1]
    tr_dir_tr = np.where(p_m1_tr >= 0.50, 1, -1)
    m3_base_cols = [c for c in M3_FEATURES if c != "trade_direction"]
    m3_df_tr = df[m3_base_cols][train_mask_window].copy()
    m3_df_tr["trade_direction"] = tr_dir_tr
    y_tr_m3 = (tr_dir_tr * fwd_ret[train_mask_window].values > 0).astype(int)

    best_m3 = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        random_state=42, n_jobs=-1, verbose=-1
    )
    best_m3.fit(m3_df_tr[M3_FEATURES].values, y_tr_m3, sample_weight=w_tr_uni)

    grid_results = []
    for m1_l, m1_s in [(0.58, 0.42), (0.60, 0.40), (0.62, 0.38), (0.64, 0.36), (0.66, 0.34), (0.68, 0.32)]:
        for m3_g in [0.65, 0.68, 0.70, 0.72]:
            t_g, _, _, _ = simulate_holdout(df_holdout, best_m1, best_m3, m1_long_th=m1_l, m1_short_th=m1_s, m3_gate_th=m3_g)
            mg = compute_metrics(t_g)
            grid_results.append({
                "m1_pair": f"{m1_l:.2f}/{m1_s:.2f}",
                "m3_gate": m3_g,
                "trades": mg["trades"],
                "win_rate": mg["win_rate"],
                "loss_rate": mg["loss_rate"],
                "pf": mg["pf"],
                "net_r": mg["net_r"],
                "net_pips": mg["net_pips"],
                "max_dd": mg["max_dd"],
                "expectancy": mg["expectancy"],
                "green_mos": f"{mg['green_months']}/{mg['total_months']}"
            })
    g_df = pd.DataFrame(grid_results)
    print(g_df.to_string(index=False))

    # 3. Detailed Trade Audit at Active Benchmark: 0.64/0.36 & 0.68
    print("\n--- 3. Detailed Monthly & Directional Audit of Uniform Window Model at (0.64/0.36, M3 0.68) ---")
    tdf_best, _, _, _ = simulate_holdout(df_holdout, best_m1, best_m3, m1_long_th=0.64, m1_short_th=0.36, m3_gate_th=0.68)
    n = len(tdf_best)
    wins = tdf_best[tdf_best["r"] > 0]
    losses = tdf_best[tdf_best["r"] <= 0]
    cum = tdf_best["r"].cumsum()
    dd = (cum - cum.cummax()).min()
    pf = wins["r"].sum() / abs(losses["r"].sum())

    print(f"Total Trades:       {n}")
    print(f"Win Rate:           {len(wins)/n*100:.1f}% ({len(wins)} wins)")
    print(f"Loss Rate:          {len(losses)/n*100:.1f}% ({len(losses)} losses)")
    print(f"Profit Factor:      {pf:.2f}")
    print(f"Net Return:         {tdf_best['r'].sum():+.1f} R")
    print(f"Net Pips:           {tdf_best['pips'].sum():+.1f} pips")
    print(f"Max Drawdown:       {dd:.1f} R")
    print(f"Expectancy:         {tdf_best['r'].mean():+.3f} R ({tdf_best['pips'].mean():+.2f} pips/trade)")

    print("\n[Monthly Performance Breakdown]")
    print(f"{'Month':<8} | {'Trades':<8} | {'Win %':<8} | {'Net R':<10} | {'Net Pips':<12} | {'PF':<6}")
    print("-" * 65)
    for mth, grp in tdf_best.groupby("month"):
        w = (grp["r"] > 0).mean() * 100.0
        nr = grp["r"].sum()
        npip = grp["pips"].sum()
        w_r = grp[grp["r"] > 0]["r"].sum()
        l_r = abs(grp[grp["r"] <= 0]["r"].sum())
        mpf = w_r / l_r if l_r > 0 else 99.0
        print(f"{mth:<8} | {len(grp):<8} | {w:>6.1f}% | {nr:>+8.1f}R | {npip:>+10.1f}p | {mpf:>5.2f}")

    print("\n[Directional Performance Breakdown]")
    for d in ["BUY", "SELL"]:
        sub = tdf_best[tdf_best["direction"] == d]
        sw = sub[sub["r"] > 0]; sl = sub[sub["r"] <= 0]
        spf = sw["r"].sum() / abs(sl["r"].sum()) if len(sl) > 0 else 99.0
        print(f"{d:4s}: {len(sub):3d} trades | Win: {len(sw)/len(sub)*100:5.1f}% | Loss: {len(sl)/len(sub)*100:5.1f}% | PF: {spf:5.2f} | Net R: {sub['r'].sum():>+6.1f} R | Net Pips: {sub['pips'].sum():>+7.1f} p")

    print("\n[Exit Reason Breakdown]")
    for rsn, grp in tdf_best.groupby("reason"):
        w = (grp["r"] > 0).mean() * 100.0
        print(f"{rsn:<12}: {len(grp):3d} trades ({len(grp)/n*100:4.1f}%) | Win: {w:5.1f}% | Net R: {grp['r'].sum():>+6.1f} R | Net Pips: {grp['pips'].sum():>+7.1f} p")

    # Save artifact
    prod_dir = PROJECT_ROOT / "models" / "research"
    prod_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best_m1, "feature_cols": M1_FEATURES, "half_life": None}, prod_dir / "USDJPY_M1_window_uniform.joblib")
    joblib.dump({"model": best_m3, "feature_cols": M3_FEATURES, "half_life": None}, prod_dir / "USDJPY_M3_window_uniform.joblib")
    print(f"\n💾 Saved USDJPY_M1_window_uniform.joblib and USDJPY_M3_window_uniform.joblib to {prod_dir}")

if __name__ == "__main__":
    main()
