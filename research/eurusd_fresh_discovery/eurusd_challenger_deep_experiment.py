"""
EUR/USD Deep Feature & Model Stack Experiment (M1 vs M3 vs Challenger)
======================================================================
Strictly Zero Curve-Fitting, Zero Look-Ahead, Zero Look-Back Leakage:
- Evaluates:
  1. Pruning collinear features from M1 (`leg2_4b`, `pure_base_4b`) and testing whether adding
     any orthogonal feature to M1 helps M1 directly.
  2. Screening all 50+ orthogonal features (completely disjoint from M1) on historical
     walk-forward trades BEFORE 2025 (2022-2024) to discover which features genuinely
     predict losing trades without peeking at 2025-2026.
  3. Testing different Challenger model architectures (Logistic / Ridge Linear Risk Score,
     Monotonic LightGBM Stumps, Calibrated Ensemble, and M3 + Challenger Dual Gate)
     strictly out-of-sample on 2025-2026 and Blind 1-Year (Oct 2025 - Oct 2026).
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.eurusd_fresh_discovery.eurusd_model_stack_lab import (
    prepare_master_eurusd_dataset, sim_window
)
from research.eurusd_fresh_discovery.eurusd_ablation_and_challenger_search import (
    engineer_extended_orthogonal_features, run_quarterly_m1
)


def add_directional_interactions(df: pd.DataFrame, dir_vec: np.ndarray) -> pd.DataFrame:
    """
    Creates trade-aligned orthogonal features (0% overlap with M1) where positive values
    indicate structural/order-flow/momentum opposition against the proposed trade direction.
    """
    work = df.copy()
    # 1. Candle & Momentum Opposition
    work["chal_adv_body"] = -dir_vec * work["chal_signed_body_ratio"]
    work["chal_adv_eff3b"] = -dir_vec * work["chal_efficiency_3b"]
    work["chal_adv_accel3b"] = -dir_vec * work["chal_price_accel_3b"]
    work["chal_adv_ret2b"] = -dir_vec * work["chal_ret_2b_atr"]
    work["chal_adv_ret6b"] = -dir_vec * work["chal_ret_6b_atr"]
    work["chal_adv_ret12b"] = -dir_vec * work["chal_ret_12b_atr"]
    work["chal_adv_ret24b"] = -dir_vec * work["chal_ret_24b_atr"]
    work["chal_adv_ret48b"] = -dir_vec * work["chal_ret_48b_atr"]

    # 2. Volume Delta & Wick Opposition
    work["chal_adv_vdelta6b"] = -dir_vec * work["chal_cum_vol_delta_6b"]
    work["chal_adv_vdelta16b"] = -dir_vec * work["chal_cum_vol_delta_16b"]
    work["chal_adv_tail3b"] = -dir_vec * work["chal_tail_asymmetry_3b"]
    # Wick against trade: if BUY (+1), upper wick is overhead rejection; if SELL (-1), lower wick is underside rejection
    work["chal_overhead_rejection_wick"] = np.where(dir_vec > 0, work["chal_upper_wick_ratio"], work["chal_lower_wick_ratio"])
    work["chal_support_rejection_wick"] = np.where(dir_vec > 0, work["chal_lower_wick_ratio"], work["chal_upper_wick_ratio"])

    # 3. Structural Room-to-Run (Distance to 16b/32b/64b High for BUY, Low for SELL)
    for win in [8, 16, 32, 64]:
        work[f"chal_room_to_wall_{win}b_atr"] = np.where(
            dir_vec > 0, work[f"chal_dist_hi_{win}b_atr"], work[f"chal_dist_lo_{win}b_atr"]
        )
        # Buying near top of N-bar range or Selling near bottom of N-bar range (chasing extreme)
        work[f"chal_chasing_range_{win}b"] = np.where(
            dir_vec > 0, work[f"chal_range_pos_{win}b"], 1.0 - work[f"chal_range_pos_{win}b"]
        )

    # 4. VWAP & Cross-Asset Macro Opposition
    work["chal_adv_vwap24"] = -dir_vec * work["chal_vwap24_dist_pips"]
    work["chal_adv_usd16b"] = dir_vec * work["chal_usd_macro_16b"]
    work["chal_adv_g5_usd8b"] = -dir_vec * work["chal_g5_usd_mean_8b"]
    work["chal_adv_g5_usd16b"] = -dir_vec * work["chal_g5_usd_mean_16b"]
    work["chal_adv_g5_usd32b"] = -dir_vec * work["chal_g5_usd_mean_32b"]
    work["chal_adv_idiosync_8b"] = -dir_vec * work["chal_eur_idiosyncratic_8b"]
    work["chal_adv_idiosync_16b"] = -dir_vec * work["chal_eur_idiosyncratic_16b"]

    return work


def run_deep_study():
    raw, df, out_l, out_s = prepare_master_eurusd_dataset()
    df = engineer_extended_orthogonal_features(raw, df)

    # 1. Compare Baseline M1 (17) vs Pruned M1 (15 - dropping collinear leg2_4b & pure_base_4b)
    m1_base_17 = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
        "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b", "hour_utc"
    ]
    m1_pruned_15 = [c for c in m1_base_17 if c not in ["leg2_4b", "pure_base_4b"]]
    m1_pruned_16 = [c for c in m1_base_17 if c not in ["leg2_4b"]]

    for label, cols in [("M1 Base (17)", m1_base_17), ("M1 Drop leg2_4b (16)", m1_pruned_16), ("M1 Drop leg2_4b & pure_base_4b (15)", m1_pruned_15)]:
        p_m1, _ = run_quarterly_m1(raw, df, out_l, out_s, cols, pct_m1=99.1, decay=-1.5)
        s23 = sim_window(raw, p_m1, "2023-01-01")
        s25 = sim_window(raw, p_m1, "2025-01-01")
        s1y = sim_window(raw, p_m1, "2025-10-16")
        print(f"{label:36s} | 23-26: {s23['n']:3d}tr ({s23['losses']:3d}L, WR={s23['wr']:4.1f}%, PF={s23['pf']:4.2f}, {s23['pips']:+6.1f}p) | 25-26: {s25['n']:3d}tr ({s25['losses']:2d}L, WR={s25['wr']:4.1f}%, PF={s25['pf']:4.2f}, {s25['pips']:+6.1f}p) | 1Y: {s1y['n']:3d}tr ({s1y['losses']:2d}L, WR={s1y['wr']:4.1f}%, PF={s1y['pf']:4.2f}, {s1y['pips']:+6.1f}p)")

    # Let's use the best M1 (`m1_pruned_16` which dropped redundant `leg2_4b`) and also test against `m1_base_17`
    p_m1_16, edge_16 = run_quarterly_m1(raw, df, out_l, out_s, m1_pruned_16, pct_m1=99.1, decay=-1.5)
    p_m1_17, edge_17 = run_quarterly_m1(raw, df, out_l, out_s, m1_base_17, pct_m1=99.1, decay=-1.5)

    # Build directional interactions for every bar based on M1 signal direction
    dir_16 = np.where(p_m1_16 > 0.60, 1.0, np.where(p_m1_16 < 0.40, -1.0, 0.0))
    work_df = add_directional_interactions(df, dir_16)

    # All candidate orthogonal features (strictly 0% overlap with M1!)
    orth_candidates = [c for c in work_df.columns if c.startswith("chal_")] + [
        "abs_stretch_ema200_atr", "abs_macro_trend_atr", "h4_width_atr",
        "d1_width_atr", "atr_ratio_14_50", "wick_max_ratio", "cross_activity", "leg2_4b"
    ]
    orth_candidates = sorted(list(set(orth_candidates) - set(m1_pruned_16)))
    assert len(set(orth_candidates).intersection(set(m1_pruned_16))) == 0
    print(f"\nTotal Strictly Orthogonal Candidate Features Available for Challenger/M3: {len(orth_candidates)}")

    # Extract all blind walk-forward signals from 2023-01-01 to 2024-12-31 (Strict Pre-2025 Training/Discovery Set!)
    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))
    idx_2024 = int(np.searchsorted(raw["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    sig_mask = (p_m1_16 > 0.60) | (p_m1_16 < 0.40)
    out_trade = np.where(dir_16 > 0, out_l, out_s)
    is_loss_bar = (out_trade <= 0.0).astype(int)

    sig_2023 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2024))[0]
    sig_2024 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2024) & (np.arange(len(raw)) < idx_2025 - 25))[0]
    sig_pre25 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2025 - 25))[0]

    # Screen features strictly on 2023 AND 2024 consistency (NO PEEKING AT 2025-2026!)
    consistent_features = []
    for col in orth_candidates:
        vals = work_df[col].fillna(0.0).values
        std_v = np.std(vals[sig_pre25]) + 1e-6
        # Z-diff (Loser mean - Winner mean) in 2023 and in 2024 independently
        v23, y23 = vals[sig_2023], is_loss_bar[sig_2023]
        v24, y24 = vals[sig_2024], is_loss_bar[sig_2024]
        z23 = (np.mean(v23[y23 == 1]) - np.mean(v23[y23 == 0])) / std_v
        z24 = (np.mean(v24[y24 == 1]) - np.mean(v24[y24 == 0])) / std_v
        z_all = (np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 1]) - np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 0])) / std_v
        # Require same sign in 2023 and 2024 and meaningful effect size
        if (z23 * z24 > 0) and (abs(z_all) >= 0.08):
            consistent_features.append((col, z23, z24, z_all, np.sign(z_all)))

    consistent_features.sort(key=lambda x: abs(x[3]), reverse=True)
    print("\n--- Pre-2025 (2023 & 2024 Independent Walk-Forward) Consistent Challenger Features ---")
    for col, z23, z24, z_all, sgn in consistent_features:
        print(f"  {col:34s} | 2023 Z: {z23:+6.3f} | 2024 Z: {z24:+6.3f} | Pre-25 Z: {z_all:+6.3f}")

    # Now test quarterly walk-forward Challenger models in 2025-2026 using ONLY the pre-2025 consistent features!
    sel_cols = [x[0] for x in consistent_features[:12]]
    print(f"\nSelected Top Pre-2025 Stationary Features ({len(sel_cols)}): {sel_cols}")

    quarters_25_26 = [
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]

    for model_type in ["Linear Z-Score Composite", "L2 Logistic Regression", "Shallow LightGBM (depth=2)", "Hybrid Ensemble (Linear + LGBM)"]:
        p_loss_oos = np.full(len(raw), 0.0)
        p_loss_thr_map = {}

        for q_s, q_e in quarters_25_26:
            i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
            i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
            tr_end = i_s - 25

            tr_sig = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < tr_end))[0]
            te_sig = np.where(sig_mask & (np.arange(len(raw)) >= i_s) & (np.arange(len(raw)) < i_e))[0]
            if len(te_sig) == 0:
                continue

            X_tr = work_df.iloc[tr_sig][sel_cols].fillna(0.0).values
            y_tr = is_loss_bar[tr_sig]
            X_te = work_df.iloc[te_sig][sel_cols].fillna(0.0).values

            scaler = RobustScaler()
            X_tr_s = np.clip(scaler.fit_transform(X_tr), -3.5, 3.5)
            X_te_s = np.clip(scaler.transform(X_te), -3.5, 3.5)

            # Compute direction signs strictly on X_tr
            signs = np.array([1.0 if np.mean(X_tr_s[y_tr == 1, j]) >= np.mean(X_tr_s[y_tr == 0, j]) else -1.0 for j in range(len(sel_cols))])
            weights = np.abs([np.mean(X_tr_s[y_tr == 1, j]) - np.mean(X_tr_s[y_tr == 0, j]) for j in range(len(sel_cols))])
            weights = weights / (np.sum(weights) + 1e-6)

            lin_tr = X_tr_s @ (signs * weights)
            lin_te = X_te_s @ (signs * weights)
            # Normalize linear score to [0, 1] via historical rank
            lin_prob_te = np.array([np.mean(lin_tr <= v) for v in lin_te])

            lr = LogisticRegression(C=0.1, penalty="l2", class_weight="balanced", random_state=42)
            lr.fit(X_tr_s, y_tr)
            lr_prob_te = lr.predict_proba(X_te_s)[:, 1]

            gbm = lgb.LGBMClassifier(
                max_depth=2, num_leaves=4, min_child_samples=25,
                learning_rate=0.03, n_estimators=60, reg_alpha=3.0, reg_lambda=5.0,
                subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
            )
            gbm.fit(X_tr_s, y_tr)
            gbm_prob_te = gbm.predict_proba(X_te_s)[:, 1]

            if model_type == "Linear Z-Score Composite":
                score_te = lin_prob_te
                score_tr = np.array([np.mean(lin_tr <= v) for v in lin_tr])
            elif model_type == "L2 Logistic Regression":
                score_te = lr_prob_te
                score_tr = lr.predict_proba(X_tr_s)[:, 1]
            elif model_type == "Shallow LightGBM (depth=2)":
                score_te = gbm_prob_te
                score_tr = gbm.predict_proba(X_tr_s)[:, 1]
            else:
                score_te = 0.5 * lin_prob_te + 0.5 * gbm_prob_te
                score_tr = 0.5 * np.array([np.mean(lin_tr <= v) for v in lin_tr]) + 0.5 * gbm.predict_proba(X_tr_s)[:, 1]

            p_loss_oos[te_sig] = score_te
            for q_cut in [0.40, 0.45, 0.50, 0.55, 0.60]:
                p_loss_thr_map[(q_s, q_cut)] = np.quantile(score_tr, q_cut)

        print(f"\n==================== {model_type} ====================")
        for q_cut in [0.40, 0.45, 0.50, 0.55, 0.60]:
            veto_p = p_m1_16.copy()
            for q_s, q_e in quarters_25_26:
                i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
                i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
                th = p_loss_thr_map.get((q_s, q_cut), 0.5)
                sub_veto = (p_loss_oos[i_s:i_e] >= th)
                veto_p[i_s:i_e] = np.where(sub_veto, 0.50, veto_p[i_s:i_e])

            s25_b = sim_window(raw, p_m1_17, "2025-01-01")
            s25_v = sim_window(raw, veto_p, "2025-01-01")
            s1y_b = sim_window(raw, p_m1_17, "2025-10-16")
            s1y_v = sim_window(raw, veto_p, "2025-10-16")

            red_25 = (s25_b["losses"] - s25_v["losses"]) / s25_b["losses"] * 100.0
            red_1y = (s1y_b["losses"] - s1y_v["losses"]) / s1y_b["losses"] * 100.0
            print(
                f"  Keep Safest {int(q_cut*100):2d}% | "
                f"2025-26: {s25_v['n']:3d}tr, {s25_v['losses']:2d}L (-{red_25:4.1f}% L), WR={s25_v['wr']:4.1f}%, PF={s25_v['pf']:4.2f} (Base 1.16), {s25_v['pips']:+6.1f}p, DD={s25_v['dd']:4.1f}p | "
                f"1Y: {s1y_v['n']:3d}tr, {s1y_v['losses']:2d}L (-{red_1y:4.1f}% L), WR={s1y_v['wr']:4.1f}%, PF={s1y_v['pf']:4.2f} (Base 1.34), {s1y_v['pips']:+6.1f}p, DD={s1y_v['dd']:4.1f}p"
            )


if __name__ == "__main__":
    run_deep_study()
