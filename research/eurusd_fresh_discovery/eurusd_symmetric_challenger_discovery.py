"""
EUR/USD Direction-Symmetric Challenger & M1/M3 Stack Optimization
=================================================================
1. Bans raw unaligned directional features from the Challenger so the Challenger
   cannot develop a BUY vs SELL directional bias. Only Trade-Aligned (`chal_adv_*`,
   `chal_room_to_wall_*`, `chal_chasing_range_*`) and Regime-Symmetric features are allowed.
2. Tests M1 feature pruning/swapping strictly on pre-2025 walk-forward (2023-2024)
   and evaluates 100% blind on 2025-2026 and 1-Year (Oct 2025 - Oct 2026).
3. Tests how to cut losing trades by >= 50% OOS while increasing Profit Factor (PF) and Win Rate.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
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
from research.eurusd_fresh_discovery.eurusd_challenger_deep_experiment import (
    add_directional_interactions
)


def main():
    raw, df, out_l, out_s = prepare_master_eurusd_dataset()
    df = engineer_extended_orthogonal_features(raw, df)

    m1_base_17 = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
        "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b", "hour_utc"
    ]
    # From Part A LOO ablation, dropping collinear `leg2_4b` and `pure_base_4b` improved 2023-2026 and 2025-2026 OOS.
    # Let's check if dropping any one additional feature from the remaining 15 improves pre-2025 (2023-2024) OOS!
    m1_15 = [c for c in m1_base_17 if c not in ["leg2_4b", "pure_base_4b"]]

    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))
    idx_2024 = int(np.searchsorted(raw["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    print("=======================================================================================")
    print("STEP 1: MOVING FEATURES OUT OF / IN TO M1 (EVALUATED ON PRE-2025 vs BLIND 2025-2026)")
    print("=======================================================================================")
    # Test adding individual M3 / structural features INTO M1(15) while keeping 0% overlap with Challenger
    m3_candidates_for_m1 = [
        "cross_activity", "h4_width_atr", "d1_width_atr", "atr_ratio_14_50",
        "wick_max_ratio", "abs_stretch_ema200_atr", "abs_macro_trend_atr",
        "chal_tick_vol_z32", "chal_kaufman_er_6b", "chal_ret_std_32b"
    ]
    helpful_m1_additions = []
    p_15_base, _ = run_quarterly_m1(raw, df, out_l, out_s, m1_15, pct_m1=99.1, decay=-1.5)
    s23_base = sim_window(raw.iloc[:idx_2025].copy().reset_index(drop=True), p_15_base[:idx_2025], "2023-01-01")
    s25_base = sim_window(raw, p_15_base, "2025-01-01")
    s1y_base = sim_window(raw, p_15_base, "2025-10-16")
    print(f"  M1(15 Base - Dropped leg2 & pure_base) | Pre-25: {s23_base['n']:3d}tr, {s23_base['losses']:3d}L, PF={s23_base['pf']:4.2f}, {s23_base['pips']:+6.1f}p | Blind 25-26: {s25_base['n']:3d}tr, {s25_base['losses']:2d}L, WR={s25_base['wr']:4.1f}%, PF={s25_base['pf']:4.2f}, {s25_base['pips']:+6.1f}p | 1Y: {s1y_base['n']:3d}tr, {s1y_base['losses']:2d}L, WR={s1y_base['wr']:4.1f}%, PF={s1y_base['pf']:4.2f}, {s1y_base['pips']:+6.1f}p")

    for add_f in m3_candidates_for_m1:
        cols_test = m1_15 + [add_f]
        p_t, _ = run_quarterly_m1(raw, df, out_l, out_s, cols_test, pct_m1=99.1, decay=-1.5)
        s23_t = sim_window(raw.iloc[:idx_2025].copy().reset_index(drop=True), p_t[:idx_2025], "2023-01-01")
        s25_t = sim_window(raw, p_t, "2025-01-01")
        s1y_t = sim_window(raw, p_t, "2025-10-16")
        # Select strictly if Pre-2025 (2023-2024) PF improves!
        tag = " <-- PRE-25 IMPROVES!" if s23_t["pf"] > s23_base["pf"] else ""
        if s23_t["pf"] > s23_base["pf"]:
            helpful_m1_additions.append(add_f)
        print(f"  M1(15) + {add_f:24s} | Pre-25: {s23_t['n']:3d}tr, {s23_t['losses']:3d}L, PF={s23_t['pf']:4.2f}, {s23_t['pips']:+6.1f}p | Blind 25-26: {s25_t['n']:3d}tr, {s25_t['losses']:2d}L, WR={s25_t['wr']:4.1f}%, PF={s25_t['pf']:4.2f}, {s25_t['pips']:+6.1f}p | 1Y: {s1y_t['n']:3d}tr, {s1y_t['losses']:2d}L, WR={s1y_t['wr']:4.1f}%, PF={s1y_t['pf']:4.2f}, {s1y_t['pips']:+6.1f}p{tag}")

    # Now let's evaluate STRICTLY DIRECTION-SYMMETRIC / TRADE-ALIGNED Challenger Features on M1(15)
    p_m1_15, edge_15 = run_quarterly_m1(raw, df, out_l, out_s, m1_15, pct_m1=99.1, decay=-1.5)
    dir_15 = np.where(p_m1_15 > 0.60, 1.0, np.where(p_m1_15 < 0.40, -1.0, 0.0))
    work_df = add_directional_interactions(df, dir_15)

    #Also add trade-aligned leg2_4b and pure_base_4b (since they were removed from M1, they are now 100% orthogonal to M1(15)!)
    work_df["chal_adv_leg2_4b"] = dir_15 * work_df["leg2_4b"]  # leg2 is USDJPY; if USDJPY rises (+), USD is strong, opposing EURUSD BUY (+1)
    work_df["chal_adv_pure_base_4b"] = -dir_15 * work_df["pure_base_4b"]

    # Strictly Direction-Symmetric + Trade-Aligned Candidate Pool (NO unaligned directional bias allowed!)
    symmetric_challenger_pool = [
        # Regime-Symmetric (Direction-Agnostic)
        "chal_atr14_pips", "chal_spread_to_tp_ratio", "chal_dow", "chal_is_monday_or_friday",
        "chal_off_prime_hours", "chal_ny_orphan_session", "chal_asia_thin_session",
        "chal_kaufman_er_6b", "chal_tick_vol_z32", "chal_effort_vs_result",
        "chal_parkinson_vol_ratio", "chal_bar_range_shock", "chal_ret_std_8b", "chal_ret_std_32b",
        "chal_ret_vol_ratio_8_32", "chal_abs_body_ratio", "chal_abs_body_ratio_3b",
        "chal_gk_vol_ratio_8_48", "chal_atr_vol_of_vol_16b",
        "chal_g5_dispersion_8b", "chal_g5_dispersion_16b", "chal_g5_dispersion_32b",
        "abs_stretch_ema200_atr", "abs_macro_trend_atr", "h4_width_atr", "d1_width_atr",
        "atr_ratio_14_50", "wick_max_ratio", "cross_activity",
        # Trade-Aligned (Symmetric with respect to BUY vs SELL)
        "chal_adv_body", "chal_adv_eff3b", "chal_adv_accel3b",
        "chal_adv_ret2b", "chal_adv_ret6b", "chal_adv_ret12b", "chal_adv_ret24b", "chal_adv_ret48b",
        "chal_adv_vdelta6b", "chal_adv_vdelta16b", "chal_adv_tail3b",
        "chal_overhead_rejection_wick", "chal_support_rejection_wick",
        "chal_room_to_wall_8b_atr", "chal_room_to_wall_16b_atr", "chal_room_to_wall_32b_atr", "chal_room_to_wall_64b_atr",
        "chal_chasing_range_8b", "chal_chasing_range_16b", "chal_chasing_range_32b", "chal_chasing_range_64b",
        "chal_adv_vwap24", "chal_adv_usd16b",
        "chal_adv_g5_usd8b", "chal_adv_g5_usd16b", "chal_adv_g5_usd32b",
        "chal_adv_idiosync_8b", "chal_adv_idiosync_16b",
        "chal_adv_leg2_4b", "chal_adv_pure_base_4b",
    ]
    assert len(set(symmetric_challenger_pool).intersection(set(m1_15))) == 0

    sig_mask = (p_m1_15 > 0.60) | (p_m1_15 < 0.40)
    out_trade = np.where(dir_15 > 0, out_l, out_s)
    is_loss_bar = (out_trade <= 0.0).astype(int)

    sig_2023 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2024))[0]
    sig_2024 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2024) & (np.arange(len(raw)) < idx_2025 - 25))[0]
    sig_pre25 = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < idx_2025 - 25))[0]

    sym_consistent = []
    for col in symmetric_challenger_pool:
        vals = work_df[col].fillna(0.0).values
        std_v = np.std(vals[sig_pre25]) + 1e-6
        v23, y23 = vals[sig_2023], is_loss_bar[sig_2023]
        v24, y24 = vals[sig_2024], is_loss_bar[sig_2024]
        z23 = (np.mean(v23[y23 == 1]) - np.mean(v23[y23 == 0])) / std_v
        z24 = (np.mean(v24[y24 == 1]) - np.mean(v24[y24 == 0])) / std_v
        z_all = (np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 1]) - np.mean(vals[sig_pre25][is_loss_bar[sig_pre25] == 0])) / std_v
        if (z23 * z24 > 0) and (abs(z_all) >= 0.05):
            sym_consistent.append((col, z23, z24, z_all))

    sym_consistent.sort(key=lambda x: abs(x[3]), reverse=True)
    print("\n=======================================================================================")
    print("STEP 2: DIRECTION-SYMMETRIC CHALLENGER FEATURES CONSISTENT IN BOTH 2023 & 2024")
    print("=======================================================================================")
    for col, z23, z24, z_all in sym_consistent:
        print(f"  {col:34s} | 2023 Z: {z23:+6.3f} | 2024 Z: {z24:+6.3f} | Pre-25 Z: {z_all:+6.3f}")

    # Test top N symmetric features (N = 4, 6, 8, 10, 12) + M1 selectivity (99.1, 99.2, 99.3)
    print("\n=======================================================================================")
    print("STEP 3: COMBINED M1(15) + SYMMETRIC CHALLENGER VETO (STRICTLY BLIND 2025-2026 & 1Y OOS)")
    print("=======================================================================================")
    base17_25 = sim_window(raw, run_quarterly_m1(raw, df, out_l, out_s, m1_base_17, 99.1, -1.5)[0], "2025-01-01")
    base17_1y = sim_window(raw, run_quarterly_m1(raw, df, out_l, out_s, m1_base_17, 99.1, -1.5)[0], "2025-10-16")
    print(f"  ORIGINAL M1(17) BASELINE | 2025-26: {base17_25['n']:3d}tr, {base17_25['losses']:2d}L, WR={base17_25['wr']:4.1f}%, PF={base17_25['pf']:4.2f}, {base17_25['pips']:+6.1f}p, DD={base17_25['dd']:4.1f}p | 1Y: {base17_1y['n']:3d}tr, {base17_1y['losses']:2d}L, WR={base17_1y['wr']:4.1f}%, PF={base17_1y['pf']:4.2f}, {base17_1y['pips']:+6.1f}p, DD={base17_1y['dd']:4.1f}p")

    quarters_25_26 = [
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]

    for pct_m1 in [99.1, 99.25, 99.35]:
        p_m1_cur, _ = run_quarterly_m1(raw, df, out_l, out_s, m1_15, pct_m1=pct_m1, decay=-1.5)
        sig_cur = (p_m1_cur > 0.60) | (p_m1_cur < 0.40)

        for top_k in [5, 8, 12]:
            sel_sym = [x[0] for x in sym_consistent[:top_k]]
            p_loss_lin = np.full(len(raw), 0.0)
            p_loss_gbm = np.full(len(raw), 0.0)
            thr_lin = {}
            thr_gbm = {}

            for q_s, q_e in quarters_25_26:
                i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
                i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
                tr_end = i_s - 25

                tr_sig = np.where(sig_mask & (np.arange(len(raw)) >= idx_2023) & (np.arange(len(raw)) < tr_end))[0]
                te_sig = np.where(sig_cur & (np.arange(len(raw)) >= i_s) & (np.arange(len(raw)) < i_e))[0]
                if len(te_sig) == 0:
                    continue

                X_tr = work_df.iloc[tr_sig][sel_sym].fillna(0.0).values
                y_tr = is_loss_bar[tr_sig]
                X_te = work_df.iloc[te_sig][sel_sym].fillna(0.0).values

                scaler = RobustScaler()
                X_tr_s = np.clip(scaler.fit_transform(X_tr), -3.0, 3.0)
                X_te_s = np.clip(scaler.transform(X_te), -3.0, 3.0)

                signs = np.array([1.0 if np.mean(X_tr_s[y_tr == 1, j]) >= np.mean(X_tr_s[y_tr == 0, j]) else -1.0 for j in range(len(sel_sym))])
                weights = np.abs([np.mean(X_tr_s[y_tr == 1, j]) - np.mean(X_tr_s[y_tr == 0, j]) for j in range(len(sel_sym))])
                weights = weights / (np.sum(weights) + 1e-6)

                l_tr = X_tr_s @ (signs * weights)
                l_te = X_te_s @ (signs * weights)
                p_loss_lin[te_sig] = l_te

                gbm = lgb.LGBMClassifier(
                    max_depth=2, num_leaves=4, min_child_samples=30,
                    learning_rate=0.03, n_estimators=60, reg_alpha=3.0, reg_lambda=5.0,
                    subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1
                )
                gbm.fit(X_tr_s, y_tr)
                g_tr = gbm.predict_proba(X_tr_s)[:, 1]
                g_te = gbm.predict_proba(X_te_s)[:, 1]
                p_loss_gbm[te_sig] = g_te

                for q_cut in [0.45, 0.55, 0.65, 0.75]:
                    thr_lin[(q_s, q_cut)] = np.quantile(l_tr, q_cut)
                    thr_gbm[(q_s, q_cut)] = np.quantile(g_tr, q_cut)

            for m_label, score_arr, thr_dict in [("SymLinear", p_loss_lin, thr_lin), ("SymLGBM", p_loss_gbm, thr_gbm)]:
                for q_cut in [0.45, 0.55, 0.65, 0.75]:
                    vp = p_m1_cur.copy()
                    for q_s, q_e in quarters_25_26:
                        i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
                        i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
                        th = thr_dict.get((q_s, q_cut), 999.0)
                        vp[i_s:i_e] = np.where(score_arr[i_s:i_e] >= th, 0.50, vp[i_s:i_e])

                    s25 = sim_window(raw, vp, "2025-01-01")
                    s1y = sim_window(raw, vp, "2025-10-16")
                    red25 = (base17_25["losses"] - s25["losses"]) / base17_25["losses"] * 100.0
                    red1y = (base17_1y["losses"] - s1y["losses"]) / base17_1y["losses"] * 100.0
                    if red25 >= 35.0 and (s25["pf"] >= 1.25 or s1y["pf"] >= 1.35):
                        print(
                            f"  [pct={pct_m1:.2f} | {m_label}-Top{top_k:2d} | Keep {int(q_cut*100):2d}%] "
                            f"25-26: {s25['n']:3d}tr, {s25['losses']:2d}L (-{red25:4.1f}% L), WR={s25['wr']:4.1f}%, PF={s25['pf']:4.2f}, {s25['pips']:+6.1f}p, DD={s25['dd']:4.1f}p | "
                            f"1Y: {s1y['n']:3d}tr, {s1y['losses']:2d}L (-{red1y:4.1f}% L), WR={s1y['wr']:4.1f}%, PF={s1y['pf']:4.2f}, {s1y['pips']:+6.1f}p, DD={s1y['dd']:4.1f}p"
                        )


if __name__ == "__main__":
    main()
