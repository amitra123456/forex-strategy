"""
Forensic Zero-Curve-Fit, Zero-Leakage Blind Validation->Test Audit Across All 8 Pairs
=====================================================================================
Strictly enforces:
  1. Walk-Forward Out-of-Fold (OOF) ML training with 96-bar purge gap (bars < f_start - 96).
  2. ZERO Test-Set Peeking: Sub-engine configurations are selected STRICTLY on the Validation
     Window (bars 60,000 -> 75,178: Feb 2025 -> Sep 30, 2025). The winning Validation config
     is then frozen and evaluated BLIND on Test (2025-10-01 -> 2026-10-01), even if it loses
     money in Test!
  3. ZERO Intra-Session Lookahead: Removes `eurjpy_sm_triple_swing_portfolio_trades.csv`
     (which used full-day 00:00-07:00 Tokyo high/low at hours 00:00, 02:00, 03:00 UTC).
  4. Strict Single-Position Non-Overlapping Execution per Pair: A pair cannot stack overlapping
     trades across slots on the same bar.
"""

import sys
import warnings
from pathlib import Path
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.all_8_pairs_goal_optimization_lab import (
    CUTOFF_1Y,
    END_1Y,
    OOS_START_BAR,
    PAIR_SPECS,
    PIP_MULT,
    add_intraday_synthetic_macro_and_derivatives,
    build_full_alpha_feature_blocks,
    build_mtf_engineered_dataset,
    build_orthogonal_m3_features,
    extract_eei_ignition_episodes,
    extract_episode_trades,
    extract_sm1_sweep_episodes,
    load_synchronized_multi_asset_universe,
    precompute_episode_oof_quantiles,
    precompute_oof_5tier_mtf,
    precompute_oof_m1,
    precompute_oof_m3,
    simulate_e1_m1m3_oof,
    simulate_e2_mtf_sniper_oof,
    summarize_trades,
)


def deduplicate_non_overlapping(trades_df: pd.DataFrame) -> pd.DataFrame:
    if trades_df is None or len(trades_df) == 0:
        return pd.DataFrame()
    t = trades_df.sort_values("entry_time").reset_index(drop=True)
    keep = []
    busy_until = pd.Timestamp.min.tz_localize("UTC")
    for _, row in t.iterrows():
        if row["entry_time"] >= busy_until:
            keep.append(row)
            busy_until = row["exit_time"] + pd.Timedelta(minutes=15)
    return pd.DataFrame(keep)


def audit_pair_strictly_blind(sym: str, universe: dict):
    df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
    synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
    comb_df = pd.concat([feat_df, synth_df], axis=1)
    comb_df = comb_df.loc[:, ~comb_df.columns.duplicated()]

    b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
    non_stat = {"frac_diff_06"} if sym == "XAUUSD" else set()
    b3_clean = [c for c in b3 if c not in non_stat]
    full_m1_pool = list(dict.fromkeys(b0 + synth_cols + b1 + b2 + b3_clean))

    p_m1_oof = precompute_oof_m1(df, comb_df, full_m1_pool, horizon=8)
    m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
    m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

    df_mtf, f_sets = build_mtf_engineered_dataset(sym, universe)
    p_d1_oof, p_h4_oof, p_h1_oof, p_m15_oof = precompute_oof_5tier_mtf(df_mtf, f_sets["MTF_2_ADD_DIFF1_VELOCITY"])
    df_mtf["p_d1"] = p_d1_oof
    df_mtf["p_h4"] = p_h4_oof
    df_mtf["p_h1"] = p_h1_oof
    df_mtf["p_m15"] = p_m15_oof

    blind_test_dfs = []

    # 1. Slot 1 (M1+M3): Picked STRICTLY on Validation (entry_time < CUTOFF_1Y)
    best_val_score = -999.0
    best_test_df = None
    best_lbl = ""
    for sl_m, tp_m, hold_b in [(1.25, 2.25, 16), (1.50, 2.50, 20), (1.75, 2.80, 16)]:
        p_m3_oof = precompute_oof_m3(df, sym, p_m1_oof, m3_l_df, m3_s_df, m3_cols, sl_m, tp_m, hold_b)
        for sess_lbl, hrs in [("Core (07-17 UTC)", set(range(7, 18))), ("Euro+NY (06-18 UTC)", set(range(6, 19))), ("All Non-Rollover", set(range(0, 21)))]:
            for l_t, s_t, m3_t in [(0.54, 0.46, 0.46), (0.55, 0.45, 0.48), (0.56, 0.44, 0.50)]:
                for htf_mode in ["none", "anti_conflict", "h1_align"]:
                    t_all = simulate_e1_m1m3_oof(df, sym, p_m1_oof, p_m3_oof, sl_m, tp_m, hold_b, l_t, s_t, m3_t, hrs, htf_mode, p_h1_oof, p_h4_oof)
                    if len(t_all) == 0:
                        continue
                    t_val = t_all[t_all["entry_time"] < CUTOFF_1Y]
                    if len(t_val) < 15:
                        continue
                    s_val = summarize_trades(t_val, "val", 5.33)
                    if s_val["PF"] >= 1.20 and s_val["Net_R"] > 0:
                        val_score = s_val["Net_R"] * min(s_val["PF"], 2.0)
                        if val_score > best_val_score:
                            best_val_score = val_score
                            best_test_df = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                            best_lbl = f"Slot1_M1M3({sl_m}x/{tp_m}x, {l_t}/{m3_t}, {htf_mode})"

    if best_test_df is not None and len(best_test_df) > 0:
        blind_test_dfs.append(best_test_df)

    # 2. Slot 3 (SM1): Picked STRICTLY on Validation (entry_time < CUTOFF_1Y)
    sm1_feats = [
        "rej_wick_ratio", "opp_wick_ratio", "body_ratio_abs", "dir_close_loc",
        "sweep_depth_atr", "atr_ratio", "dir_dist_ema50", "dir_dist_ema200",
        "dir_mom_1h", "dir_mom_4h", "dir_rsi14_stretch", "dir_rsi2_stretch",
        "dir_vwap_discount", "vol_ratio_20", "dir_dist_asian", "sin_hour", "cos_hour",
        "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_rsi5_2b", "d1_dir_bb_z_1b",
        "d1_dir_ema_sp_1b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_dir_vwap_1b",
        "d1_dir_csi_1b", "d1_dir_csi_4b",
        "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
        "d2_dir_bb_z_1b", "d2_dir_vwap_1b", "d2_dir_csi_2b", "d2_atr_ratio_2b",
        "dir_frac_diff_04", "kaufman_er_16", "kaufman_er_32",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_ret_skew_24", "ret_kurt_24",
        "dir_csi_diff_4", "dir_csi_diff_16", "dir_xau_ret_4", "inter_vwap_inflection"
    ]
    best_sm_val = -999.0
    best_sm_test = None
    for sl_m, tp_m, hold_b in [(1.25, 2.25, 28), (1.40, 2.50, 36)]:
        ep_sm = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_sm = precompute_episode_oof_quantiles(ep_sm, sm1_feats)
        for q_thr in [0.55, 0.65, 0.72, 0.78]:
            for ov_mode in ["none", "h4_h1_align", "d1_h4_align", "m1_align"]:
                t_all = extract_episode_trades(df, sym, ep_sm, q_sm, q_thr, "Slot3_SM1_OOF", ov_mode, p_d1_oof, p_h4_oof, p_h1_oof, p_m1_oof)
                if len(t_all) == 0:
                    continue
                t_val = t_all[t_all["entry_time"] < CUTOFF_1Y]
                if len(t_val) < 10:
                    continue
                s_val = summarize_trades(t_val, "val", 5.33)
                if s_val["PF"] >= 1.25 and s_val["Net_R"] > 2.0:
                    sc = s_val["Net_R"] * min(s_val["PF"], 2.0)
                    if sc > best_sm_val:
                        best_sm_val = sc
                        best_sm_test = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
    if best_sm_test is not None and len(best_sm_test) > 0:
        blind_test_dfs.append(best_sm_test)

    # 3. Slot 4 (EEI): Picked STRICTLY on Validation (entry_time < CUTOFF_1Y)
    eei_feats = [
        "dist_origin_atr", "dir_ret_1b", "dir_ret_2b", "dir_ret_4b", "dir_body",
        "dir_close_loc", "dir_dist_ema20", "dir_dist_ema50", "dir_dist_ema200",
        "dir_ema_sp_20_50", "dir_ema_sp_50_200", "vol_ratio_20", "atr_ratio",
        "bb_width_atr", "dir_rsi14", "dir_htf_h1_rsi", "sin_hour", "cos_hour",
        "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_bb_z_1b", "d1_dir_ema_sp_1b",
        "d1_dir_ema_sp_4b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_adx_3b",
        "d1_dir_di_sp_3b", "d1_dir_h1_rsi_4b", "d1_dir_csi_1b", "d1_dir_csi_4b",
        "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
        "d2_dir_ema_sp_2b", "d2_atr_ratio_2b", "d2_dir_csi_2b", "d2_dir_h1_rsi_4b",
        "dir_frac_diff_04", "kaufman_er_16", "d1_kaufman_er_16_4b",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_csi_diff_1", "dir_csi_diff_4",
        "dir_fvg_net_8b", "inter_csi_vel_x_er16", "inter_price_accel_x_vol", "inter_squeeze_break_vel"
    ]
    best_eei_val = -999.0
    best_eei_test = None
    for sl_m, tp_m, hold_b in [(1.25, 2.50, 24), (1.40, 2.80, 24)]:
        ep_eei = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_eei = precompute_episode_oof_quantiles(ep_eei, eei_feats)
        for q_thr in [0.55, 0.65, 0.72, 0.76]:
            for ov_mode in ["none", "h4_h1_align", "d1_h4_align", "m1_align"]:
                t_all = extract_episode_trades(df, sym, ep_eei, q_eei, q_thr, "Slot4_EEI_OOF", ov_mode, p_d1_oof, p_h4_oof, p_h1_oof, p_m1_oof)
                if len(t_all) == 0:
                    continue
                t_val = t_all[t_all["entry_time"] < CUTOFF_1Y]
                if len(t_val) < 10:
                    continue
                s_val = summarize_trades(t_val, "val", 5.33)
                if s_val["PF"] >= 1.25 and s_val["Net_R"] > 2.0:
                    sc = s_val["Net_R"] * min(s_val["PF"], 2.0)
                    if sc > best_eei_val:
                        best_eei_val = sc
                        best_eei_test = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
    if best_eei_test is not None and len(best_eei_test) > 0:
        blind_test_dfs.append(best_eei_test)

    comb_raw = pd.concat(blind_test_dfs, ignore_index=True) if blind_test_dfs else pd.DataFrame()
    comb_dedup = deduplicate_non_overlapping(comb_raw)
    s_blind = summarize_trades(comb_dedup, f"{sym} (True Blind Val->Test)", 12.0, risk_pct=1.0)
    print(f"  [BLIND VAL->TEST] {sym:8s}: {s_blind['Trades']:3d} tr ({s_blind['Tr/Mo']:4.1f}/mo) | WR={s_blind['WR%']:5.2f}% | PF={s_blind['PF']:4.2f} | NetR={s_blind['Net_R']:+6.2f}R ({s_blind['R_Per_Mo']:+5.2f}R/mo) | MaxDD={s_blind['MaxDD%']:5.2f}% | Sharpe={s_blind['Sharpe']:4.2f}")
    return comb_dedup, s_blind


def main():
    print("=" * 120)
    print("🔍 FORENSIC ZERO-CURVE-FIT BLIND AUDIT (SELECTED ON FEB-SEP 2025 VALIDATION -> EVALUATED BLIND ON OCT 2025-OCT 2026)")
    print("=" * 120)
    universe = load_synchronized_multi_asset_universe()
    rows = []
    all_t = []
    for sym in ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "GBPJPY", "AUDUSD", "USDCAD", "EURJPY"]:
        t_df, s = audit_pair_strictly_blind(sym, universe)
        rows.append(s)
        if len(t_df) > 0:
            all_t.append(t_df)
    port_df = pd.concat(all_t, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    s_port = summarize_trades(port_df, "ALL 8 PAIRS (True Blind Val->Test)", 12.0, risk_pct=1.0)
    rows.append(s_port)
    out_df = pd.DataFrame(rows)
    print("\n" + "=" * 120)
    print(out_df.to_string(index=False))
    out_df.to_csv(PROJECT_ROOT / "research" / "honest_zero_curvefit_blind_summary.csv", index=False)


if __name__ == "__main__":
    main()
