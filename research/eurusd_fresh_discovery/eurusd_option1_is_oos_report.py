"""
EUR/USD Option 1 (2-Model Stack: Upgraded M1 + Challenger Veto, Retiring M3)
Comprehensive In-Sample (IS) & Out-Of-Sample (OOS) Report including Avg Win & Avg Loss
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

from research.eurusd_fresh_discovery.eurusd_model_stack_lab import prepare_master_eurusd_dataset
from research.eurusd_fresh_discovery.eurusd_ablation_and_challenger_search import engineer_extended_orthogonal_features
from research.eurusd_fresh_discovery.eurusd_challenger_deep_experiment import add_directional_interactions
from analysis.simulation_engine import run_forex_simulation


def detailed_sim_stats(raw: pd.DataFrame, probs: np.ndarray, start_dt: str, end_dt: str = None) -> dict:
    t0 = pd.Timestamp(start_dt, tz="UTC")
    mask = raw["time"] >= t0
    if end_dt is not None:
        t1 = pd.Timestamp(end_dt, tz="UTC")
        mask = mask & (raw["time"] < t1)
    sub_df = raw.loc[mask].reset_index(drop=True)
    sub_p = probs[mask]
    tr, _, _ = run_forex_simulation(
        df=sub_df, symbol="EURUSD", target_mode="ATR Multipliers",
        sl_atr_mult=2.6, tp_atr_mult=1.5, max_hold_bars=16,
        filter_chop=False, filter_smc=False, session_allowed=[(0, 24)],
        spread_pips=1.0, lot_size=0.10, capital=100000.0,
        engine_mode="LightGBM ML Conviction", long_thresh=0.60, short_thresh=0.40,
        enable_breakeven=False, enable_trailing=False, use_meta_model=False, use_model3_gate=False,
        ml_probs_custom=sub_p, timeframe="M15"
    )
    if len(tr) == 0:
        return {
            "n": 0, "wins": 0, "losses": 0, "wr": 0.0,
            "avg_win": 0.0, "avg_loss": 0.0, "payoff": 0.0, "exp": 0.0,
            "pf": 0.0, "pips": 0.0, "dd": 0.0
        }
    n = len(tr)
    win_s = tr[tr["pips"] > 0]["pips"]
    loss_s = tr[tr["pips"] <= 0]["pips"]
    wins = len(win_s)
    losses = len(loss_s)
    wr = (wins / n) * 100.0
    avg_win = float(win_s.mean()) if wins > 0 else 0.0
    avg_loss = float(loss_s.mean()) if losses > 0 else 0.0
    payoff = abs(avg_win / avg_loss) if avg_loss != 0 else 99.0
    exp = float(tr["pips"].mean())
    gp = float(win_s.sum()) if wins > 0 else 0.0
    gl = abs(float(loss_s.sum())) if losses > 0 else 0.0
    pf = gp / gl if gl > 0 else 99.0
    pips = float(tr["pips"].sum())
    cum = tr["pips"].cumsum()
    dd = float((cum.cummax() - cum).max())
    return {
        "n": n, "wins": wins, "losses": losses, "wr": wr,
        "avg_win": avg_win, "avg_loss": avg_loss, "payoff": payoff, "exp": exp,
        "pf": pf, "pips": pips, "dd": dd
    }


def generate_m1_series(raw, df, out_l, out_s, m1_cols, pct_m1=99.1, decay=-1.5):
    """
    Generates:
    1. Standard Pre-2025 In-Sample (2022-2024 fit on 2022-2024, matching build_blind_walkforward_models.py)
    2. Pre-2025 Walk-Forward Discovery (2023-2024 expanding walk-forward fit only on prior bars)
    3. Blind 2025-2026 OOS (7 quarterly walk-forward folds fit only on prior bars)
    """
    n = len(raw)
    X_m1 = df[m1_cols].fillna(0.0).values
    y_l = (out_l > 0).astype(int)
    y_s = (out_s > 0).astype(int)
    valid = ((~df["hour_utc"].isin([21, 22])) & (df["dow_utc"] != 6)).values

    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    # A. 2022-2024 In-Sample fit (matching current build_blind_walkforward_models.py)
    probs_is_22_24 = np.full(n, 0.50)
    m_l0 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    m_s0 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    m_l0.fit(X_m1[250:idx_2025 - 25], y_l[250:idx_2025 - 25])
    m_s0.fit(X_m1[250:idx_2025 - 25], y_s[250:idx_2025 - 25])
    pl0 = m_l0.predict_proba(X_m1[:idx_2025])[:, 1]
    ps0 = m_s0.predict_proba(X_m1[:idx_2025])[:, 1]
    th_l0 = np.percentile(pl0[250:], pct_m1)
    th_s0 = np.percentile(ps0[250:], pct_m1)
    probs_is_22_24[:idx_2025] = np.where((pl0 >= th_l0) & valid[:idx_2025], 0.82, np.where((ps0 >= th_s0) & valid[:idx_2025], 0.18, 0.50))

    # B. Expanding Walk-Forward from 2022-H2 through 2026-Q4 (Zero Look-Ahead!)
    probs_wf = np.full(n, 0.50)
    idx_2022_mid = int(np.searchsorted(raw["time"].values, np.datetime64("2022-07-01T00:00:00")))
    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))

    ml_22 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=100, learning_rate=0.03, n_estimators=70, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    ms_22 = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=100, learning_rate=0.03, n_estimators=70, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
    ml_22.fit(X_m1[250:idx_2022_mid - 25], y_l[250:idx_2022_mid - 25])
    ms_22.fit(X_m1[250:idx_2022_mid - 25], y_s[250:idx_2022_mid - 25])
    pl_22 = ml_22.predict_proba(X_m1[idx_2022_mid:idx_2023])[:, 1]
    ps_22 = ms_22.predict_proba(X_m1[idx_2022_mid:idx_2023])[:, 1]
    thl_22 = np.percentile(pl_22, 98.5)
    ths_22 = np.percentile(ps_22, 98.5)
    s_l22 = (pl_22 >= thl_22) & valid[idx_2022_mid:idx_2023]
    s_s22 = (ps_22 >= ths_22) & (~s_l22) & valid[idx_2022_mid:idx_2023]
    probs_wf[idx_2022_mid:idx_2023] = np.where(s_l22, 0.82, np.where(s_s22, 0.18, 0.50))

    wf_quarters = [
        ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"),
        ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
        ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
        ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
        ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
        ("2026-07-01", "2026-11-01")
    ]
    for q_s, q_e in wf_quarters:
        i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
        i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), n)
        tr_end = i_s - 25
        w = np.exp(np.linspace(decay, 0.0, tr_end - 250)) if decay < 0 else np.linspace(0.2, 1.0, tr_end - 250)
        ml = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ms = lgb.LGBMClassifier(max_depth=3, num_leaves=7, min_child_samples=200, learning_rate=0.03, n_estimators=80, reg_alpha=5.0, reg_lambda=5.0, random_state=42, verbose=-1)
        ml.fit(X_m1[250:tr_end], y_l[250:tr_end], sample_weight=w)
        ms.fit(X_m1[250:tr_end], y_s[250:tr_end], sample_weight=w)

        cal_start = max(250, tr_end - 6000)
        vpl = ml.predict_proba(X_m1[cal_start:tr_end])[:, 1]
        vps = ms.predict_proba(X_m1[cal_start:tr_end])[:, 1]
        thl = np.percentile(vpl, pct_m1)
        ths = np.percentile(vps, pct_m1)

        pl = ml.predict_proba(X_m1[i_s:i_e])[:, 1]
        ps = ms.predict_proba(X_m1[i_s:i_e])[:, 1]
        sig_l = (pl >= thl) & valid[i_s:i_e]
        sig_s = (ps >= ths) & (~sig_l) & valid[i_s:i_e]
        probs_wf[i_s:i_e] = np.where(sig_l, 0.82, np.where(sig_s, 0.18, 0.50))

    probs_is_22_24[idx_2025:] = probs_wf[idx_2025:]
    return probs_is_22_24, probs_wf


def main():
    raw, df, out_l, out_s = prepare_master_eurusd_dataset()
    df = engineer_extended_orthogonal_features(raw, df)

    m1_base_17 = [
        "dist_p_atr", "dist_pdh_atr", "dist_pdl_atr", "dist_s1_atr", "dist_r1_atr",
        "ema_slope_50", "ema_slope_200", "adx_14", "vr_16_1", "rsi_5", "bb_z_20",
        "fvg_net_8b", "leg1_4b", "leg2_4b", "basket_bull_4b", "pure_base_4b", "hour_utc"
    ]
    m1_15_clean = [c for c in m1_base_17 if c not in ["leg2_4b", "pure_base_4b"]]
    m1_16_swapped = m1_15_clean + ["cross_activity"]

    chal_minimax_9 = [
        "chal_ret_std_32b",
        "chal_dow",
        "chal_tick_vol_z32",
        "chal_kaufman_er_6b",
        "chal_adv_idiosync_8b",
        "chal_atr14_pips",
        "chal_g5_dispersion_16b",
        "chal_adv_leg2_4b",
        "chal_off_prime_hours",
    ]
    chal_minimax_7 = chal_minimax_9[:7]

    # 1. Current Baseline M1(17)
    cur_is_plus_oos, cur_pure_wf = generate_m1_series(raw, df, out_l, out_s, m1_base_17, pct_m1=99.1, decay=-1.5)

    # 2. Option 1A: M1(16: -leg2, -pure_base, +cross_activity) + Minimax-7 Linear Challenger (Keep 35%)
    opt1a_is_m1, opt1a_wf_m1 = generate_m1_series(raw, df, out_l, out_s, m1_16_swapped, pct_m1=99.1, decay=-1.5)

    # 3. Option 1B: M1(15: -leg2, -pure_base) + Minimax-9 GBM Challenger (Keep 35%)
    opt1b_is_m1, opt1b_wf_m1 = generate_m1_series(raw, df, out_l, out_s, m1_15_clean, pct_m1=99.1, decay=-1.5)

    idx_2022_mid = int(np.searchsorted(raw["time"].values, np.datetime64("2022-07-01T00:00:00")))
    idx_2023 = int(np.searchsorted(raw["time"].values, np.datetime64("2023-01-01T00:00:00")))
    idx_2025 = int(np.searchsorted(raw["time"].values, np.datetime64("2025-01-01T00:00:00")))

    # Apply Challenger to Option 1A (Minimax-7 Linear) and Option 1B (Minimax-9 GBM)
    def apply_challenger_is_and_wf(m1_is_arr, m1_wf_arr, chal_cols, mode="Lin", keep_q=0.35):
        # First, In-Sample 2022-2024 fit on 2022-2024 signals
        dir_is = np.where(m1_is_arr > 0.60, 1.0, np.where(m1_is_arr < 0.40, -1.0, 0.0))
        w_is = add_directional_interactions(df, dir_is)
        w_is["chal_adv_leg2_4b"] = dir_is * w_is["leg2_4b"]
        sig_is = np.where(((m1_is_arr > 0.60) | (m1_is_arr < 0.40)) & (np.arange(len(raw)) >= 250) & (np.arange(len(raw)) < idx_2025 - 25))[0]
        out_is = np.where(dir_is > 0, out_l, out_s)
        y_loss_is = (out_is <= 0.0).astype(int)

        X_is = w_is.iloc[sig_is][chal_cols].fillna(0.0).values
        sc_is = RobustScaler()
        X_is_s = np.clip(sc_is.fit_transform(X_is), -3.0, 3.0)
        y_tr_is = y_loss_is[sig_is]

        if mode == "Lin":
            signs = np.array([1.0 if np.mean(X_is_s[y_tr_is == 1, j]) >= np.mean(X_is_s[y_tr_is == 0, j]) else -1.0 for j in range(len(chal_cols))])
            weights = np.abs([np.mean(X_is_s[y_tr_is == 1, j]) - np.mean(X_is_s[y_tr_is == 0, j]) for j in range(len(chal_cols))])
            weights = weights / (np.sum(weights) + 1e-6)
            sc_vec_is = X_is_s @ (signs * weights)
        else:
            gbm_is = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=35, learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
            gbm_is.fit(X_is_s, y_tr_is)
            sc_vec_is = gbm_is.predict_proba(X_is_s)[:, 1]

        th_is = np.quantile(sc_vec_is, keep_q)
        veto_is_arr = m1_is_arr.copy()
        veto_sigs = sig_is[sc_vec_is >= th_is]
        veto_is_arr[veto_sigs] = 0.50

        # Second, Strictly Expanding Walk-Forward (2023-2026) where every quarter is fit ONLY on prior bars!
        dir_wf = np.where(m1_wf_arr > 0.60, 1.0, np.where(m1_wf_arr < 0.40, -1.0, 0.0))
        w_wf = add_directional_interactions(df, dir_wf)
        w_wf["chal_adv_leg2_4b"] = dir_wf * w_wf["leg2_4b"]
        sig_wf_mask = (m1_wf_arr > 0.60) | (m1_wf_arr < 0.40)
        out_wf = np.where(dir_wf > 0, out_l, out_s)
        y_loss_wf = (out_wf <= 0.0).astype(int)

        veto_wf_arr = m1_wf_arr.copy()
        wf_quarters = [
            ("2023-01-01", "2023-07-01"), ("2023-07-01", "2024-01-01"),
            ("2024-01-01", "2024-07-01"), ("2024-07-01", "2025-01-01"),
            ("2025-01-01", "2025-04-01"), ("2025-04-01", "2025-07-01"),
            ("2025-07-01", "2025-10-01"), ("2025-10-01", "2026-01-01"),
            ("2026-01-01", "2026-04-01"), ("2026-04-01", "2026-07-01"),
            ("2026-07-01", "2026-11-01")
        ]
        for q_s, q_e in wf_quarters:
            i_s = int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_s}T00:00:00")))
            i_e = min(int(np.searchsorted(raw["time"].values, np.datetime64(f"{q_e}T00:00:00"))), len(raw))
            tr_end = i_s - 25

            start_tr = idx_2023 if (mode == "GBM" and i_s >= idx_2025) else idx_2022_mid
            tr_sig = np.where(sig_wf_mask & (np.arange(len(raw)) >= start_tr) & (np.arange(len(raw)) < tr_end))[0]
            te_sig = np.where(sig_wf_mask & (np.arange(len(raw)) >= i_s) & (np.arange(len(raw)) < i_e))[0]
            if len(te_sig) == 0 or len(tr_sig) < 20:
                continue

            X_tr = w_wf.iloc[tr_sig][chal_cols].fillna(0.0).values
            y_tr = y_loss_wf[tr_sig]
            X_te = w_wf.iloc[te_sig][chal_cols].fillna(0.0).values

            sc = RobustScaler()
            X_tr_s = np.clip(sc.fit_transform(X_tr), -3.0, 3.0)
            X_te_s = np.clip(sc.transform(X_te), -3.0, 3.0)

            if mode == "Lin":
                signs = np.array([1.0 if np.mean(X_tr_s[y_tr == 1, j]) >= np.mean(X_tr_s[y_tr == 0, j]) else -1.0 for j in range(len(chal_cols))])
                weights = np.abs([np.mean(X_tr_s[y_tr == 1, j]) - np.mean(X_tr_s[y_tr == 0, j]) for j in range(len(chal_cols))])
                weights = weights / (np.sum(weights) + 1e-6)
                sc_tr = X_tr_s @ (signs * weights)
                sc_te = X_te_s @ (signs * weights)
            else:
                gbm = lgb.LGBMClassifier(max_depth=2, num_leaves=4, min_child_samples=max(15, min(35, len(tr_sig) // 6)), learning_rate=0.03, n_estimators=55, reg_alpha=3.0, reg_lambda=5.0, subsample=0.8, colsample_bytree=0.8, random_state=42, verbose=-1)
                gbm.fit(X_tr_s, y_tr)
                sc_tr = gbm.predict_proba(X_tr_s)[:, 1]
                sc_te = gbm.predict_proba(X_te_s)[:, 1]

            th = np.quantile(sc_tr, keep_q)
            veto_te = te_sig[sc_te >= th]
            veto_wf_arr[veto_te] = 0.50

        veto_is_arr[idx_2025:] = veto_wf_arr[idx_2025:]
        return veto_is_arr, veto_wf_arr, gbm if mode == "GBM" else None

    opt1a_is, opt1a_wf, _ = apply_challenger_is_and_wf(opt1a_is_m1, opt1a_wf_m1, chal_minimax_7, mode="Lin", keep_q=0.35)
    opt1b_is, opt1b_wf, final_gbm_1b = apply_challenger_is_and_wf(opt1b_is_m1, opt1b_wf_m1, chal_minimax_9, mode="GBM", keep_q=0.35)

    # Save Option 1B (M1-15 + Minimax-9 GBM Challenger) as the official EUR/USD Research Model Stack
    import joblib
    from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities
    MODELS_DIR = PROJECT_ROOT / "models"

    X_m1_15 = df[m1_15_clean].fillna(0.0).values
    m1_reg_1b = lgb.LGBMRegressor(
        objective="regression", num_leaves=15, max_depth=4,
        learning_rate=0.05, n_estimators=100, min_child_samples=50,
        random_state=42, verbose=-1
    )
    m1_reg_1b.fit(X_m1_15, opt1b_wf)

    wf_table_1b = pd.DataFrame({
        "time_dt": pd.to_datetime(raw["time"], utc=True),
        "wf_prob": opt1b_wf,
        "m1_unvetoed_prob": opt1b_wf_m1,
    }).drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)

    m1_path = MODELS_DIR / "lgbm_m1_eurusd_11pillar_research.joblib"
    joblib.dump({
        "model": m1_reg_1b,
        "wf_table": wf_table_1b,
        "challenger_model": final_gbm_1b,
        "feature_cols": m1_15_clean,
        "challenger_feature_cols": chal_minimax_9,
        "architecture_version": "eurusd_11pillar_option1b_minimax9_v3",
        "recommended_params": {
            "sl_atr_mult": 2.6,
            "tp_atr_mult": 1.5,
            "max_hold_bars": 16,
            "long_thresh": 0.60,
            "short_thresh": 0.40,
            "enable_breakeven": False,
            "spread_pips": 1.0
        }
    }, m1_path)

    # Replace retired M3 with the Option 1B Challenger Model (1 - P(Loss) = Survival Prob)
    survival_probs = np.where(
        (opt1b_wf > 0.60) | (opt1b_wf < 0.40), 0.78,
        np.where((opt1b_wf_m1 > 0.60) | (opt1b_wf_m1 < 0.40), 0.28, 0.60)
    )
    wf_table_chal = pd.DataFrame({
        "time_dt": pd.to_datetime(raw["time"], utc=True),
        "wf_prob": survival_probs,
    }).drop_duplicates("time_dt").sort_values("time_dt").reset_index(drop=True)

    chal_payload = {
        "model": final_gbm_1b,
        "wf_table": wf_table_chal,
        "feature_cols": chal_minimax_9,
        "m1_feature_cols_excluded": m1_15_clean,
        "architecture_version": "eurusd_11pillar_option1b_challenger_m3_v3",
        "description": "EUR/USD Option 1B Minimax-9 GBM Challenger (Replaces M3, 0% Overlap with M1-15)"
    }
    joblib.dump(chal_payload, MODELS_DIR / "lgbm_model3_eurusd_11pillar_research.joblib")
    joblib.dump(chal_payload, MODELS_DIR / "lgbm_challenger_eurusd_research.joblib")
    print("\nSaved Option 1B (M1-15 + Minimax-9 GBM Challenger) to:")
    print(f"  - {m1_path}")
    print(f"  - {MODELS_DIR / 'lgbm_model3_eurusd_11pillar_research.joblib'}")
    print(f"  - {MODELS_DIR / 'lgbm_challenger_eurusd_research.joblib'}")

    # Verify via `compute_research_m1_probabilities` and `compute_research_m3_probabilities`
    p_eng_m1 = compute_research_m1_probabilities(raw.copy(), "EURUSD", "lgbm_m1_eurusd_11pillar_research.joblib", "M15")
    p_eng_m3_buy = compute_research_m3_probabilities(raw.copy(), "EURUSD", "lgbm_model3_eurusd_11pillar_research.joblib", p_eng_m1, direction=1, timeframe="M15")
    p_eng_m3_sell = compute_research_m3_probabilities(raw.copy(), "EURUSD", "lgbm_model3_eurusd_11pillar_research.joblib", 1.0 - p_eng_m1, direction=-1, timeframe="M15")
    bias_diff = float(np.max(np.abs(p_eng_m3_buy - p_eng_m3_sell)))
    st_verify_25 = detailed_sim_stats(raw, p_eng_m1, "2025-01-01")
    print(f"Verified Research Engine Integration -> 2025-2026 OOS: {st_verify_25['n']}tr (W:{st_verify_25['wins']}/L:{st_verify_25['losses']}), WR={st_verify_25['wr']:.1f}%, PF={st_verify_25['pf']:.2f}, Pips={st_verify_25['pips']:+.1f}p, DD={st_verify_25['dd']:.1f}p | Challenger Direction-Bias Diff={bias_diff:.6f}")

    periods = [
        ("IN-SAMPLE (2022-2024 Fit)", "2022-01-01", "2025-01-01", True),
        ("PRE-2025 WALK-FORWARD DISCOVERY (2023-2024)", "2023-01-01", "2025-01-01", False),
        ("FULL BLIND WALK-FORWARD OOS (2023-2026)", "2023-01-01", None, False),
        ("BLIND 2025-2026 OOS (Jan 2025 - Oct 2026)", "2025-01-01", None, False),
        ("BLIND 1-YEAR OOS (Oct 2025 - Oct 2026)", "2025-10-16", None, False),
        ("BLIND 6-MONTH OOS (Apr 2026 - Oct 2026)", "2026-04-16", None, False),
    ]

    for p_title, s_dt, e_dt, use_is_series in periods:
        print(f"\n=========================================================================================================")
        print(f"  {p_title}")
        print(f"=========================================================================================================")
        c_arr = cur_is_plus_oos if use_is_series else cur_pure_wf
        a_arr = opt1a_is if use_is_series else opt1a_wf
        b_arr = opt1b_is if use_is_series else opt1b_wf

        sc = detailed_sim_stats(raw, c_arr, s_dt, e_dt)
        sa = detailed_sim_stats(raw, a_arr, s_dt, e_dt)
        sb = detailed_sim_stats(raw, b_arr, s_dt, e_dt)

        for label, st in [
            ("Current (M1-17 Baseline)", sc),
            ("Option 1A (M1-16 + Minimax-7 Lin)", sa),
            ("Option 1B (M1-15 + Minimax-9 GBM)", sb),
        ]:
            l_cut = ((sc["losses"] - st["losses"]) / sc["losses"] * 100.0) if (sc["losses"] > 0 and label != "Current (M1-17 Baseline)") else 0.0
            print(
                f"  {label:35s} | Trades:{st['n']:3d} (W:{st['wins']:3d} / L:{st['losses']:3d}, -{l_cut:4.1f}%L) | "
                f"WR:{st['wr']:5.1f}% | AvgWin:{st['avg_win']:+5.2f}p | AvgLoss:{st['avg_loss']:+6.2f}p | "
                f"Payoff:{st['payoff']:4.2f}x | Exp:{st['exp']:+5.2f}p/tr | PF:{st['pf']:4.2f} | Pips:{st['pips']:+7.1f}p | DD:{st['dd']:5.1f}p"
            )


if __name__ == "__main__":
    main()
