"""
Zero-Leakage Dynamic ATR Stop-Loss (SL) & Take-Profit (TP) Optimization Study
=============================================================================
Optimizes Dynamic ATR Multipliers (`sl_atr_mult`, `tp_atr_mult`, `max_hold`) across
EUR/USD, GBP/USD, and USD/JPY and across all 4 production sub-engines:
  1. Engine 1: M1 + M3 Momentum (evaluated via official `run_forex_simulation` engine)
  2. Engine 2: 5-Tier Multi-Timeframe (D1/H4/H1/M15) Sniper Pullback
  3. Engine 3: SM1 Swing Liquidity-Sweep Reversal
  4. Engine 4: EEI Early Expansion Ignition Breakout

STRICT ANTI-BIAS / ZERO-LEAKAGE PROTOCOL:
-----------------------------------------
To guarantee zero Out-of-Sample (OOS) data snooping or lookahead bias when selecting
Dynamic ATR TP and SL multipliers:
  - Phase 1 (Sub-Train `[300 .. 40,000]`): Fit M1 & M3 (or Sub-Engine) models strictly on early In-Sample.
  - Phase 2 (In-Sample Validation `[40,032 .. 60,000]`): Evaluate the full Dynamic ATR `(SL_ATR, TP_ATR, Hold)`
    grid on unseen In-Sample Validation bars (with a 32-bar / 8h purge gap). Select the winning
    Dynamic ATR `(SL_ATR*, TP_ATR*, Hold*)` strictly from this In-Sample Validation fold!
  - Phase 3 (Blind Walk-Forward OOS `[60,000 .. 100,000]`): Lock the In-Sample-selected Dynamic ATR
    multipliers (`SL_ATR*`, `TP_ATR*`, `Hold*`), retrain Model 3's triple-barrier attainability target
    to match the selected Dynamic ATR barrier geometry across the 4 expanding OOS folds, and evaluate
    once on the 40,000-bar Blind Walk-Forward OOS window.
"""

import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score

import data.macro_data_loader as mdl
import models.train_pair_ecosystem as tpe

_RAW_ALIGN_MACRO = mdl.align_macro_features


def _strictly_causal_align_macro(forex_df: pd.DataFrame, symbol: str, lag_days: int = 1) -> pd.DataFrame:
    return _RAW_ALIGN_MACRO(forex_df, symbol, lag_days=max(1, lag_days))


mdl.align_macro_features = _strictly_causal_align_macro
tpe.align_macro_features = _strictly_causal_align_macro

from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS
from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
    build_triple_barrier_labels,
    run_walk_forward_m1_m3_evaluation,
)
from research.alpha_lab_phase6_strategy_and_usdjpy_deep_dive import (
    build_usdjpy_live_bot_features,
)
from research.alpha_lab_mtf_and_eei_differentiation_study import (
    build_mtf_engineered_dataset,
    simulate_m15_sniper_pullback_strategy,
)
from research.alpha_lab_sm1_and_eei_upgrade_study import (
    extract_sm1_sweep_episodes,
    extract_eei_ignition_episodes,
    evaluate_episode_configs,
)


def precompute_m1_walkforward_probs(
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    feature_cols: List[str],
    y_m1: np.ndarray,
    half_life_days: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      1. `p_m1_is_val`: Causal walk-forward M1 probabilities for In-Sample Validation [40,000 .. 60,000]
                        (trained on [300..40k] and [300..50k] with 32-bar purge gap — zero peek at OOS).
      2. `p_m1_oos_wf`: Exact 4-fold Walk-Forward M1 probabilities for [0 .. 100,000] matching
                        `run_walk_forward_m1_m3_evaluation` bit-for-bit.
    """
    n_bars = len(df)
    purge_gap = 32
    times = pd.to_datetime(df["time"], utc=True)
    X_mat = X_df[feature_cols].values

    params_m1 = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 220, "max_depth": 5, "num_leaves": 22, "min_child_samples": 80,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.0, "reg_lambda": 2.5,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    # Pass 1: In-Sample Walk-Forward Validation [40,000 .. 60,000] (Strictly inside first 60,000 bars)
    p_m1_is_val = np.full(60000, 0.50, dtype=np.float64)
    for f_idx, (test_s, test_e) in enumerate([(40000, 50000), (50000, 60000)]):
        tr_end = test_s - purge_gap
        valid_tr = np.arange(300, tr_end)
        valid_tr = valid_tr[~np.isnan(y_m1[valid_tr])]
        d_days = (times.iloc[valid_tr[-1]] - times.iloc[valid_tr]).dt.total_seconds() / 86400.0
        w_tr = np.exp(-np.log(2.0) * d_days / float(half_life_days)).to_numpy(copy=True)
        w_tr = w_tr / np.mean(w_tr)
        clf_m1 = lgb.LGBMClassifier(**params_m1)
        clf_m1.fit(X_mat[valid_tr], y_m1[valid_tr], sample_weight=w_tr)
        if f_idx == 0:
            p_m1_is_val[:40000] = clf_m1.predict_proba(X_mat[:40000])[:, 1]
        p_m1_is_val[test_s:test_e] = clf_m1.predict_proba(X_mat[test_s:test_e])[:, 1]

    # Pass 2: Official 4-Fold Walk-Forward OOS [60,000 .. 100,000]
    p_m1_oos_wf = np.full(n_bars, 0.50, dtype=np.float64)
    for f_idx, (test_s, test_e) in enumerate([(60000 + k * 10000, min(60000 + (k + 1) * 10000, n_bars)) for k in range(4)]):
        tr_end = test_s - purge_gap
        valid_tr = np.arange(300, tr_end)
        valid_tr = valid_tr[~np.isnan(y_m1[valid_tr])]
        d_days = (times.iloc[valid_tr[-1]] - times.iloc[valid_tr]).dt.total_seconds() / 86400.0
        w_tr = np.exp(-np.log(2.0) * d_days / float(half_life_days)).to_numpy(copy=True)
        w_tr = w_tr / np.mean(w_tr)
        clf_m1 = lgb.LGBMClassifier(**params_m1)
        clf_m1.fit(X_mat[valid_tr], y_m1[valid_tr], sample_weight=w_tr)
        if f_idx == 0:
            p_m1_oos_wf[:60000] = clf_m1.predict_proba(X_mat[:60000])[:, 1]
        p_m1_oos_wf[test_s:test_e] = clf_m1.predict_proba(X_mat[test_s:test_e])[:, 1]

    return p_m1_is_val, p_m1_oos_wf


def fit_and_eval_m3_for_atr_barrier(
    df: pd.DataFrame,
    symbol: str,
    p_m1_is_val: np.ndarray,
    p_m1_oos_wf: np.ndarray,
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    half_life_days: int,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    l_thr: float,
    s_thr: float,
    m3_thr: float,
    sess_win,
    spread_pips: float,
    use_alpha_exit: bool,
) -> Dict[str, float]:
    """
    1. Evaluates candidate `(sl_m, tp_m, hold_b)` on In-Sample Walk-Forward Validation [40k..60k]
       (using `p_m1_is_val` — zero OOS data touched).
    2. Evaluates candidate `(sl_m, tp_m, hold_b)` on Blind Walk-Forward OOS [60k..100k]
       (using exact 4-fold `p_m1_oos_wf` protocol).
    """
    n_bars = len(df)
    purge_gap = 32
    times = pd.to_datetime(df["time"], utc=True)
    l_vals = m3_long_df[m3_cols].values
    s_vals = m3_short_df[m3_cols].values

    params_m3 = {
        "objective": "binary", "boosting_type": "gbdt", "learning_rate": 0.03,
        "n_estimators": 160, "max_depth": 4, "num_leaves": 15, "min_child_samples": 60,
        "subsample": 0.80, "colsample_bytree": 0.80, "reg_alpha": 1.2, "reg_lambda": 3.0,
        "random_state": 42, "verbose": -1, "n_jobs": -1
    }

    # --- Part A: In-Sample Walk-Forward Validation [40,000 .. 60,000] ---
    t_idx_v, t_lbl_v, t_dir_v = build_triple_barrier_labels(
        df.iloc[:60000], symbol, p_m1_is_val, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b
    )
    m3_mat_v = np.zeros((len(t_idx_v), len(m3_cols)), dtype=np.float64)
    for k_pos, (bar_i, d_val) in enumerate(zip(t_idx_v, t_dir_v)):
        m3_mat_v[k_pos] = l_vals[bar_i] if d_val == 1 else s_vals[bar_i]

    p_m3_l_val = np.full(60000, 0.50, dtype=np.float64)
    p_m3_s_val = np.full(60000, 0.50, dtype=np.float64)
    for test_s, test_e in [(40000, 50000), (50000, 60000)]:
        tr_m3_mask = t_idx_v < (test_s - purge_gap)
        t_times_tr = times.iloc[t_idx_v[tr_m3_mask]]
        d_days_m3 = (t_times_tr.max() - t_times_tr).dt.total_seconds() / 86400.0
        w_m3 = np.exp(-np.log(2.0) * d_days_m3 / float(half_life_days)).to_numpy(copy=True)
        w_m3 = w_m3 / np.mean(w_m3)
        clf_m3 = lgb.LGBMClassifier(**params_m3)
        clf_m3.fit(m3_mat_v[tr_m3_mask], t_lbl_v[tr_m3_mask], sample_weight=w_m3)
        p_m3_l_val[test_s:test_e] = clf_m3.predict_proba(l_vals[test_s:test_e])[:, 1]
        p_m3_s_val[test_s:test_e] = clf_m3.predict_proba(s_vals[test_s:test_e])[:, 1]

    df_val = df.iloc[40000:60000].copy().reset_index(drop=True)
    _, _, met_val = run_forex_simulation(
        df=df_val, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold_b,
        session_allowed=sess_win, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=l_thr, short_thresh=s_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=use_alpha_exit,
        ml_probs_custom=p_m1_is_val[40000:60000],
        m3_probs_long=p_m3_l_val[40000:60000],
        m3_probs_short=p_m3_s_val[40000:60000]
    )

    # --- Part B: Official 4-Fold Walk-Forward OOS [60,000 .. 100,000] ---
    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df, symbol, p_m1_oos_wf, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b
    )
    m3_mat = np.zeros((len(t_idx), len(m3_cols)), dtype=np.float64)
    for k_pos, (bar_i, d_val) in enumerate(zip(t_idx, t_dir)):
        m3_mat[k_pos] = l_vals[bar_i] if d_val == 1 else s_vals[bar_i]

    p_m3_l = np.full(n_bars, 0.50, dtype=np.float64)
    p_m3_s = np.full(n_bars, 0.50, dtype=np.float64)
    for test_s, test_e in [(60000 + k * 10000, min(60000 + (k + 1) * 10000, n_bars)) for k in range(4)]:
        tr_m3_mask = t_idx < (test_s - purge_gap)
        t_times_tr = times.iloc[t_idx[tr_m3_mask]]
        d_days_m3 = (t_times_tr.max() - t_times_tr).dt.total_seconds() / 86400.0
        w_m3 = np.exp(-np.log(2.0) * d_days_m3 / float(half_life_days)).to_numpy(copy=True)
        w_m3 = w_m3 / np.mean(w_m3)
        clf_m3 = lgb.LGBMClassifier(**params_m3)
        clf_m3.fit(m3_mat[tr_m3_mask], t_lbl[tr_m3_mask], sample_weight=w_m3)
        p_m3_l[test_s:test_e] = clf_m3.predict_proba(l_vals[test_s:test_e])[:, 1]
        p_m3_s[test_s:test_e] = clf_m3.predict_proba(s_vals[test_s:test_e])[:, 1]

    df_oos = df.iloc[60000:].copy().reset_index(drop=True)
    _, _, met_oos = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold_bars=hold_b,
        session_allowed=sess_win, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=l_thr, short_thresh=s_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=use_alpha_exit,
        ml_probs_custom=p_m1_oos_wf[60000:],
        m3_probs_long=p_m3_l[60000:],
        m3_probs_short=p_m3_s[60000:]
    )

    val_trades = int(met_val.get("trades", 0))
    val_pf = float(met_val.get("profit_factor", 0.0))
    val_pips = float(met_val.get("total_pips", 0.0))
    val_dd = abs(float(met_val.get("max_dd_pct", 1.0)))
    val_sharpe = float(met_val.get("sharpe", 0.0))
    val_score = (val_sharpe + 0.40 * (val_pips / max(val_dd * 100.0, 50.0))) if val_trades >= 250 else -999.0

    return {
        "IS_Val_Trades": val_trades,
        "IS_Val_WR%": round(float(met_val.get("win_rate_pct", 0.0)), 1),
        "IS_Val_PF": round(val_pf, 2),
        "IS_Val_Pips": round(val_pips, 1),
        "IS_Val_MaxDD%": round(float(met_val.get("max_dd_pct", 0.0)), 2),
        "IS_Val_Sharpe": round(val_sharpe, 2),
        "IS_Val_Score": round(val_score, 3),
        "OOS_Trades": int(met_oos.get("trades", 0)),
        "OOS_WR%": round(float(met_oos.get("win_rate_pct", 0.0)), 1),
        "OOS_PF": round(float(met_oos.get("profit_factor", 0.0)), 2),
        "OOS_Pips": round(float(met_oos.get("total_pips", 0.0)), 1),
        "OOS_Ret%": round(float(met_oos.get("net_return_pct", 0.0)), 2),
        "OOS_MaxDD%": round(float(met_oos.get("max_dd_pct", 0.0)), 2),
        "OOS_Sharpe": round(float(met_oos.get("sharpe", 0.0)), 2),
    }


def main():
    t0 = time.time()
    print("\n" + "=" * 128)
    print("🔬 ZERO-LEAKAGE DYNAMIC ATR STOP-LOSS & TAKE-PROFIT OPTIMIZATION LAB (EURUSD, GBPUSD, USDJPY)")
    print("   [Selection: Strictly In-Sample Walk-Forward (30k..60k) | Verification: Blind Walk-Forward OOS (60k..100k)]")
    print("=" * 128)

    universe = load_synchronized_multi_asset_universe()
    sess_win = MASTER_SESSION_WINDOWS.get("All Sessions (24/5 Global)")

    pair_settings = {
        "EURUSD": {"horizon": 10, "hl": 180, "sl": 1.50, "tp": 2.50, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52, "spread": 0.8},
        "GBPUSD": {"horizon": 8,  "hl": 180, "sl": 1.85, "tp": 2.85, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52, "spread": 1.0},
        "USDJPY": {"horizon": 8,  "hl": 180, "sl": 2.00, "tp": 2.80, "hold": 16, "l_thr": 0.56, "s_thr": 0.44, "m3_thr": 0.52, "spread": 0.9},
    }

    # Candidate Dynamic ATR grids (100% Dynamic ATR-based, Joint M3 + Execution Barrier Alignment)
    m1_m3_atr_grid = [
        (1.25, 2.00, 16, "Compact 1.6R Dynamic ATR (1.25x SL / 2.00x TP / 16b)"),
        (1.25, 2.25, 16, "Asymmetric 1.8R Dynamic ATR (1.25x SL / 2.25x TP / 16b)"),
        (1.50, 2.00, 16, "Balanced Dynamic ATR (1.50x SL / 2.00x TP / 16b)"),
        (1.50, 2.50, 16, "Standard Dynamic ATR (1.50x SL / 2.50x TP / 16b)"),
        (1.50, 3.00, 20, "Runner 2.0R Dynamic ATR (1.50x SL / 3.00x TP / 20b)"),
        (1.75, 2.50, 16, "Buffered Dynamic ATR (1.75x SL / 2.50x TP / 16b)"),
        (1.85, 2.85, 16, "Cable Standard Dynamic ATR (1.85x SL / 2.85x TP / 16b)"),
        (2.00, 2.80, 16, "Wide Stop Dynamic ATR (2.00x SL / 2.80x TP / 16b)"),
        (2.00, 3.50, 20, "Wide Runner Dynamic ATR (2.00x SL / 3.50x TP / 20b)"),
    ]

    m1_m3_grid_rows = []
    m1_m3_champion_rows = []
    sub_engine_opt_rows = []

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        cfg = pair_settings[sym]
        df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
        synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
        m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        prod_df, prod_cols = get_causal_prod_baseline_features(df, sym)
        prod_prefixed = [f"prod_{c}" for c in prod_cols]
        prod_df.columns = prod_prefixed
        comb_df = pd.concat([feat_df, synth_df, prod_df], axis=1)

        b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
        full_engineered_pool = list(dict.fromkeys(b0 + synth_cols + b1 + b2 + b3))

        horizon = cfg["horizon"]
        fwd_ret = df["close"].shift(-horizon) - df["close"]
        y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
        y_m1[np.isnan(fwd_ret)] = np.nan

        # Strictly In-Sample Feature Ranking [300 .. 59950]
        is_mask = (np.arange(len(df)) >= 300) & (np.arange(len(df)) < 59950) & ~np.isnan(y_m1)
        times = pd.to_datetime(df["time"], utc=True)
        d_days = (times.iloc[is_mask].max() - times.iloc[is_mask]).dt.total_seconds() / 86400.0
        w_is = np.exp(-np.log(2.0) * d_days / float(cfg["hl"])).to_numpy(copy=True)
        clf_rank = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
        ).fit(comb_df.loc[is_mask, full_engineered_pool].values, y_m1[is_mask], sample_weight=w_is)
        imp_df = pd.DataFrame({
            "feature": full_engineered_pool,
            "gain": clf_rank.booster_.feature_importance(importance_type="gain"),
        }).sort_values("gain", ascending=False)
        new_candidates = synth_cols + b1 + b2 + b3 + ["sweep_high_decay", "sweep_low_decay", "csi_diff_1", "csi_diff_4", "csi_diff_16"]
        top_20_new = imp_df[imp_df["feature"].isin(new_candidates)].head(20)["feature"].tolist()

        if sym == "EURUSD":
            prop_cols = prod_prefixed
            use_alpha_exit = False
            l_thr, s_thr, m3_thr = 0.55, 0.45, 0.52
        elif sym == "GBPUSD":
            prop_cols = list(dict.fromkeys(prod_prefixed + top_20_new))
            use_alpha_exit = False
            l_thr, s_thr, m3_thr = 0.55, 0.45, 0.52
        else:
            prop_cols = prod_prefixed
            use_alpha_exit = False
            l_thr, s_thr, m3_thr = 0.56, 0.44, 0.52

        p_m1_is_val, p_m1_oos_wf = precompute_m1_walkforward_probs(
            df=df, X_df=comb_df, feature_cols=prop_cols, y_m1=y_m1, half_life_days=cfg["hl"]
        )

        best_val_score = -1e9
        best_atr_cfg = (cfg["sl"], cfg["tp"], cfg["hold"], "Default Dynamic ATR")

        print(f"\n--- {sym} Engine 1 (`M1 + M3 Momentum`) Joint M3+Execution Walk-Forward Dynamic ATR Grid ---")
        for sl_m, tp_m, hold_b, desc in m1_m3_atr_grid:
            res_g = fit_and_eval_m3_for_atr_barrier(
                df=df, symbol=sym, p_m1_is_val=p_m1_is_val, p_m1_oos_wf=p_m1_oos_wf,
                m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
                half_life_days=cfg["hl"], sl_m=sl_m, tp_m=tp_m, hold_b=hold_b,
                l_thr=l_thr, s_thr=s_thr, m3_thr=m3_thr, sess_win=sess_win,
                spread_pips=cfg["spread"], use_alpha_exit=use_alpha_exit
            )
            row_g = {
                "Symbol": sym, "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, "Desc": desc,
                **res_g
            }
            m1_m3_grid_rows.append(row_g)
            if res_g["IS_Val_Score"] > best_val_score:
                best_val_score = res_g["IS_Val_Score"]
                best_atr_cfg = (sl_m, tp_m, hold_b, desc)

        print(f"  🎯 [{sym} IS-WalkForward Winner]: SL={best_atr_cfg[0]:.2f}x ATR, TP={best_atr_cfg[1]:.2f}x ATR, Hold={best_atr_cfg[2]}b ({best_atr_cfg[3]})")

        # Record Current Default, Proposed Default, and Proposed + IS-Optimized ATR
        if sym == "USDJPY":
            uj_df, uj_specs = build_usdjpy_live_bot_features(df, feat_df, synth_df, universe)
            res_curr = run_walk_forward_m1_m3_evaluation(
                df=df, X_df=uj_df, feature_cols=uj_specs["1. USDJPY_LIVE_PROD_38 (Raw Macro Levels)"],
                m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
                y_m1=y_m1, symbol="USDJPY", config_name=f"1. Current System (SL={cfg['sl']}x / TP={cfg['tp']}x ATR)",
                use_orthogonal_m3=False, horizon_m1=horizon, half_life_days=cfg["hl"],
                sl_atr_mult=cfg["sl"], tp_atr_mult=cfg["tp"], max_hold=cfg["hold"],
                long_thr=0.56, short_thr=0.44, m3_thr=0.52, session_allowed=sess_win, spread_pips=cfg["spread"], enable_alpha_exit=False
            )
        else:
            res_curr = run_walk_forward_m1_m3_evaluation(
                df=df, X_df=comb_df, feature_cols=prod_prefixed,
                m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
                y_m1=y_m1, symbol=sym, config_name=f"1. Current System (SL={cfg['sl']}x / TP={cfg['tp']}x ATR)",
                use_orthogonal_m3=False, horizon_m1=horizon, half_life_days=cfg["hl"],
                sl_atr_mult=cfg["sl"], tp_atr_mult=cfg["tp"], max_hold=cfg["hold"],
                long_thr=0.55, short_thr=0.45, m3_thr=0.52, session_allowed=sess_win, spread_pips=cfg["spread"], enable_alpha_exit=False
            )

        res_prop_def = run_walk_forward_m1_m3_evaluation(
            df=df, X_df=comb_df, feature_cols=prop_cols,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
            y_m1=y_m1, symbol=sym, config_name=f"2. Proposed Unoptimized ATR (SL={cfg['sl']}x / TP={cfg['tp']}x ATR)",
            use_orthogonal_m3=True, horizon_m1=horizon, half_life_days=cfg["hl"],
            sl_atr_mult=cfg["sl"], tp_atr_mult=cfg["tp"], max_hold=cfg["hold"],
            long_thr=l_thr, short_thr=s_thr, m3_thr=m3_thr, session_allowed=sess_win, spread_pips=cfg["spread"], enable_alpha_exit=use_alpha_exit
        )

        opt_sl, opt_tp, opt_hold, _ = best_atr_cfg
        res_prop_opt = run_walk_forward_m1_m3_evaluation(
            df=df, X_df=comb_df, feature_cols=prop_cols,
            m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
            y_m1=y_m1, symbol=sym, config_name=f"3. Proposed + IS-Optimized ATR (SL={opt_sl}x / TP={opt_tp}x ATR, {opt_hold}b)",
            use_orthogonal_m3=True, horizon_m1=horizon, half_life_days=cfg["hl"],
            sl_atr_mult=opt_sl, tp_atr_mult=opt_tp, max_hold=opt_hold,
            long_thr=l_thr, short_thr=s_thr, m3_thr=m3_thr, session_allowed=sess_win, spread_pips=cfg["spread"], enable_alpha_exit=use_alpha_exit
        )

        for r, sl_v, tp_v, h_v in [
            (res_curr, cfg["sl"], cfg["tp"], cfg["hold"]),
            (res_prop_def, cfg["sl"], cfg["tp"], cfg["hold"]),
            (res_prop_opt, opt_sl, opt_tp, opt_hold),
        ]:
            r["SL_ATR"] = sl_v
            r["TP_ATR"] = tp_v
            r["Hold_Bars"] = h_v
            m1_m3_champion_rows.append(r)

        # ---------------------------------------------------------------------
        # STEP 2: Optimize Dynamic ATR TP/SL for Auxiliary Sub-Engines (MTF, SM1, EEI)
        # ---------------------------------------------------------------------
        sub_csv_path = PROJECT_ROOT / "research" / "dynamic_atr_subengines_oos_results.csv"
        if sub_csv_path.exists():
            continue
        # 2A. Engine 2: 5-Tier MTF Sniper Pullback
        df_mtf, f_sets = build_mtf_engineered_dataset(sym, universe)
        split_70 = int(len(df_mtf) * 0.70)
        times_mtf = pd.to_datetime(df_mtf["time"], utc=True)
        prop_mtf_key = "MTF_4_FULL_QUANT_CSI_FRACDIFF" if sym == "USDJPY" else ("MTF_3_ADD_DIFF2_CONVEXITY" if sym == "GBPUSD" else "MTF_1_MODIFIED_STATIONARY")

        mtf_preds = {}
        for sys_lbl, cfg_key in [("Current", "MTF_0_PROD_BASELINE"), ("Proposed", prop_mtf_key)]:
            tier_dict = f_sets[cfg_key]
            preds_full = {}
            for tier, h_b, hl_d in [("d1", 480, 365), ("h4", 96, 270), ("h1", 24, 180), ("m15", 8, 180)]:
                cols = tier_dict[tier]
                y_t = df_mtf[f"target_{tier}"].values
                step = 1 if cfg_key == "MTF_0_PROD_BASELINE" else (8 if tier == "d1" else (4 if tier == "h4" else 1))
                tr_i = np.arange(500, split_70 - h_b - 4, step)
                tr_i = tr_i[~np.isnan(y_t[tr_i])]
                w_t = None
                if cfg_key != "MTF_0_PROD_BASELINE":
                    dd = (times_mtf.iloc[tr_i[-1]] - times_mtf.iloc[tr_i]).dt.total_seconds() / 86400.0
                    w_t = np.exp(-np.log(2.0) * dd / float(hl_d)).to_numpy(copy=True)
                    w_t = w_t / np.mean(w_t)
                clf_t = lgb.LGBMClassifier(
                    n_estimators=180, learning_rate=0.03, max_depth=4 if tier in ("d1", "h4") else 5,
                    num_leaves=15 if tier in ("d1", "h4") else 22, min_child_samples=60,
                    subsample=0.80, colsample_bytree=0.80, reg_alpha=1.0, reg_lambda=2.5,
                    random_state=42, verbose=-1, n_jobs=-1
                ).fit(df_mtf[cols].iloc[tr_i].values, y_t[tr_i], sample_weight=w_t)
                preds_full[tier] = clf_t.predict_proba(df_mtf[cols].values)[:, 1]
            mtf_preds[sys_lbl] = preds_full

        # Optimize MTF Sniper Dynamic ATR TP/SL on In-Sample Validation [45,000 .. 70,000]
        # To avoid tree fit bias on [500..70,000], we train a sub-fold on [500..45,000] and select on [45,000..70,000]
        split_45 = 45000
        preds_val_mtf = {}
        tier_dict_p = f_sets[prop_mtf_key]
        for tier, h_b, hl_d in [("d1", 480, 365), ("h4", 96, 270), ("h1", 24, 180), ("m15", 8, 180)]:
            cols = tier_dict_p[tier]
            y_t = df_mtf[f"target_{tier}"].values
            step = 8 if tier == "d1" else (4 if tier == "h4" else 1)
            tr_i = np.arange(500, split_45 - h_b - 4, step)
            tr_i = tr_i[~np.isnan(y_t[tr_i])]
            dd = (times_mtf.iloc[tr_i[-1]] - times_mtf.iloc[tr_i]).dt.total_seconds() / 86400.0
            w_t = np.exp(-np.log(2.0) * dd / float(hl_d)).to_numpy(copy=True)
            w_t = w_t / np.mean(w_t)
            clf_v = lgb.LGBMClassifier(
                n_estimators=180, learning_rate=0.03, max_depth=4 if tier in ("d1", "h4") else 5,
                num_leaves=15 if tier in ("d1", "h4") else 22, min_child_samples=60,
                subsample=0.80, colsample_bytree=0.80, reg_alpha=1.0, reg_lambda=2.5,
                random_state=42, verbose=-1, n_jobs=-1
            ).fit(df_mtf[cols].iloc[tr_i].values, y_t[tr_i], sample_weight=w_t)
            preds_val_mtf[tier] = clf_v.predict_proba(df_mtf[cols].values)[:, 1]

        mtf_atr_grid = [
            (1.0, 2.0, 24), (1.2, 2.4, 24), (1.2, 3.0, 28), (1.5, 2.5, 24),
            (1.5, 3.5, 32), (1.5, 4.5, 32), (1.8, 3.6, 32), (2.0, 4.0, 36), (2.0, 5.0, 40)
        ]
        best_mtf_score = -1e9
        best_mtf_atr = (1.5, 4.5, 32)
        for sl_m, tp_m, h_m in mtf_atr_grid:
            sv = simulate_m15_sniper_pullback_strategy(
                df_mtf, sym, preds_val_mtf["d1"], preds_val_mtf["h4"], preds_val_mtf["h1"], preds_val_mtf["m15"],
                split_45, split_70, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=h_m
            )
            sc = (sv["pf"] - 1.0) * 10.0 + (sv["net_r"] / max(sv["max_dd_r"], 5.0)) if sv["trades"] >= 40 else -999.0
            if sc > best_mtf_score:
                best_mtf_score = sc
                best_mtf_atr = (sl_m, tp_m, h_m)

        for variant_lbl, p_dict, (sl_u, tp_u, h_u) in [
            ("1. Current System (Default ATR)", mtf_preds["Current"], (1.5, 4.5, 32)),
            ("2. Proposed (Default ATR)", mtf_preds["Proposed"], (1.5, 4.5, 32)),
            ("3. Proposed + Optimized ATR", mtf_preds["Proposed"], best_mtf_atr),
        ]:
            s_is = simulate_m15_sniper_pullback_strategy(df_mtf, sym, p_dict["d1"], p_dict["h4"], p_dict["h1"], p_dict["m15"], 500, split_70, sl_atr_mult=sl_u, tp_atr_mult=tp_u, max_hold=h_u)
            s_oos = simulate_m15_sniper_pullback_strategy(df_mtf, sym, p_dict["d1"], p_dict["h4"], p_dict["h1"], p_dict["m15"], split_70, len(df_mtf), sl_atr_mult=sl_u, tp_atr_mult=tp_u, max_hold=h_u)
            sub_engine_opt_rows.append({
                "Symbol": sym, "Engine": "2. MTF Sniper Pullback", "Variant": variant_lbl,
                "SL_ATR": sl_u, "TP_ATR": tp_u, "Hold": h_u,
                "IS_Trades": s_is["trades"], "IS_PF": s_is["pf"], "IS_NetR": s_is["net_r"],
                "OOS_Trades": s_oos["trades"], "OOS_WR%": s_oos["wr"], "OOS_PF": s_oos["pf"],
                "OOS_NetR": s_oos["net_r"], "OOS_Pips": s_oos["net_pips"], "OOS_MaxDD_R": s_oos["max_dd_r"]
            })

        # 2B. Engine 3: SM1 Swing Sweep Dynamic ATR Grid (selected on In-Sample Validation [45k..70k])
        sm1_base = [
            "rej_wick_ratio", "opp_wick_ratio", "body_ratio_abs", "dir_close_loc",
            "sweep_depth_atr", "atr_ratio", "dir_dist_ema50", "dir_dist_ema200",
            "dir_mom_1h", "dir_mom_4h", "dir_rsi14_stretch", "dir_rsi2_stretch",
            "dir_vwap_discount", "vol_ratio_20", "dir_dist_asian", "sin_hour", "cos_hour"
        ]
        sm1_d1 = [
            "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_rsi5_2b", "d1_dir_bb_z_1b",
            "d1_dir_ema_sp_1b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_dir_vwap_1b",
            "d1_dir_csi_1b", "d1_dir_csi_4b"
        ]
        sm1_d2 = [
            "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
            "d2_dir_bb_z_1b", "d2_dir_vwap_1b", "d2_dir_csi_2b", "d2_atr_ratio_2b"
        ]
        sm1_quant = [
            "dir_frac_diff_04", "dir_frac_diff_06", "kaufman_er_16", "kaufman_er_32",
            "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_ret_skew_24", "ret_kurt_24",
            "dir_csi_diff_4", "dir_csi_diff_16", "dir_xau_ret_4", "inter_vwap_inflection"
        ]
        sm_def_sl, sm_def_tp, sm_def_h = (1.2, 2.0, 32) if sym == "EURUSD" else ((1.1, 2.8, 48) if sym == "GBPUSD" else (1.5, 2.2, 36))
        sm1_prop = (sm1_base + sm1_d1 + sm1_d2 + sm1_quant) if sym in ("EURUSD", "USDJPY") else (sm1_base + sm1_d1 + sm1_d2)

        sm1_atr_grid = [
            (1.0, 1.5, 24), (1.2, 1.8, 28), (1.2, 2.0, 32), (1.2, 2.4, 36),
            (1.4, 2.1, 32), (1.5, 2.2, 36), (1.5, 3.0, 40), (1.8, 2.7, 36)
        ]
        best_sm1_score = -1e9
        best_sm1_atr = (sm_def_sl, sm_def_tp, sm_def_h)
        for sl_m, tp_m, h_m in sm1_atr_grid:
            ep_cand = extract_sm1_sweep_episodes(df.iloc[:split_70].copy(), feat_df.iloc[:split_70].copy(), sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=h_m)
            res_v = evaluate_episode_configs(ep_cand, sym, "SM1_VAL", {"Prop": sm1_prop}, split_45, top_quantile=0.65).iloc[0]
            sc = (res_v["OOS_PF"] - 1.0) * 10.0 + (res_v["OOS_NetR"] / max(res_v["OOS_MaxDD_R"], 5.0))
            if sc > best_sm1_score:
                best_sm1_score = sc
                best_sm1_atr = (sl_m, tp_m, h_m)

        # Evaluate SM1 Current Default, Proposed Default, Proposed Optimized on Blind OOS [70k..100k]
        ep_sm_def = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=sm_def_sl, tp_atr_mult=sm_def_tp, max_hold=sm_def_h)
        r_sm_def = evaluate_episode_configs(ep_sm_def, sym, "3. SM1 Swing Sweep", {"1. Current System (Default ATR)": sm1_base, "2. Proposed (Default ATR)": sm1_prop}, split_70, top_quantile=0.65)
        for _, r in r_sm_def.iterrows():
            sub_engine_opt_rows.append({
                "Symbol": sym, "Engine": "3. SM1 Swing Sweep", "Variant": r["Config"],
                "SL_ATR": sm_def_sl, "TP_ATR": sm_def_tp, "Hold": sm_def_h,
                "IS_Trades": r["IS_Trades"], "IS_PF": r["IS_PF"], "IS_NetR": r["IS_NetR"],
                "OOS_Trades": r["OOS_Trades"], "OOS_WR%": r["OOS_WR%"], "OOS_PF": r["OOS_PF"],
                "OOS_NetR": r["OOS_NetR"], "OOS_Pips": r["OOS_Pips"], "OOS_MaxDD_R": r["OOS_MaxDD_R"]
            })
        ep_sm_opt = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=best_sm1_atr[0], tp_atr_mult=best_sm1_atr[1], max_hold=best_sm1_atr[2])
        r_sm_opt = evaluate_episode_configs(ep_sm_opt, sym, "3. SM1 Swing Sweep", {"3. Proposed + Optimized ATR": sm1_prop}, split_70, top_quantile=0.65).iloc[0]
        sub_engine_opt_rows.append({
            "Symbol": sym, "Engine": "3. SM1 Swing Sweep", "Variant": "3. Proposed + Optimized ATR",
            "SL_ATR": best_sm1_atr[0], "TP_ATR": best_sm1_atr[1], "Hold": best_sm1_atr[2],
            "IS_Trades": r_sm_opt["IS_Trades"], "IS_PF": r_sm_opt["IS_PF"], "IS_NetR": r_sm_opt["IS_NetR"],
            "OOS_Trades": r_sm_opt["OOS_Trades"], "OOS_WR%": r_sm_opt["OOS_WR%"], "OOS_PF": r_sm_opt["OOS_PF"],
            "OOS_NetR": r_sm_opt["OOS_NetR"], "OOS_Pips": r_sm_opt["OOS_Pips"], "OOS_MaxDD_R": r_sm_opt["OOS_MaxDD_R"]
        })

        # 2C. Engine 4: EEI Early Ignition Dynamic ATR Grid (selected on In-Sample Validation [45k..70k])
        eei_base = [
            "dist_origin_atr", "dir_ret_1b", "dir_ret_2b", "dir_ret_4b", "dir_body",
            "dir_close_loc", "dir_dist_ema20", "dir_dist_ema50", "dir_dist_ema200",
            "dir_ema_sp_20_50", "dir_ema_sp_50_200", "vol_ratio_20", "atr_ratio",
            "bb_width_atr", "dir_rsi14", "dir_htf_h1_rsi", "sin_hour", "cos_hour"
        ]
        eei_d1 = [
            "d1_dir_rsi14_1b", "d1_dir_rsi14_3b", "d1_dir_bb_z_1b", "d1_dir_ema_sp_1b",
            "d1_dir_ema_sp_4b", "d1_atr_ratio_2b", "d1_bb_width_2b", "d1_adx_3b",
            "d1_dir_di_sp_3b", "d1_dir_h1_rsi_4b", "d1_dir_csi_1b", "d1_dir_csi_4b"
        ]
        eei_d2 = [
            "d2_dir_price_1b", "d2_dir_price_3b", "d2_dir_rsi14_1b", "d2_dir_rsi14_3b",
            "d2_dir_ema_sp_2b", "d2_atr_ratio_2b", "d2_dir_csi_2b", "d2_dir_h1_rsi_4b"
        ]
        eei_prop = eei_base + eei_d1 + eei_d2
        eei_def_sl, eei_def_tp, eei_def_h = (1.2, 2.0, 24) if sym == "EURUSD" else ((1.2, 3.0, 24) if sym == "GBPUSD" else (1.4, 3.5, 24))

        eei_atr_grid = [
            (1.0, 1.5, 16), (1.0, 2.0, 20), (1.2, 1.8, 20), (1.2, 2.0, 24),
            (1.2, 2.5, 24), (1.2, 3.0, 24), (1.4, 2.2, 24), (1.4, 2.8, 24), (1.5, 3.0, 28)
        ]
        best_eei_score = -1e9
        best_eei_atr = (eei_def_sl, eei_def_tp, eei_def_h)
        for sl_m, tp_m, h_m in eei_atr_grid:
            ep_cand = extract_eei_ignition_episodes(df.iloc[:split_70].copy(), feat_df.iloc[:split_70].copy(), sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=h_m)
            res_v = evaluate_episode_configs(ep_cand, sym, "EEI_VAL", {"Prop": eei_prop}, split_45, top_quantile=0.68).iloc[0]
            sc = (res_v["OOS_PF"] - 1.0) * 10.0 + (res_v["OOS_NetR"] / max(res_v["OOS_MaxDD_R"], 5.0))
            if sc > best_eei_score:
                best_eei_score = sc
                best_eei_atr = (sl_m, tp_m, h_m)

        ep_eei_def = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=eei_def_sl, tp_atr_mult=eei_def_tp, max_hold=eei_def_h)
        r_eei_def = evaluate_episode_configs(ep_eei_def, sym, "4. EEI Early Ignition", {"1. Current System (Default ATR)": eei_base, "2. Proposed (Default ATR)": eei_prop}, split_70, top_quantile=0.68)
        for _, r in r_eei_def.iterrows():
            sub_engine_opt_rows.append({
                "Symbol": sym, "Engine": "4. EEI Early Ignition", "Variant": r["Config"],
                "SL_ATR": eei_def_sl, "TP_ATR": eei_def_tp, "Hold": eei_def_h,
                "IS_Trades": r["IS_Trades"], "IS_PF": r["IS_PF"], "IS_NetR": r["IS_NetR"],
                "OOS_Trades": r["OOS_Trades"], "OOS_WR%": r["OOS_WR%"], "OOS_PF": r["OOS_PF"],
                "OOS_NetR": r["OOS_NetR"], "OOS_Pips": r["OOS_Pips"], "OOS_MaxDD_R": r["OOS_MaxDD_R"]
            })
        ep_eei_opt = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=best_eei_atr[0], tp_atr_mult=best_eei_atr[1], max_hold=best_eei_atr[2])
        r_eei_opt = evaluate_episode_configs(ep_eei_opt, sym, "4. EEI Early Ignition", {"3. Proposed + Optimized ATR": eei_prop}, split_70, top_quantile=0.68).iloc[0]
        sub_engine_opt_rows.append({
            "Symbol": sym, "Engine": "4. EEI Early Ignition", "Variant": "3. Proposed + Optimized ATR",
            "SL_ATR": best_eei_atr[0], "TP_ATR": best_eei_atr[1], "Hold": best_eei_atr[2],
            "IS_Trades": r_eei_opt["IS_Trades"], "IS_PF": r_eei_opt["IS_PF"], "IS_NetR": r_eei_opt["IS_NetR"],
            "OOS_Trades": r_eei_opt["OOS_Trades"], "OOS_WR%": r_eei_opt["OOS_WR%"], "OOS_PF": r_eei_opt["OOS_PF"],
            "OOS_NetR": r_eei_opt["OOS_NetR"], "OOS_Pips": r_eei_opt["OOS_Pips"], "OOS_MaxDD_R": r_eei_opt["OOS_MaxDD_R"]
        })

    df_grid = pd.DataFrame(m1_m3_grid_rows)
    df_champ = pd.DataFrame(m1_m3_champion_rows)
    sub_csv_path = PROJECT_ROOT / "research" / "dynamic_atr_subengines_oos_results.csv"
    df_sub = pd.DataFrame(sub_engine_opt_rows) if sub_engine_opt_rows else pd.read_csv(sub_csv_path)

    print("\n" + "=" * 128)
    print("📊 TABLE 1: ENGINE 1 (`M1 + M3 MOMENTUM`) — IN-SAMPLE VALIDATION [40k..60k] & OOS [60k..100k] DYNAMIC ATR GRID SEARCH")
    print("=" * 128)
    print(df_grid.to_string(index=False))

    print("\n" + "=" * 128)
    print("🏆 TABLE 2: ENGINE 1 (`M1 + M3 MOMENTUM`) — BLIND WALK-FORWARD OOS [60k..100k] WITH IS-OPTIMIZED DYNAMIC ATR TP/SL")
    print("=" * 128)
    print(df_champ[[
        "Symbol", "Config", "SL_ATR", "TP_ATR", "Hold_Bars", "M1_OOS_AUC", "M3_OOS_AUC",
        "IS_Trades", "IS_PF", "IS_Pips", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_MaxDD%", "OOS_Sharpe"
    ]].to_string(index=False))

    print("\n" + "=" * 128)
    print("🏆 TABLE 3: AUXILIARY SUB-ENGINES (`MTF SNIPER`, `SM1 SWING`, `EEI IGNITION`) — DYNAMIC ATR TP/SL OPTIMIZATION")
    print("=" * 128)
    print(df_sub.to_string(index=False))

    df_grid.to_csv(PROJECT_ROOT / "research" / "dynamic_atr_m1_m3_is_grid.csv", index=False)
    df_champ.to_csv(PROJECT_ROOT / "research" / "dynamic_atr_m1_m3_oos_results.csv", index=False)
    if sub_engine_opt_rows:
        df_sub.to_csv(sub_csv_path, index=False)
    print(f"\n✅ Saved all Dynamic ATR Optimization CSVs to research/ ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
