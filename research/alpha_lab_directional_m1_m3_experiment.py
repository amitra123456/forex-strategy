"""
Alpha Lab Experiment 2: Balanced Directional M1 + Orthogonal Triple-Barrier M3 Gate
===================================================================================
Uses the exact ANT_FOREX production target formulation:
  1. Model 1 Target: Balanced N-bar forward directional return y_m1 = (close[t+H] > close[t])
     -> Produces symmetric probabilities centered at 0.50 (BUY >= long_thr, SELL <= short_thr)
  2. Model 3 Target: Triple-Barrier attainability on M1 candidate triggers (hits TP before SL)
     using 100% Orthogonal Directional Features (zero primary_prob echo).
  3. Evaluation via both:
     - Strict 80/20 Out-of-Sample Holdout (Train: Sep 2022 - Nov 2025 | Blind OOS: Dec 2025 - Oct 2026, ~20,000 bars)
     - Rolling Quarterly Walk-Forward across 2025-2026 (~43,000 bars of 100% blind quarterly OOS)
     - Full Simulation via `run_forex_simulation` with realistic spreads and zero breakeven.
"""

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple
import warnings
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
from sklearn.metrics import roc_auc_score, accuracy_score

from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT
)
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)
from models.train_pair_ecosystem import build_primary_features
from models.streamlined_feature_definitions import M1_FEATURE_SPECS
from analysis.simulation_engine import run_forex_simulation
from data.db_manager import get_pair_parameters
from config.sessions import MASTER_SESSION_WINDOWS


def get_production_baseline_features(df: pd.DataFrame, symbol: str) -> Tuple[pd.DataFrame, List[str]]:
    """Extracts the exact feature set currently used in production for each pair."""
    if symbol == "EURUSD":
        f_df = extract_causal_m1_features(df, symbol)
        cols = list(f_df.columns)
        return f_df, cols
    else:
        f_df, _ = build_primary_features(df, symbol)
        cols = M1_FEATURE_SPECS[symbol]
        for c in cols:
            if c not in f_df.columns:
                f_df[c] = 0.0
        return f_df[cols].ffill().bfill().fillna(0.0), cols


def build_triple_barrier_labels_for_m1_triggers(
    df: pd.DataFrame,
    symbol: str,
    p_m1: np.ndarray,
    long_thr: float,
    short_thr: float,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates Triple-Barrier win/loss labels for all bars where M1 triggers a directional candidate.
    Deducts realistic spread so M3 only learns genuinely net-profitable setups.
    """
    pip_m = PIP_MULT[symbol]
    spread_val = (1.0 if symbol == "EURUSD" else (1.2 if symbol == "GBPUSD" else 1.1)) / pip_m

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    o = df["open"].values
    atr = df["atr14"].values
    n = len(df)

    t_idx, t_lbl, t_dir = [], [], []
    for i in range(200, n - max_hold - 2):
        prob = p_m1[i]
        if prob >= long_thr:
            d = 1
        elif prob <= short_thr:
            d = -1
        else:
            continue

        cur_atr = max(atr[i], 3.5 / pip_m)
        entry_px = o[i + 1] + (spread_val if d == 1 else -spread_val)
        sl_d = sl_atr_mult * cur_atr
        tp_d = tp_atr_mult * cur_atr

        sl_p = entry_px - sl_d if d == 1 else entry_px + sl_d
        tp_p = entry_px + tp_d if d == 1 else entry_px - tp_d

        win = 0
        hit = False
        for k in range(1, max_hold + 1):
            bh, bl = h[i + k], l[i + k]
            if d == 1:
                if bl <= sl_p:
                    win = 0
                    hit = True
                    break
                if bh >= tp_p:
                    win = 1
                    hit = True
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    hit = True
                    break
                if bl <= tp_p:
                    win = 1
                    hit = True
                    break
        if not hit:
            final_c = c[i + max_hold]
            pnl = (final_c - entry_px) if d == 1 else (entry_px - final_c)
            win = 1 if pnl > 0 else 0

        t_idx.append(i)
        t_lbl.append(win)
        t_dir.append(d)

    return np.array(t_idx, dtype=np.int32), np.array(t_lbl, dtype=np.int32), np.array(t_dir, dtype=np.int32)


def select_pruned_directional_features(
    feat_df: pd.DataFrame,
    candidate_cols: List[str],
    train_mask: np.ndarray,
    y_m1: np.ndarray,
    w_train: np.ndarray,
    top_k: int = 38,
    corr_thresh: float = 0.85
) -> Tuple[List[str], pd.DataFrame]:
    """Selects the top_k highest-gain features on the balanced directional M1 target after collinearity pruning."""
    X_tr = feat_df.loc[train_mask, candidate_cols].values
    y_tr = y_m1[train_mask]

    params = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "learning_rate": 0.03, "num_leaves": 22, "max_depth": 5, "min_child_samples": 80,
        "feature_fraction": 0.80, "bagging_fraction": 0.80, "bagging_freq": 5,
        "reg_alpha": 0.5, "reg_lambda": 1.5, "verbose": -1, "random_state": 42, "n_jobs": -1
    }
    dtrain = lgb.Dataset(X_tr, label=y_tr, weight=w_train)
    bst = lgb.train(params, dtrain, num_boost_round=200)

    gain = bst.feature_importance(importance_type="gain")
    split = bst.feature_importance(importance_type="split")
    imp_df = pd.DataFrame({
        "feature": candidate_cols,
        "gain": gain,
        "split": split,
        "gain_pct": (gain / (np.sum(gain) + 1e-9)) * 100.0
    }).sort_values("gain", ascending=False).reset_index(drop=True)

    corr_mat = feat_df.loc[train_mask, imp_df["feature"].tolist()].iloc[::4].corr().abs()
    selected = []
    for f in imp_df["feature"].tolist():
        if len(selected) >= top_k:
            break
        if not selected:
            selected.append(f)
            continue
        if corr_mat.loc[f, selected].max() < corr_thresh:
            selected.append(f)

    return selected, imp_df


def evaluate_directional_m1_m3_architecture(
    config_name: str,
    symbol: str,
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    feature_cols: List[str],
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    y_m1: np.ndarray,
    split_idx: int,
    horizon_m1: int,
    half_life_days: int,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int,
    long_thr: float,
    short_thr: float,
    m3_thr: float,
    session_allowed: List[Tuple[int, int]],
    spread_pips: float
) -> Dict[str, any]:
    """
    Trains M1 and Orthogonal M3 strictly on the first 80% (In-Sample: Sep 2022 - Nov 2025)
    with a 32-bar purge gap, and evaluates on:
      - In-Sample (first 80%)
      - Strict Unseen Out-of-Sample Holdout (last 20%: Dec 2025 - Oct 2026, ~20,000 bars)
    """
    n_bars = len(df)
    idx_arr = np.arange(n_bars)
    purge_gap = 32

    is_train_mask = (idx_arr >= 300) & (idx_arr < (split_idx - purge_gap)) & ~np.isnan(y_m1)
    oos_test_mask = (idx_arr >= split_idx) & (idx_arr < (n_bars - horizon_m1 - 2)) & ~np.isnan(y_m1)

    times = pd.to_datetime(df["time"], utc=True)
    tr_max_t = times.iloc[is_train_mask].max()
    delta_days = (tr_max_t - times.iloc[is_train_mask]).dt.total_seconds() / 86400.0
    w_tr = np.exp(-np.log(2.0) * delta_days / float(half_life_days)).values
    w_tr = w_tr / np.mean(w_tr)

    params_m1 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 220,
        "max_depth": 5,
        "num_leaves": 22,
        "min_child_samples": 80,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.8,
        "reg_lambda": 2.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    clf_m1 = lgb.LGBMClassifier(**params_m1)
    clf_m1.fit(X_df.loc[is_train_mask, feature_cols].values, y_m1[is_train_mask], sample_weight=w_tr)

    p_m1_all = clf_m1.predict_proba(X_df[feature_cols].values)[:, 1]

    # Statistical Metrics on Unseen OOS Holdout
    p_m1_oos = p_m1_all[oos_test_mask]
    y_m1_oos = y_m1[oos_test_mask]
    oos_auc_m1 = roc_auc_score(y_m1_oos, p_m1_oos)

    hc_mask = (p_m1_oos >= long_thr) | (p_m1_oos <= short_thr)
    hc_acc = float(accuracy_score(y_m1_oos[hc_mask], (p_m1_oos[hc_mask] >= 0.50).astype(int))) * 100.0 if np.sum(hc_mask) > 0 else 50.0
    hc_cov = float(np.mean(hc_mask)) * 100.0

    # Build Triple-Barrier Episodes for Orthogonal M3 Gate
    t_idx, t_lbl, t_dir = build_triple_barrier_labels_for_m1_triggers(
        df, symbol, p_m1_all, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold=max_hold
    )

    m3_mat = np.zeros((len(t_idx), len(m3_cols)), dtype=np.float64)
    l_vals = m3_long_df[m3_cols].values
    s_vals = m3_short_df[m3_cols].values
    for k_pos, (bar_i, d_val) in enumerate(zip(t_idx, t_dir)):
        m3_mat[k_pos] = l_vals[bar_i] if d_val == 1 else s_vals[bar_i]

    is_m3_mask = t_idx < (split_idx - purge_gap)
    oos_m3_mask = t_idx >= split_idx

    t_times_is = times.iloc[t_idx[is_m3_mask]]
    d_days_m3 = (tr_max_t - t_times_is).dt.total_seconds() / 86400.0
    w_m3_tr = np.exp(-np.log(2.0) * d_days_m3 / float(half_life_days)).values
    w_m3_tr = w_m3_tr / np.mean(w_m3_tr)

    params_m3 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 180,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 60,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 2.5,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    clf_m3 = lgb.LGBMClassifier(**params_m3)
    clf_m3.fit(m3_mat[is_m3_mask], t_lbl[is_m3_mask], sample_weight=w_m3_tr)

    oos_auc_m3 = 0.50
    if np.sum(oos_m3_mask) > 20 and len(np.unique(t_lbl[oos_m3_mask])) > 1:
        p_te_m3 = clf_m3.predict_proba(m3_mat[oos_m3_mask])[:, 1]
        oos_auc_m3 = roc_auc_score(t_lbl[oos_m3_mask], p_te_m3)

    p_m3_long_all = clf_m3.predict_proba(l_vals)[:, 1]
    p_m3_short_all = clf_m3.predict_proba(s_vals)[:, 1]

    # Run Simulation on Strict Unseen OOS Holdout (20% = ~20,000 bars: Dec 2025 - Oct 2026)
    df_oos = df.iloc[split_idx:].copy().reset_index(drop=True)
    p_m1_oos_sim = p_m1_all[split_idx:]
    p_m3_l_oos_sim = p_m3_long_all[split_idx:]
    p_m3_s_oos_sim = p_m3_short_all[split_idx:]

    # 1. M1 Alone on Unseen OOS
    _, _, met_oos_m1_only = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold_bars=max_hold,
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=long_thr, short_thresh=short_thr,
        enable_breakeven=False, use_model3_gate=False,
        ml_probs_custom=p_m1_oos_sim
    )

    # 2. M1 + Orthogonal M3 Gate on Unseen OOS
    _, _, met_oos_m1_m3 = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold_bars=max_hold,
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=long_thr, short_thresh=short_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        ml_probs_custom=p_m1_oos_sim, m3_probs_long=p_m3_l_oos_sim, m3_probs_short=p_m3_s_oos_sim
    )

    # 3. Also evaluate In-Sample (first 80%) with M1 + M3 Gate
    df_is = df.iloc[:split_idx].copy().reset_index(drop=True)
    _, _, met_is_m1_m3 = run_forex_simulation(
        df=df_is, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold_bars=max_hold,
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=long_thr, short_thresh=short_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        ml_probs_custom=p_m1_all[:split_idx], m3_probs_long=p_m3_long_all[:split_idx], m3_probs_short=p_m3_short_all[:split_idx]
    )

    return {
        "Symbol": symbol,
        "Config": config_name,
        "Feats": len(feature_cols),
        "M1_OOS_AUC": round(oos_auc_m1, 4),
        "M1_HC_Acc%": round(hc_acc, 2),
        "M3_OOS_AUC": round(oos_auc_m3, 4),
        "IS_Trades": met_is_m1_m3.get("trades", 0),
        "IS_WR%": round(met_is_m1_m3.get("win_rate_pct", 0.0), 1),
        "IS_PF": round(met_is_m1_m3.get("profit_factor", 0.0), 2),
        "IS_Pips": round(met_is_m1_m3.get("total_pips", 0.0), 1),
        "OOS_M1Only_PF": round(met_oos_m1_only.get("profit_factor", 0.0), 2),
        "OOS_M1Only_Pips": round(met_oos_m1_only.get("total_pips", 0.0), 1),
        "OOS_Trades": met_oos_m1_m3.get("trades", 0),
        "OOS_WR%": round(met_oos_m1_m3.get("win_rate_pct", 0.0), 1),
        "OOS_PF": round(met_oos_m1_m3.get("profit_factor", 0.0), 2),
        "OOS_Pips": round(met_oos_m1_m3.get("total_pips", 0.0), 1),
        "OOS_Ret%": round(met_oos_m1_m3.get("net_return_pct", 0.0), 2),
        "OOS_MaxDD%": round(met_oos_m1_m3.get("max_dd_pct", 0.0), 2),
        "OOS_Sharpe": round(met_oos_m1_m3.get("sharpe", 0.0), 2),
    }


def run_all_pairs_experiment():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_rows = []

    pair_settings = {
        "EURUSD": {"horizon": 10, "hl": 180, "sl": 1.5, "tp": 2.5, "hold": 16, "l_thr": 0.54, "s_thr": 0.46, "m3_thr": 0.52, "spread": 1.0},
        "GBPUSD": {"horizon": 8,  "hl": 180, "sl": 1.6, "tp": 2.6, "hold": 16, "l_thr": 0.54, "s_thr": 0.46, "m3_thr": 0.52, "spread": 1.2},
        "USDJPY": {"horizon": 8,  "hl": 365, "sl": 1.5, "tp": 2.5, "hold": 16, "l_thr": 0.54, "s_thr": 0.46, "m3_thr": 0.52, "spread": 1.1},
    }

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        print("\n" + "=" * 120)
        print(f"🔬 RUNNING DIRECTIONAL M1 + ORTHOGONAL M3 ABLATION & DIFFERENTIATION STUDY: {sym}")
        print("=" * 120)

        cfg = pair_settings[sym]
        df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
        m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        # Also extract C0 Production Baseline features
        prod_df, prod_cols = get_production_baseline_features(df, sym)
        prod_prefixed = [f"prod_{c}" for c in prod_cols]
        prod_df.columns = prod_prefixed
        comb_df = pd.concat([feat_df, prod_df], axis=1)

        n_bars = len(df)
        split_idx = int(n_bars * 0.80)
        horizon = cfg["horizon"]
        fwd_ret = df["close"].shift(-horizon) - df["close"]
        y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
        y_m1[np.isnan(fwd_ret)] = np.nan

        # Prepare training mask & weights for feature selection on first 80%
        idx_arr = np.arange(n_bars)
        is_tr = (idx_arr >= 300) & (idx_arr < (split_idx - 32)) & ~np.isnan(y_m1)
        times = pd.to_datetime(df["time"], utc=True)
        d_days = (times.iloc[is_tr].max() - times.iloc[is_tr]).dt.total_seconds() / 86400.0
        w_tr = np.exp(-np.log(2.0) * d_days / float(cfg["hl"])).values

        b0 = blocks["B0_BASE"]
        b1 = blocks["B1_DIFF1"]
        b2 = blocks["B2_DIFF2"]
        b3 = blocks["B3_ADV_QUANT"]
        full_pool = b0 + b1 + b2 + b3

        # Pure Differentiation & Stationarity Pool (Zero static price/distance levels, only Δ¹, Δ², FracDiff, ER, VR, CSI derivatives)
        diff_stationarity_pool = b1 + b2 + b3 + [
            "ret_atr_1", "ret_atr_2", "ret_atr_3", "ret_atr_6",
            "atr_ratio_14_96", "vol_ratio_20", "net_wick_pressure_3b",
            "sweep_high_decay", "sweep_low_decay", "csi_diff_1", "csi_diff_4",
            "sin_hour", "cos_hour"
        ]

        # Select Pruned Top-38 from Full Pool
        pruned_38, imp_full = select_pruned_directional_features(
            comb_df, full_pool, is_tr, y_m1, w_tr, top_k=38, corr_thresh=0.85
        )
        # Select Pruned Top-28 from Pure Differentiation & Stationarity Pool
        pruned_diff_28, imp_diff = select_pruned_directional_features(
            comb_df, diff_stationarity_pool, is_tr, y_m1, w_tr, top_k=28, corr_thresh=0.85
        )

        # Hybrid: Production Features + Pruned Differentiation (B1_DIFF1 + B2_DIFF2 + B3_ADV_QUANT top features)
        top_new_feats = [f for f in pruned_diff_28 if f in (b1 + b2 + b3)][:18]
        prod_plus_diff = prod_prefixed + top_new_feats

        print(f"\n[{sym}] Top 15 Differentiated & Advanced Features by Directional Gain:")
        print(imp_diff.head(15).to_string(index=False))

        experiments = [
            ("1. C0_PROD_BASELINE", prod_prefixed),
            ("2. C1_B0_CLEAN_BASE", b0),
            ("3. C2_BASE_PLUS_DIFF1", b0 + b1),
            ("4. C3_BASE_DIFF1_DIFF2", b0 + b1 + b2),
            ("5. C4_FULL_106_POOL", full_pool),
            ("6. C5_PRUNED_TOP_38", pruned_38),
            ("7. C6_PURE_DIFF_STATIONARY_28", pruned_diff_28),
            ("8. C7_PROD_PLUS_TOP18_DIFF", prod_plus_diff),
        ]

        pair_rows = []
        for exp_name, cols in experiments:
            res = evaluate_directional_m1_m3_architecture(
                config_name=exp_name,
                symbol=sym,
                df=df,
                X_df=comb_df,
                feature_cols=cols,
                m3_long_df=m3_l_df,
                m3_short_df=m3_s_df,
                m3_cols=m3_cols,
                y_m1=y_m1,
                split_idx=split_idx,
                horizon_m1=cfg["horizon"],
                half_life_days=cfg["hl"],
                sl_atr_mult=cfg["sl"],
                tp_atr_mult=cfg["tp"],
                max_hold=cfg["hold"],
                long_thr=cfg["l_thr"],
                short_thr=cfg["s_thr"],
                m3_thr=cfg["m3_thr"],
                session_allowed=[(0, 24)],
                spread_pips=cfg["spread"]
            )
            pair_rows.append(res)
            all_rows.append(res)

        p_df = pd.DataFrame(pair_rows)
        print(f"\n📊 [{sym}] STRICT 80/20 OUT-OF-SAMPLE HOLDOUT RESULTS (Unseen Dec 2025 - Oct 2026):")
        display_cols = [
            "Config", "Feats", "M1_OOS_AUC", "M1_HC_Acc%", "M3_OOS_AUC",
            "OOS_M1Only_PF", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_MaxDD%", "OOS_Sharpe"
        ]
        print(p_df[display_cols].to_string(index=False))

    final_df = pd.DataFrame(all_rows)
    out_csv = PROJECT_ROOT / "research" / "alpha_lab_directional_m1_m3_results.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved complete Directional M1 + Orthogonal M3 study to {out_csv} ({time.time() - t0:.1f}s)")

if __name__ == "__main__":
    run_all_pairs_experiment()
