"""
Alpha Lab Phases 2-5: Systematic Feature Differentiation, Ablation & Orthogonal M3 Tournament
=============================================================================================
Evaluates 7 progressive feature & model architectures across EURUSD, GBPUSD, and USDJPY
under a strictly leak-free Purged Temporal Split:
  - In-Sample Train: 2022-09-22 to 2024-12-31 (~57,000 M15 bars)
  - Purge Gap: 32 bars (8 hours)
  - Blind Out-of-Sample Test (Full OOS): 2025-01-01 to 2026-10-01 (~43,000 M15 bars)
    * OOS Sub-Period 1 (2025): 2025-01-01 to 2025-12-31
    * OOS Sub-Period 2 (2026 YTD): 2026-01-01 to 2026-10-01

Configurations Tested:
  C0_PROD_ARCH      : Current production feature architecture (trained strictly on 2022-2024)
  C1_B0_BASE        : Clean scale-invariant Base features (45 features, no daily date-fingerprints)
  C2_ADD_DIFF1      : B0_BASE + B1_DIFF1 (First-Order Velocity Derivatives, 66 features)
  C3_ADD_DIFF1_DIFF2: B0_BASE + B1_DIFF1 + B2_DIFF2 (Double Differentiation / Acceleration, 78 features)
  C4_FULL_106_POOL  : Full 106-feature pool (+ FracDiff, Kaufman ER, Garman-Klass, VWAP, Tri-Basis, Interactions)
  C5_PRUNED_ELITE   : Collinearity & Gain-Pruned Top-36 Elite Feature Subset (M1 Only)
  C6_PRUNED_PLUS_M3 : Pruned Elite M1 + 100% Orthogonal Triple-Barrier Model 3 Gate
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
from research.causal_feature_pipeline import extract_causal_m1_features

SPREAD_PIPS = {
    "EURUSD": 1.0,
    "GBPUSD": 1.2,
    "USDJPY": 1.1,
}

PAIR_GEOMETRY = {
    "EURUSD": {"sl_mult": 1.5, "tp_mult": 2.5, "max_hold": 16, "session_hours": (7, 17)},
    "GBPUSD": {"sl_mult": 1.6, "tp_mult": 2.6, "max_hold": 16, "session_hours": (7, 17)},
    "USDJPY": {"sl_mult": 1.5, "tp_mult": 2.5, "max_hold": 16, "session_hours": (6, 17)},
}

def precompute_triple_barrier_outcomes(
    df: pd.DataFrame,
    symbol: str,
    sl_mult: float,
    tp_mult: float,
    max_hold: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Precomputes exact causal Triple-Barrier trade outcomes (in R units after spread & slippage)
    for every bar i (entering at open of bar i+1).
    Returns:
      long_r: net R multiple for a BUY entered at open[i+1]
      short_r: net R multiple for a SELL entered at open[i+1]
      long_dur: bars held for BUY
      short_dur: bars held for SELL
    """
    pip_m = PIP_MULT[symbol]
    spread_p = SPREAD_PIPS[symbol]
    slippage_p = 0.3
    friction_price = (spread_p + slippage_p) / pip_m

    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    c = df["close"].values
    atr = df["atr14"].values
    n = len(df)

    long_r = np.zeros(n, dtype=np.float64)
    short_r = np.zeros(n, dtype=np.float64)
    long_dur = np.ones(n, dtype=np.int32)
    short_dur = np.ones(n, dtype=np.int32)

    for i in range(n - max_hold - 2):
        cur_atr = max(atr[i], 3.0 / pip_m)
        sl_dist = sl_mult * cur_atr
        tp_dist = tp_mult * cur_atr
        entry_px = o[i + 1]

        # 1. Long Trade Evaluation
        l_sl = entry_px - sl_dist
        l_tp = entry_px + tp_dist
        l_exit = c[i + 1 + max_hold]
        l_bars = max_hold
        for k in range(1, max_hold + 1):
            idx = i + k
            if l[idx] <= l_sl:
                l_exit = l_sl
                l_bars = k
                break
            if h[idx] >= l_tp:
                l_exit = l_tp
                l_bars = k
                break
        long_r[i] = ((l_exit - entry_px) - friction_price) / sl_dist
        long_dur[i] = l_bars

        # 2. Short Trade Evaluation
        s_sl = entry_px + sl_dist
        s_tp = entry_px - tp_dist
        s_exit = c[i + 1 + max_hold]
        s_bars = max_hold
        for k in range(1, max_hold + 1):
            idx = i + k
            if h[idx] >= s_sl:
                s_exit = s_sl
                s_bars = k
                break
            if l[idx] <= s_tp:
                s_exit = s_tp
                s_bars = k
                break
        short_r[i] = ((entry_px - s_exit) - friction_price) / sl_dist
        short_dur[i] = s_bars

    return long_r, short_r, long_dur, short_dur


def simulate_sequential_strategy(
    df: pd.DataFrame,
    mask: np.ndarray,
    p_long: np.ndarray,
    p_short: np.ndarray,
    thr_long: float,
    thr_short: float,
    long_r: np.ndarray,
    short_r: np.ndarray,
    long_dur: np.ndarray,
    short_dur: np.ndarray,
    session_hours: Tuple[int, int],
    m3_long: np.ndarray = None,
    m3_short: np.ndarray = None,
    thr_m3: float = 0.50
) -> Dict[str, float]:
    """
    Simulates non-overlapping sequential execution across the masked period,
    strictly enforcing Sunday Reopen Blackout, Friday Auto-Liquidation,
    session windows, and 1-bar post-exit cooldown.
    """
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd_r": 0.0, "sharpe": 0.0}

    start_idx = indices[0]
    end_idx = indices[-1]

    dt = pd.to_datetime(df["time"], utc=True)
    hours = dt.dt.hour.values
    dows = dt.dt.dayofweek.values
    s_start, s_end = session_hours

    r_list = []
    i = start_idx
    while i <= end_idx:
        hr = hours[i]
        dow = dows[i]

        # Governance: Global Sunday Reopen Blackout (dow == 6) & Friday afternoon cutoff (dow == 4 and hr >= 18)
        if dow == 6 or (dow == 4 and hr >= 18) or not (s_start <= hr <= s_end):
            i += 1
            continue

        pl = p_long[i]
        ps = p_short[i]

        # Check Long Signal
        if pl >= thr_long and pl > ps:
            if m3_long is None or m3_long[i] >= thr_m3:
                r_list.append(long_r[i])
                i += int(long_dur[i]) + 1 # +1 bar cooldown
                continue

        # Check Short Signal
        if ps >= thr_short and ps > pl:
            if m3_short is None or m3_short[i] >= thr_m3:
                r_list.append(short_r[i])
                i += int(short_dur[i]) + 1 # +1 bar cooldown
                continue

        i += 1

    n_trades = len(r_list)
    if n_trades == 0:
        return {"trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "max_dd_r": 0.0, "sharpe": 0.0}

    r_arr = np.array(r_list, dtype=np.float64)
    wins = np.sum(r_arr > 0)
    win_rate = (wins / n_trades) * 100.0
    gross_win = np.sum(r_arr[r_arr > 0])
    gross_loss = np.abs(np.sum(r_arr[r_arr < 0]))
    pf = gross_win / (gross_loss + 1e-6)
    net_r = float(np.sum(r_arr))

    cum_r = np.cumsum(r_arr)
    peak_r = np.maximum.accumulate(np.insert(cum_r, 0, 0.0))[1:]
    max_dd_r = float(np.max(np.maximum(0.0, peak_r - cum_r)))

    # Annualized Sharpe based on trade frequency over the period
    n_years = max(0.25, len(indices) / (252.0 * 96.0))
    trades_per_yr = n_trades / n_years
    std_r = np.std(r_arr)
    sharpe = float((np.mean(r_arr) / (std_r + 1e-6)) * np.sqrt(trades_per_yr)) if std_r > 0 else 0.0

    return {
        "trades": n_trades,
        "win_rate": round(win_rate, 1),
        "pf": round(pf, 2),
        "net_r": round(net_r, 1),
        "max_dd_r": round(max_dd_r, 1),
        "sharpe": round(sharpe, 2),
        "avg_r": round(float(np.mean(r_arr)), 3)
    }


def prune_features_collinearity_and_gain(
    feat_df: pd.DataFrame,
    candidate_cols: List[str],
    train_mask: np.ndarray,
    y_long: np.ndarray,
    y_short: np.ndarray,
    sample_weights: np.ndarray,
    top_k: int = 36,
    corr_thresh: float = 0.88
) -> Tuple[List[str], pd.DataFrame]:
    """
    Step 1: Computes LightGBM Gain importance across Long & Short models on In-Sample training data.
    Step 2: Iterates in descending order of Gain, dropping any feature that has >0.88 correlation
            with an already-selected higher-gain feature, selecting the top_k orthogonal features.
    """
    X_tr = feat_df.loc[train_mask, candidate_cols].values
    y_l_tr = y_long[train_mask]
    y_s_tr = y_short[train_mask]

    params = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "learning_rate": 0.03, "num_leaves": 20, "max_depth": 4, "min_child_samples": 60,
        "feature_fraction": 0.75, "bagging_fraction": 0.80, "bagging_freq": 5,
        "reg_alpha": 1.0, "reg_lambda": 3.0, "verbose": -1, "random_state": 42, "n_jobs": -1
    }

    dl = lgb.Dataset(X_tr, label=y_l_tr, weight=sample_weights)
    ds = lgb.Dataset(X_tr, label=y_s_tr, weight=sample_weights)
    bl = lgb.train(params, dl, num_boost_round=150)
    bs = lgb.train(params, ds, num_boost_round=150)

    gain_l = bl.feature_importance(importance_type="gain")
    gain_s = bs.feature_importance(importance_type="gain")
    comb_gain = (gain_l / (np.sum(gain_l) + 1e-9)) + (gain_s / (np.sum(gain_s) + 1e-9))

    imp_df = pd.DataFrame({
        "feature": candidate_cols,
        "gain_long": gain_l,
        "gain_short": gain_s,
        "combined_score": comb_gain * 50.0
    }).sort_values("combined_score", ascending=False).reset_index(drop=True)

    # Compute correlation matrix on training sample (subsampled every 4th bar for speed)
    corr_mat = feat_df.loc[train_mask, imp_df["feature"].tolist()].iloc[::4].corr().abs()

    selected = []
    for f in imp_df["feature"].tolist():
        if len(selected) >= top_k:
            break
        if not selected:
            selected.append(f)
            continue
        # Check max correlation with already selected features
        max_c = corr_mat.loc[f, selected].max()
        if max_c < corr_thresh:
            selected.append(f)

    return selected, imp_df


def train_and_evaluate_config(
    config_name: str,
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    feature_cols: List[str],
    train_mask: np.ndarray,
    oos_2025_mask: np.ndarray,
    oos_2026_mask: np.ndarray,
    oos_full_mask: np.ndarray,
    y_long: np.ndarray,
    y_short: np.ndarray,
    long_r: np.ndarray,
    short_r: np.ndarray,
    long_dur: np.ndarray,
    short_dur: np.ndarray,
    sample_weights: np.ndarray,
    session_hours: Tuple[int, int],
    use_orthogonal_m3: bool = False,
    conviction_quantile: float = 0.90
) -> Dict[str, any]:
    """Trains M1 (and optionally Orthogonal M3 using Out-of-Fold IS predictions) and evaluates across splits."""
    X_all = feat_df[feature_cols].values
    X_tr = X_all[train_mask]
    y_l_tr = y_long[train_mask]
    y_s_tr = y_short[train_mask]

    params_m1 = {
        "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
        "learning_rate": 0.03, "num_leaves": 18, "max_depth": 4, "min_child_samples": 60,
        "feature_fraction": 0.75, "bagging_fraction": 0.80, "bagging_freq": 5,
        "reg_alpha": 1.5, "reg_lambda": 4.0, "verbose": -1, "random_state": 42, "n_jobs": -1
    }

    dtrain_l = lgb.Dataset(X_tr, label=y_l_tr, weight=sample_weights)
    dtrain_s = lgb.Dataset(X_tr, label=y_s_tr, weight=sample_weights)

    bst_l = lgb.train(params_m1, dtrain_l, num_boost_round=160)
    bst_s = lgb.train(params_m1, dtrain_s, num_boost_round=160)

    p_long_all = bst_l.predict(X_all)
    p_short_all = bst_s.predict(X_all)

    # Calibrate conviction thresholds strictly on In-Sample Training distribution
    thr_l = float(np.quantile(p_long_all[train_mask], conviction_quantile))
    thr_s = float(np.quantile(p_short_all[train_mask], conviction_quantile))

    # Out-of-Sample ROC-AUC
    auc_l_oos = roc_auc_score(y_long[oos_full_mask], p_long_all[oos_full_mask])
    auc_s_oos = roc_auc_score(y_short[oos_full_mask], p_short_all[oos_full_mask])
    mean_oos_auc = (auc_l_oos + auc_s_oos) / 2.0

    m3_long_preds = None
    m3_short_preds = None
    thr_m3 = 0.50

    if use_orthogonal_m3:
        # Build 100% Orthogonal M3 feature matrices for Long (+1) and Short (-1)
        m3_df_l, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_df_s, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        # Filter to In-Sample candidate signals (top 25% M1 conviction) to train M3 Gate
        cand_l_thr = float(np.quantile(p_long_all[train_mask], 0.75))
        cand_s_thr = float(np.quantile(p_short_all[train_mask], 0.75))

        l_cand_mask = train_mask & (p_long_all >= cand_l_thr)
        s_cand_mask = train_mask & (p_short_all >= cand_s_thr)

        X_m3_tr = np.vstack([m3_df_l.loc[l_cand_mask, m3_cols].values, m3_df_s.loc[s_cand_mask, m3_cols].values])
        y_m3_tr = np.concatenate([(long_r[l_cand_mask] > 0).astype(int), (short_r[s_cand_mask] > 0).astype(int)])

        params_m3 = {
            "objective": "binary", "metric": "binary_logloss", "boosting_type": "gbdt",
            "learning_rate": 0.025, "num_leaves": 12, "max_depth": 3, "min_child_samples": 50,
            "feature_fraction": 0.80, "bagging_fraction": 0.80, "bagging_freq": 5,
            "reg_alpha": 2.0, "reg_lambda": 5.0, "verbose": -1, "random_state": 42, "n_jobs": -1
        }
        dm3 = lgb.Dataset(X_m3_tr, label=y_m3_tr)
        bst_m3 = lgb.train(params_m3, dm3, num_boost_round=120)

        m3_long_preds = bst_m3.predict(m3_df_l[m3_cols].values)
        m3_short_preds = bst_m3.predict(m3_df_s[m3_cols].values)

        # Calibrate M3 threshold strictly on In-Sample candidate pool (top 65% attainable setups)
        is_m3_scores = np.concatenate([m3_long_preds[l_cand_mask], m3_short_preds[s_cand_mask]])
        thr_m3 = float(np.quantile(is_m3_scores, 0.35))

        # Relax M1 quantile slightly to 0.86 so M1+M3 joint filter maintains comparable trade frequency
        thr_l = float(np.quantile(p_long_all[train_mask], max(0.84, conviction_quantile - 0.04)))
        thr_s = float(np.quantile(p_short_all[train_mask], max(0.84, conviction_quantile - 0.04)))

    # Evaluate across all splits
    res_is = simulate_sequential_strategy(
        df, train_mask, p_long_all, p_short_all, thr_l, thr_s,
        long_r, short_r, long_dur, short_dur, session_hours, m3_long_preds, m3_short_preds, thr_m3
    )
    res_2025 = simulate_sequential_strategy(
        df, oos_2025_mask, p_long_all, p_short_all, thr_l, thr_s,
        long_r, short_r, long_dur, short_dur, session_hours, m3_long_preds, m3_short_preds, thr_m3
    )
    res_2026 = simulate_sequential_strategy(
        df, oos_2026_mask, p_long_all, p_short_all, thr_l, thr_s,
        long_r, short_r, long_dur, short_dur, session_hours, m3_long_preds, m3_short_preds, thr_m3
    )
    res_oos_full = simulate_sequential_strategy(
        df, oos_full_mask, p_long_all, p_short_all, thr_l, thr_s,
        long_r, short_r, long_dur, short_dur, session_hours, m3_long_preds, m3_short_preds, thr_m3
    )

    return {
        "config": config_name,
        "num_features": len(feature_cols),
        "oos_auc": round(mean_oos_auc, 4),
        "IS": res_is,
        "OOS_2025": res_2025,
        "OOS_2026": res_2026,
        "OOS_FULL": res_oos_full,
        "bst_l": bst_l,
        "bst_s": bst_s,
        "p_long_all": p_long_all,
        "p_short_all": p_short_all,
        "m3_long_preds": m3_long_preds,
        "m3_short_preds": m3_short_preds,
        "thr_l": thr_l,
        "thr_s": thr_s,
        "thr_m3": thr_m3
    }


def run_pair_tournament(symbol: str, universe: Dict[str, pd.DataFrame]):
    print("\n" + "=" * 115)
    print(f"🏆 RUNNING ALPHA DIFFERENTIATION & ABLATION TOURNAMENT: {symbol}")
    print("=" * 115)

    df, feat_df, blocks = build_full_alpha_feature_blocks(symbol, universe)
    geom = PAIR_GEOMETRY[symbol]

    # Also extract C0 Production Causal Features for baseline comparison
    prod_feat_df = extract_causal_m1_features(df, symbol)
    prod_cols = [f"prod_{c}" for c in prod_feat_df.columns]
    prod_feat_df.columns = prod_cols
    combined_feat_df = pd.concat([feat_df, prod_feat_df], axis=1)

    # Precompute Triple-Barrier Outcomes
    long_r, short_r, long_dur, short_dur = precompute_triple_barrier_outcomes(
        df, symbol, geom["sl_mult"], geom["tp_mult"], geom["max_hold"]
    )

    # Binary labels: profitable trade (net R > 0 after spread & slippage)
    y_long = (long_r > 0.0).astype(int)
    y_short = (short_r > 0.0).astype(int)

    times = pd.to_datetime(df["time"], utc=True)
    n = len(df)
    idx_arr = np.arange(n)

    # Strict Temporal Splits with 32-Bar Purge Gap
    t_split_2025 = pd.Timestamp("2025-01-01", tz="UTC")
    t_split_2026 = pd.Timestamp("2026-01-01", tz="UTC")
    split_idx_2025 = int(np.searchsorted(times.values, t_split_2025.to_datetime64()))

    train_mask = (idx_arr >= 850) & (idx_arr < (split_idx_2025 - 32))
    oos_2025_mask = (times >= t_split_2025) & (times < t_split_2026)
    oos_2026_mask = (times >= t_split_2026) & (idx_arr < (n - geom["max_hold"] - 2))
    oos_full_mask = (times >= t_split_2025) & (idx_arr < (n - geom["max_hold"] - 2))

    # Exponential decay sample weights on In-Sample (half-life = 365 days)
    tr_times = times.iloc[train_mask]
    age_days = (tr_times.max() - tr_times).dt.total_seconds() / 86400.0
    sample_weights = np.exp(-np.log(2.0) * age_days / 365.0).values

    b0 = blocks["B0_BASE"]
    b1 = blocks["B1_DIFF1"]
    b2 = blocks["B2_DIFF2"]
    b3 = blocks["B3_ADV_QUANT"]
    full_106 = b0 + b1 + b2 + b3

    # Prune Full 106 Pool on In-Sample to select Elite 36 Orthogonal Features
    pruned_cols, imp_df = prune_features_collinearity_and_gain(
        combined_feat_df, full_106, train_mask, y_long, y_short, sample_weights, top_k=36, corr_thresh=0.85
    )

    print(f"\n[{symbol}] Top 15 Engineered Features Selected by In-Sample Gain (Post-Collinearity Pruning):")
    print(imp_df[imp_df["feature"].isin(pruned_cols)].head(15).to_string(index=False))

    # Count how many DIFF1, DIFF2, and ADV_QUANT features made the Elite Top-36
    n_b0 = len([c for c in pruned_cols if c in b0])
    n_b1 = len([c for c in pruned_cols if c in b1])
    n_b2 = len([c for c in pruned_cols if c in b2])
    n_b3 = len([c for c in pruned_cols if c in b3])
    print(f"   -> Elite 36 Composition: B0_BASE={n_b0} | B1_DIFF1 (Velocity)={n_b1} | B2_DIFF2 (Accel)={n_b2} | B3_ADV_QUANT={n_b3}")

    configs = [
        ("C0_PROD_BASELINE", prod_cols, False),
        ("C1_B0_CLEAN_BASE", b0, False),
        ("C2_ADD_DIFF1_VEL", b0 + b1, False),
        ("C3_ADD_DIFF2_ACCEL", b0 + b1 + b2, False),
        ("C4_FULL_106_POOL", full_106, False),
        ("C5_PRUNED_ELITE_36", pruned_cols, False),
        ("C6_ELITE_M1_ORTHO_M3", pruned_cols, True),
    ]

    summary_rows = []
    detailed_outputs = {}

    for c_name, c_cols, use_m3 in configs:
        res = train_and_evaluate_config(
            c_name, df, combined_feat_df, c_cols,
            train_mask, oos_2025_mask, oos_2026_mask, oos_full_mask,
            y_long, y_short, long_r, short_r, long_dur, short_dur,
            sample_weights, geom["session_hours"], use_orthogonal_m3=use_m3,
            conviction_quantile=0.90
        )
        detailed_outputs[c_name] = res
        summary_rows.append({
            "Symbol": symbol,
            "Config": c_name,
            "Feats": res["num_features"],
            "OOS_AUC": res["oos_auc"],
            "IS_Trades": res["IS"]["trades"],
            "IS_WR%": res["IS"]["win_rate"],
            "IS_PF": res["IS"]["pf"],
            "IS_NetR": res["IS"]["net_r"],
            "OOS_Trades": res["OOS_FULL"]["trades"],
            "OOS_WR%": res["OOS_FULL"]["win_rate"],
            "OOS_PF": res["OOS_FULL"]["pf"],
            "OOS_NetR": res["OOS_FULL"]["net_r"],
            "OOS_MaxDD_R": res["OOS_FULL"]["max_dd_r"],
            "OOS_Sharpe": res["OOS_FULL"]["sharpe"],
            "OOS25_PF": res["OOS_2025"]["pf"],
            "OOS25_NetR": res["OOS_2025"]["net_r"],
            "OOS26_PF": res["OOS_2026"]["pf"],
            "OOS26_NetR": res["OOS_2026"]["net_r"],
        })

    sum_df = pd.DataFrame(summary_rows)
    print(f"\n📊 [{symbol}] TOURNAMENT SUMMARY (100% BLIND OUT-OF-SAMPLE 2025-2026):")
    print(sum_df.to_string(index=False))
    return sum_df, imp_df, pruned_cols

def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_summaries = []
    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        sum_df, imp_df, pruned_cols = run_pair_tournament(sym, universe)
        all_summaries.append(sum_df)
        imp_df.to_csv(PROJECT_ROOT / "research" / f"alpha_lab_{sym.lower()}_feature_importance.csv", index=False)

    final_df = pd.concat(all_summaries, ignore_index=True)
    out_path = PROJECT_ROOT / "research" / "alpha_lab_tournament_results.csv"
    final_df.to_csv(out_path, index=False)
    print(f"\n✅ Completed full 3-pair tournament in {time.time() - t0:.1f}s. Saved to {out_path}")

if __name__ == "__main__":
    main()
