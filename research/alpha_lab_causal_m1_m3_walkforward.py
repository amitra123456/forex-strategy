"""
Alpha Lab Phase 2-5: Strictly Causal M1 + Orthogonal M3 Feature & Differentiation Ablation
==========================================================================================
Evaluates 8 progressive, 100% zero-lookahead configurations across EURUSD, GBPUSD, and USDJPY:
  - Enforces strict `lag_days=1` on all daily macro baselines (eliminating the `lag_days=0`
    same-day EOD lookahead bug discovered in `train_pair_ecosystem.py`).
  - Tests replacing stale daily macro with 100% Causal Intraday M15 Synthetic ICE DXY,
    7-Pair Currency Strength Matrix (CSI), Intraday Gold (XAU), and Intraday Risk-Carry flows.
  - Tests First-Order Differentiation (Δ¹ Velocity), Second-Order Double Differentiation
    (Δ² Acceleration/Curvature), Fractional Differentiation (d=0.40, 0.60), Kaufman ER,
    Variance Ratio, Continuous Sweep Decay, and Feature Pruning.
  - Evaluates via Rolling Walk-Forward Out-of-Sample (retraining every 10,000 bars = ~104 trading days
    with exponential decay sample weights, matching live quarterly/semi-annual model refreshes)
    across both In-Sample (first 60,000 bars) and 40,000-bar Unseen Out-of-Sample (~1.6 Years:
    May 2025 - Oct 2026).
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

import data.macro_data_loader as mdl
# Enforce strict 1-day lag globally on daily macro loader to guarantee zero same-day EOD leakage
_ORIG_ALIGN_MACRO = mdl.align_macro_features
def _strictly_causal_align_macro(forex_df: pd.DataFrame, symbol: str, lag_days: int = 1) -> pd.DataFrame:
    return _ORIG_ALIGN_MACRO(forex_df, symbol, lag_days=max(1, lag_days))
mdl.align_macro_features = _strictly_causal_align_macro

import models.train_pair_ecosystem as tpe
tpe.align_macro_features = _strictly_causal_align_macro

from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    PIP_MULT
)
from research.causal_feature_pipeline import extract_causal_m1_features
from models.train_pair_ecosystem import build_primary_features
from models.streamlined_feature_definitions import M1_FEATURE_SPECS
from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS


def add_intraday_synthetic_macro_and_derivatives(
    df: pd.DataFrame,
    feat_df: pd.DataFrame,
    symbol: str,
    universe: Dict[str, pd.DataFrame]
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Constructs 100% causal 15-minute Synthetic ICE DXY, Intraday Risk-Carry Beta,
    and their First-Order (Δ¹) and Second-Order (Δ²) derivatives from synchronized M15 candles.
    """
    out = pd.DataFrame(index=df.index)
    t_grid = pd.DataFrame({"time": df["time"]}, index=df.index)

    def _align_close(sym_name: str) -> pd.Series:
        if sym_name not in universe:
            return pd.Series(1.0, index=df.index)
        sub = universe[sym_name][["time", "close"]].sort_values("time")
        m = pd.merge_asof(t_grid, sub, on="time", direction="backward")
        return m["close"].ffill().bfill()

    c_eu = _align_close("EURUSD")
    c_uj = _align_close("USDJPY")
    c_gu = _align_close("GBPUSD")
    c_uc = _align_close("USDCAD")
    c_uf = _align_close("USDCHF")
    c_au = _align_close("AUDUSD")
    c_xau = _align_close("XAUUSD")

    # Exact ICE DXY geometric weights (ex-SEK, renormalized to 1.0)
    # DXY log return = -0.576*ret(EURUSD) + 0.136*ret(USDJPY) - 0.119*ret(GBPUSD) + 0.091*ret(USDCAD) + 0.036*ret(USDCHF)
    for w in [1, 4, 16, 96]:
        r_eu = c_eu.pct_change(w).fillna(0.0)
        r_uj = c_uj.pct_change(w).fillna(0.0)
        r_gu = c_gu.pct_change(w).fillna(0.0)
        r_uc = c_uc.pct_change(w).fillna(0.0)
        r_uf = c_uf.pct_change(w).fillna(0.0)
        r_au = c_au.pct_change(w).fillna(0.0)
        r_xau = c_xau.pct_change(w).fillna(0.0)

        synth_dxy = (-0.576 * r_eu + 0.136 * r_uj - 0.119 * r_gu + 0.091 * r_uc + 0.036 * r_uf) / 0.958
        out[f"synth_dxy_ret_{w}"] = synth_dxy * 1000.0

        # Intraday Risk-On / Carry Index: High-beta (AUDUSD + GBPUSD + USDJPY) vs Safe-haven (-USDCHF - XAUUSD)
        risk_carry = ((r_au + r_gu + r_uj) / 3.0 - (-r_uf + r_xau) / 2.0)
        out[f"intraday_risk_carry_{w}"] = risk_carry * 1000.0

    # Pair-specific divergence vs Intraday Synthetic DXY & Gold
    fx_r4 = df["close"].pct_change(4).fillna(0.0) * 1000.0
    fx_r16 = df["close"].pct_change(16).fillna(0.0) * 1000.0
    if "JPY" in symbol:
        out["fx_vs_synth_dxy_div_4"] = fx_r4 - out["synth_dxy_ret_4"]
        out["fx_vs_synth_dxy_div_16"] = fx_r16 - out["synth_dxy_ret_16"]
    else:
        out["fx_vs_synth_dxy_div_4"] = fx_r4 - (-out["synth_dxy_ret_4"])
        out["fx_vs_synth_dxy_div_16"] = fx_r16 - (-out["synth_dxy_ret_16"])

    # First-Order Differentiation (Δ¹ Velocity) of Synthetic Macro
    out["d1_synth_dxy_1b"] = out["synth_dxy_ret_4"].diff(1)
    out["d1_synth_dxy_4b"] = out["synth_dxy_ret_4"].diff(4)
    out["d1_risk_carry_4b"] = out["intraday_risk_carry_4"].diff(4)
    out["d1_fx_dxy_div_4b"] = out["fx_vs_synth_dxy_div_4"].diff(4)

    # Second-Order Double Differentiation (Δ² Acceleration) of Synthetic Macro
    out["d2_synth_dxy_2b"] = out["synth_dxy_ret_4"] - 2.0 * out["synth_dxy_ret_4"].shift(2) + out["synth_dxy_ret_4"].shift(4)
    out["d2_risk_carry_2b"] = out["intraday_risk_carry_4"] - 2.0 * out["intraday_risk_carry_4"].shift(2) + out["intraday_risk_carry_4"].shift(4)

    out = out.replace([np.inf, -np.inf], np.nan).ffill().bfill().fillna(0.0)
    return out, list(out.columns)


def get_causal_prod_baseline_features(df: pd.DataFrame, symbol: str) -> Tuple[pd.DataFrame, List[str]]:
    """Extracts strictly causal (lag_days=1) production baseline features for each pair."""
    if symbol == "EURUSD":
        f_df = extract_causal_m1_features(df, symbol)
        return f_df, list(f_df.columns)
    else:
        f_df, _ = build_primary_features(df, symbol)
        cols = M1_FEATURE_SPECS[symbol]
        for c in cols:
            if c not in f_df.columns:
                f_df[c] = 0.0
        return f_df[cols].ffill().bfill().fillna(0.0), cols


def build_legacy_echo_m3_features(df: pd.DataFrame, feat_df: pd.DataFrame, p_m1: np.ndarray, direction: int) -> Tuple[pd.DataFrame, List[str]]:
    """Simulates legacy non-orthogonal M3 features (including primary_prob echo and unsigned features)."""
    out = pd.DataFrame(index=df.index)
    out["primary_prob"] = p_m1 if direction == 1 else (1.0 - p_m1)
    out["conviction_strength"] = np.abs(p_m1 - 0.50) * 2.0
    for c in ["atr_ratio_14_96", "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr",
              "ret_atr_1", "ret_atr_3", "ret_atr_6", "ret_atr_12",
              "csi_diff_1", "csi_diff_4", "net_wick_pressure_1b", "net_wick_pressure_3b", "body_ratio"]:
        out[c] = feat_df[c].values
    return out, list(out.columns)


def build_triple_barrier_labels(
    df: pd.DataFrame,
    symbol: str,
    p_m1: np.ndarray,
    long_thr: float,
    short_thr: float,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pip_m = PIP_MULT[symbol]
    spread_val = (1.0 if symbol == "EURUSD" else (1.2 if symbol == "GBPUSD" else 1.1)) / pip_m

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    o = df["open"].values
    atr = df["atr14"].values
    n = len(df)

    t_idx, t_lbl, t_dir = [], [], []
    for i in range(250, n - max_hold - 2):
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
            exit_px = c[i + max_hold]
            pnl = (exit_px - entry_px) if d == 1 else (entry_px - exit_px)
            win = 1 if pnl > (0.15 * sl_d) else 0

        t_idx.append(i)
        t_lbl.append(win)
        t_dir.append(d)

    return np.array(t_idx, dtype=np.int64), np.array(t_lbl, dtype=np.int64), np.array(t_dir, dtype=np.int64)


def run_walk_forward_m1_m3_evaluation(
    df: pd.DataFrame,
    X_df: pd.DataFrame,
    feature_cols: List[str],
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    y_m1: np.ndarray,
    symbol: str,
    config_name: str,
    use_orthogonal_m3: bool,
    horizon_m1: int,
    half_life_days: int,
    sl_atr_mult: float,
    tp_atr_mult: float,
    max_hold: int,
    long_thr: float,
    short_thr: float,
    m3_thr: float,
    session_allowed: List[Tuple[int, int]],
    spread_pips: float,
    enable_alpha_exit: bool = False
) -> Dict[str, any]:
    """
    Executes Rolling Walk-Forward Out-of-Sample training and evaluation across the last 40,000 bars
    (~1.6 Years: May 2025 - Oct 2026) in 4 blind 10,000-bar folds, plus In-Sample evaluation on the
    first 60,000 bars (Sep 2022 - May 2025).
    """
    n_bars = len(df)
    oos_start = 60000
    step_size = 10000
    purge_gap = 32

    times = pd.to_datetime(df["time"], utc=True)
    X_mat = X_df[feature_cols].values

    p_m1_full = np.full(n_bars, 0.50, dtype=np.float64)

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
        "reg_alpha": 1.0,
        "reg_lambda": 2.5,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    # Walk-Forward Folds for M1
    folds = [(oos_start + k * step_size, min(oos_start + (k + 1) * step_size, n_bars)) for k in range(4)]
    for f_idx, (test_s, test_e) in enumerate(folds):
        tr_end = test_s - purge_gap
        valid_tr = np.arange(300, tr_end)
        valid_tr = valid_tr[~np.isnan(y_m1[valid_tr])]

        t_max = times.iloc[valid_tr[-1]]
        d_days = (t_max - times.iloc[valid_tr]).dt.total_seconds() / 86400.0
        w_tr = np.exp(-np.log(2.0) * d_days / float(half_life_days)).values
        w_tr = w_tr / np.mean(w_tr)

        clf_m1 = lgb.LGBMClassifier(**params_m1)
        clf_m1.fit(X_mat[valid_tr], y_m1[valid_tr], sample_weight=w_tr)

        if f_idx == 0:
            # Store IS predictions on first 60,000 bars
            p_m1_full[:oos_start] = clf_m1.predict_proba(X_mat[:oos_start])[:, 1]

        p_m1_full[test_s:test_e] = clf_m1.predict_proba(X_mat[test_s:test_e])[:, 1]

    # Evaluate M1 OOS Statistical Metrics across all 40,000 blind OOS bars
    oos_eval_mask = (np.arange(n_bars) >= oos_start) & (np.arange(n_bars) < n_bars - horizon_m1 - 2) & ~np.isnan(y_m1)
    p_m1_oos = p_m1_full[oos_eval_mask]
    y_m1_oos = y_m1[oos_eval_mask]
    m1_oos_auc = roc_auc_score(y_m1_oos, p_m1_oos)

    hc_mask = (p_m1_oos >= long_thr) | (p_m1_oos <= short_thr)
    hc_acc = float(accuracy_score(y_m1_oos[hc_mask], (p_m1_oos[hc_mask] >= 0.50).astype(int))) * 100.0 if np.sum(hc_mask) > 0 else 50.0

    # Build M3 Features (Orthogonal vs Legacy Echo)
    if use_orthogonal_m3:
        l_m3_df, s_m3_df, m3_cols_use = m3_long_df, m3_short_df, m3_cols
    else:
        l_m3_df, m3_cols_use = build_legacy_echo_m3_features(df, X_df, p_m1_full, direction=1)
        s_m3_df, _ = build_legacy_echo_m3_features(df, X_df, p_m1_full, direction=-1)

    l_vals = l_m3_df[m3_cols_use].values
    s_vals = s_m3_df[m3_cols_use].values

    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df, symbol, p_m1_full, long_thr=0.52, short_thr=0.48,
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold=max_hold
    )

    m3_mat = np.zeros((len(t_idx), len(m3_cols_use)), dtype=np.float64)
    for k_pos, (bar_i, d_val) in enumerate(zip(t_idx, t_dir)):
        m3_mat[k_pos] = l_vals[bar_i] if d_val == 1 else s_vals[bar_i]

    p_m3_long_full = np.full(n_bars, 0.50, dtype=np.float64)
    p_m3_short_full = np.full(n_bars, 0.50, dtype=np.float64)

    params_m3 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 160,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 60,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.2,
        "reg_lambda": 3.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    oos_m3_preds, oos_m3_targets = [], []
    for f_idx, (test_s, test_e) in enumerate(folds):
        tr_m3_mask = t_idx < (test_s - purge_gap)
        te_m3_mask = (t_idx >= test_s) & (t_idx < test_e)

        t_times_tr = times.iloc[t_idx[tr_m3_mask]]
        d_days_m3 = (t_times_tr.max() - t_times_tr).dt.total_seconds() / 86400.0
        w_m3 = np.exp(-np.log(2.0) * d_days_m3 / float(half_life_days)).values
        w_m3 = w_m3 / np.mean(w_m3)

        clf_m3 = lgb.LGBMClassifier(**params_m3)
        clf_m3.fit(m3_mat[tr_m3_mask], t_lbl[tr_m3_mask], sample_weight=w_m3)

        if f_idx == 0:
            p_m3_long_full[:oos_start] = clf_m3.predict_proba(l_vals[:oos_start])[:, 1]
            p_m3_short_full[:oos_start] = clf_m3.predict_proba(s_vals[:oos_start])[:, 1]

        p_m3_long_full[test_s:test_e] = clf_m3.predict_proba(l_vals[test_s:test_e])[:, 1]
        p_m3_short_full[test_s:test_e] = clf_m3.predict_proba(s_vals[test_s:test_e])[:, 1]

        if np.sum(te_m3_mask) > 0:
            oos_m3_preds.extend(clf_m3.predict_proba(m3_mat[te_m3_mask])[:, 1])
            oos_m3_targets.extend(t_lbl[te_m3_mask])

    m3_oos_auc = roc_auc_score(oos_m3_targets, oos_m3_preds) if len(np.unique(oos_m3_targets)) > 1 else 0.50

    # Simulate on 40,000 Blind Walk-Forward OOS Bars (May 2025 - Oct 2026)
    df_oos = df.iloc[oos_start:].copy().reset_index(drop=True)
    _, _, met_oos = run_forex_simulation(
        df=df_oos, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold_bars=max_hold,
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=long_thr, short_thresh=short_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=enable_alpha_exit,
        ml_probs_custom=p_m1_full[oos_start:],
        m3_probs_long=p_m3_long_full[oos_start:],
        m3_probs_short=p_m3_short_full[oos_start:]
    )

    # Simulate on 60,000 In-Sample Bars (Sep 2022 - May 2025)
    df_is = df.iloc[:oos_start].copy().reset_index(drop=True)
    _, _, met_is = run_forex_simulation(
        df=df_is, symbol=symbol, target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, max_hold_bars=max_hold,
        session_allowed=session_allowed, spread_pips=spread_pips, lot_size=0.20,
        capital=100000.0, engine_mode="LightGBM ML Conviction",
        long_thresh=long_thr, short_thresh=short_thr,
        enable_breakeven=False, use_model3_gate=True, model3_threshold=m3_thr,
        enable_rolling_alpha_exit=enable_alpha_exit,
        ml_probs_custom=p_m1_full[:oos_start],
        m3_probs_long=p_m3_long_full[:oos_start],
        m3_probs_short=p_m3_short_full[:oos_start]
    )

    return {
        "Symbol": symbol,
        "Config": config_name,
        "Feats": len(feature_cols),
        "M1_OOS_AUC": round(m1_oos_auc, 4),
        "M1_HC_Acc%": round(hc_acc, 2),
        "M3_OOS_AUC": round(m3_oos_auc, 4),
        "IS_Trades": met_is.get("trades", 0),
        "IS_WR%": round(met_is.get("win_rate_pct", 0.0), 1),
        "IS_PF": round(met_is.get("profit_factor", 0.0), 2),
        "IS_Pips": round(met_is.get("total_pips", 0.0), 1),
        "OOS_Trades": met_oos.get("trades", 0),
        "OOS_WR%": round(met_oos.get("win_rate_pct", 0.0), 1),
        "OOS_PF": round(met_oos.get("profit_factor", 0.0), 2),
        "OOS_Pips": round(met_oos.get("total_pips", 0.0), 1),
        "OOS_Ret%": round(met_oos.get("net_return_pct", 0.0), 2),
        "OOS_MaxDD%": round(met_oos.get("max_dd_pct", 0.0), 2),
        "OOS_Sharpe": round(met_oos.get("sharpe", 0.0), 2),
    }


def main():
    t0 = time.time()
    universe = load_synchronized_multi_asset_universe()
    all_rows = []

    pair_settings = {
        "EURUSD": {"horizon": 10, "hl": 180, "sl": 1.5, "tp": 2.5, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52, "spread": 0.8},
        "GBPUSD": {"horizon": 8,  "hl": 180, "sl": 1.85, "tp": 2.85, "hold": 16, "l_thr": 0.55, "s_thr": 0.45, "m3_thr": 0.52, "spread": 1.0},
        "USDJPY": {"horizon": 8,  "hl": 180, "sl": 2.0, "tp": 2.8, "hold": 16, "l_thr": 0.56, "s_thr": 0.44, "m3_thr": 0.52, "spread": 0.9},
    }

    for sym in ["EURUSD", "GBPUSD", "USDJPY"]:
        print("\n" + "=" * 125)
        print(f"🔬 RUNNING STRICTLY CAUSAL WALK-FORWARD ABLATION & DIFFERENTIATION LAB: {sym}")
        print("=" * 125)

        cfg = pair_settings[sym]
        df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
        synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
        m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
        m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

        # Causal Production Baseline features (strictly lag_days=1)
        prod_df, prod_cols = get_causal_prod_baseline_features(df, sym)
        prod_prefixed = [f"prod_{c}" for c in prod_cols]
        prod_df.columns = prod_prefixed

        comb_df = pd.concat([feat_df, synth_df, prod_df], axis=1)

        horizon = cfg["horizon"]
        fwd_ret = df["close"].shift(-horizon) - df["close"]
        y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
        y_m1[np.isnan(fwd_ret)] = np.nan

        b0 = blocks["B0_BASE"]
        b1 = blocks["B1_DIFF1"]
        b2 = blocks["B2_DIFF2"]
        b3 = blocks["B3_ADV_QUANT"]

        # Feature Selection on In-Sample (first 60,000 bars) across full engineered pool
        full_engineered_pool = list(dict.fromkeys(b0 + synth_cols + b1 + b2 + b3))
        is_mask = (np.arange(len(df)) >= 300) & (np.arange(len(df)) < 59950) & ~np.isnan(y_m1)
        times = pd.to_datetime(df["time"], utc=True)
        d_days = (times.iloc[is_mask].max() - times.iloc[is_mask]).dt.total_seconds() / 86400.0
        w_is = np.exp(-np.log(2.0) * d_days / float(cfg["hl"])).values

        sel_clf = lgb.LGBMClassifier(
            n_estimators=220, learning_rate=0.03, max_depth=5, num_leaves=22,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.8,
            reg_alpha=1.0, reg_lambda=2.5, random_state=42, verbose=-1, n_jobs=-1
        )
        sel_clf.fit(comb_df.loc[is_mask, full_engineered_pool].values, y_m1[is_mask], sample_weight=w_is)
        imp_df = pd.DataFrame({
            "feature": full_engineered_pool,
            "gain": sel_clf.booster_.feature_importance(importance_type="gain"),
            "split": sel_clf.booster_.feature_importance(importance_type="split")
        }).sort_values("gain", ascending=False).reset_index(drop=True)
        imp_df["gain_pct"] = imp_df["gain"] / (imp_df["gain"].sum() + 1e-9) * 100.0

        print(f"\n[{sym}] Top 18 Engineered Features (IS 60k Bars Gain Ranking):")
        print(imp_df.head(18).to_string(index=False))

        top_35_pruned = imp_df.head(35)["feature"].tolist()
        # Also get top 20 purely new features (Intraday Synth Macro + Δ¹ + Δ² + B3 Adv Quant + Sweep Decay)
        new_candidates = synth_cols + b1 + b2 + b3 + ["sweep_high_decay", "sweep_low_decay", "csi_diff_1", "csi_diff_4", "csi_diff_16"]
        imp_new = imp_df[imp_df["feature"].isin(new_candidates)]
        top_20_new = imp_new.head(20)["feature"].tolist()

        configs = [
            ("1. C0_CAUSAL_PROD_BASELINE (Legacy M3)", prod_prefixed, False, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("2. C1_PROD_M1 + ORTHOGONAL_M3", prod_prefixed, True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("3. C2_BASE + INTRADAY_SYNTH_MACRO_CSI", list(dict.fromkeys(b0 + synth_cols[:10])), True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("4. C3_ADD_DIFF1_VELOCITY (Δ¹)", list(dict.fromkeys(b0 + synth_cols[:14] + b1)), True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("5. C4_ADD_DIFF2_ACCELERATION (Δ¹+Δ²)", list(dict.fromkeys(b0 + synth_cols + b1 + b2)), True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("6. C5_FULL_122_ENGINEERED_POOL", full_engineered_pool, True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("7. C6_PRUNED_TOP35_ALPHA_CHAMPION", top_35_pruned, True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("8. C7_CAUSAL_PROD + TOP20_DIFF_QUANT", list(dict.fromkeys(prod_prefixed + top_20_new)), True, cfg["l_thr"], cfg["s_thr"], cfg["m3_thr"], False),
            ("9. C8_CHAMPION + CALIBRATED_GATES_EXIT", list(dict.fromkeys(prod_prefixed + top_20_new)), True, cfg["l_thr"] + 0.01, cfg["s_thr"] - 0.01, cfg["m3_thr"] + 0.02, True),
        ]

        sess_win = MASTER_SESSION_WINDOWS.get("All Sessions (24/5 Global)")
        sym_rows = []
        for c_name, c_cols, use_ortho, l_t, s_t, m3_t, a_exit in configs:
            res = run_walk_forward_m1_m3_evaluation(
                df=df, X_df=comb_df, feature_cols=c_cols,
                m3_long_df=m3_l_df, m3_short_df=m3_s_df, m3_cols=m3_cols,
                y_m1=y_m1, symbol=sym, config_name=c_name,
                use_orthogonal_m3=use_ortho, horizon_m1=horizon,
                half_life_days=cfg["hl"], sl_atr_mult=cfg["sl"], tp_atr_mult=cfg["tp"],
                max_hold=cfg["hold"], long_thr=l_t, short_thr=s_t, m3_thr=m3_t,
                session_allowed=sess_win, spread_pips=cfg["spread"],
                enable_alpha_exit=a_exit
            )
            sym_rows.append(res)
            all_rows.append(res)

        res_df = pd.DataFrame(sym_rows)
        print(f"\n📊 [{sym}] WALK-FORWARD IN-SAMPLE (60k Bars) & BLIND OUT-OF-SAMPLE (40k Bars: May 2025 - Oct 2026):")
        disp_cols = [
            "Config", "Feats", "M1_OOS_AUC", "M1_HC_Acc%", "M3_OOS_AUC",
            "IS_PF", "IS_Pips", "OOS_Trades", "OOS_WR%", "OOS_PF", "OOS_Pips", "OOS_MaxDD%", "OOS_Sharpe"
        ]
        print(res_df[disp_cols].to_string(index=False))

    final_df = pd.DataFrame(all_rows)
    out_csv = PROJECT_ROOT / "research" / "alpha_lab_causal_walkforward_results.csv"
    final_df.to_csv(out_csv, index=False)
    print(f"\n✅ Saved complete Walk-Forward Ablation & Differentiation study to {out_csv} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
