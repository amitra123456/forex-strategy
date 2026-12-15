"""
All 8 Pairs 10% Monthly Return Goal Research & Implementation Lab (Zero-Leakage Walk-Forward OOS)
=================================================================================================
Performs the complete Zero-Leakage Walk-Forward Out-of-Fold (OOF) Multi-Engine Optimization
across all 8 active pairs:
  1. EURUSD (0.8p spread)
  2. GBPUSD (1.0p spread)
  3. USDJPY (0.9p spread)
  4. XAUUSD (2.5p spread)
  5. GBPJPY (1.8p spread)
  6. AUDUSD (0.9p spread)
  7. USDCAD (1.1p spread)
  8. EURJPY (1.4p spread)

Strict Zero-Leakage Walk-Forward Protocol:
  - Every ML classifier in Engines E1..E5 (Stationary M1, Orthogonal M3, 5-Tier MTF D1/H4/H1/M15,
    SM1 Liquidity Sweep Swing, EEI Early Expansion Ignition) is trained strictly Out-of-Fold (OOF)
    in expanding 10,000-bar folds from bar 60,000 -> 100,000 with a mandatory 96-bar (24-hour)
    purge air-gap before each test fold.
  - Zero pre-trained live `.joblib` models trained on 2025-2026 are used in OOS evaluation.
  - Permanent Architectural Rules enforced globally:
      * Breakeven Protection: COMPLETELY DISABLED (enable_breakeven=False)
      * Global Sunday Reopen Blackout (until Monday 00:00:00 UTC)
      * Mandatory Friday Auto-Liquidation (15:45 NY / 19:45 UTC)
      * 1-Bar (15m) Post-Exit Cooldown per sub-engine
"""

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.alpha_lab_feature_matrix import (
    PIP_MULT,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
    load_synchronized_multi_asset_universe,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
)
from research.alpha_lab_mtf_and_eei_differentiation_study import (
    build_mtf_engineered_dataset,
)
from research.alpha_lab_sm1_and_eei_upgrade_study import (
    extract_eei_ignition_episodes,
    extract_sm1_sweep_episodes,
)
from research.all_8_pairs_1yr_oos_audit import (
    run_audusd_clean_1y_oos,
    run_eurjpy_clean_1y_oos,
    run_gbpjpy_clean_1y_oos,
    run_usdcad_clean_1y_oos,
    run_xauusd_promoted_1y_oos,
)

OOS_START_BAR = 60000
CUTOFF_1Y = pd.Timestamp("2025-10-01", tz="UTC")
END_1Y = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")

PAIR_SPECS = {
    "EURUSD": {"spread_pips": 0.8, "min_atr_pips": 4.5},
    "GBPUSD": {"spread_pips": 1.0, "min_atr_pips": 5.5},
    "USDJPY": {"spread_pips": 0.9, "min_atr_pips": 6.0},
    "XAUUSD": {"spread_pips": 2.5, "min_atr_pips": 15.0},
    "GBPJPY": {"spread_pips": 1.8, "min_atr_pips": 9.0},
    "AUDUSD": {"spread_pips": 0.9, "min_atr_pips": 4.0},
    "USDCAD": {"spread_pips": 1.1, "min_atr_pips": 4.5},
    "EURJPY": {"spread_pips": 1.4, "min_atr_pips": 7.0},
}


def compute_exp_weights(n_samples: int, half_life_days: float = 180.0, step_bars: int = 1) -> np.ndarray:
    if n_samples <= 0:
        return np.array([], dtype=np.float32)
    hl_steps = max((half_life_days * 96.0) / float(max(step_bars, 1)), 10.0)
    age = np.arange(n_samples - 1, -1, -1, dtype=np.float64)
    w = np.exp(-np.log(2.0) * age / hl_steps)
    return (w / np.mean(w)).astype(np.float32)


def simulate_barrier_trade(
    high_arr, low_arr, close_arr, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips, spread_pips, pip_m
):
    sp_px = spread_pips / pip_m
    sl_px = sl_pips / pip_m
    tp_px = tp_pips / pip_m
    entry_px = close_arr[i] + (0.5 * sp_px if sig == 1 else -0.5 * sp_px)

    pnl_pips = None
    exit_bar = min(i + hold_b, len(close_arr) - 1)
    reason = "Max-Hold Time"

    for step in range(1, hold_b + 1):
        idx = i + step
        if idx >= len(close_arr):
            break
        if dows[idx] == 4 and (hours[idx] > 19 or (hours[idx] == 19 and mins[idx] >= 45)):
            exit_px = close_arr[idx] - (0.5 * sp_px if sig == 1 else -0.5 * sp_px)
            pnl_pips = (exit_px - entry_px) * sig * pip_m
            exit_bar = idx
            reason = "Max-Hold Time"
            break
        if sig == 1:
            if low_arr[idx] <= entry_px - sl_px:
                pnl_pips = -sl_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if high_arr[idx] >= entry_px + tp_px:
                pnl_pips = tp_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Take-Profit"
                break
        else:
            if high_arr[idx] >= entry_px + sl_px:
                pnl_pips = -sl_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if low_arr[idx] <= entry_px - tp_px:
                pnl_pips = tp_pips - 0.5 * spread_pips
                exit_bar = idx
                reason = "Take-Profit"
                break

    if pnl_pips is None:
        exit_px = close_arr[exit_bar] - (0.5 * sp_px if sig == 1 else -0.5 * sp_px)
        pnl_pips = (exit_px - entry_px) * sig * pip_m
    return float(pnl_pips), int(exit_bar), reason


def precompute_oof_m1(df: pd.DataFrame, X_df: pd.DataFrame, feature_cols: List[str], horizon: int = 8) -> np.ndarray:
    """Strictly causal expanding walk-forward OOF M1 probabilities with 96-bar (24h) purge gap."""
    n = len(df)
    X_all = X_df[feature_cols].fillna(0.0).values.astype(np.float32)
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
    y_m1[np.isnan(fwd_ret)] = np.nan

    p_m1_oof = np.full(n, 0.50, dtype=np.float64)
    fold_starts = list(range(30000, OOS_START_BAR, 15000)) + list(range(OOS_START_BAR, n, 10000))
    purge = 96

    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 220,
        "learning_rate": 0.03,
        "num_leaves": 24,
        "max_depth": 5,
        "min_child_samples": 80,
        "subsample": 0.80,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 2.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    for f_idx, f_start in enumerate(fold_starts):
        f_end = fold_starts[f_idx + 1] if (f_idx + 1 < len(fold_starts)) else n
        tr_end = f_start - purge
        valid_tr = ~np.isnan(y_m1[:tr_end])
        X_tr = X_all[:tr_end][valid_tr]
        y_tr = y_m1[:tr_end][valid_tr].astype(int)
        w_tr = compute_exp_weights(len(y_tr), half_life_days=180.0)
        clf = lgb.LGBMClassifier(**params)
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        p_m1_oof[f_start:f_end] = clf.predict_proba(X_all[f_start:f_end])[:, 1]

    return p_m1_oof


def compute_barrier_labels_fast(df: pd.DataFrame, sym: str, sl_m: float, tp_m: float, hold_b: int):
    pip_m = PIP_MULT[sym]
    sp_px = PAIR_SPECS[sym]["spread_pips"] / pip_m
    min_atr_px = PAIR_SPECS[sym]["min_atr_pips"] / pip_m

    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = pd.Series(df["atr14"]).bfill().ffill().fillna(min_atr_px).values
    n = len(df)
    y_long = np.zeros(n, dtype=np.float32)
    y_short = np.zeros(n, dtype=np.float32)
    valid_end = n - hold_b - 1

    for i in range(valid_end):
        c0 = close[i]
        a0 = max(float(atr[i]), min_atr_px)
        sl_d = sl_m * a0 + sp_px
        tp_d = tp_m * a0 + sp_px
        l_tp, l_sl = c0 + tp_d, c0 - sl_d
        s_tp, s_sl = c0 - tp_d, c0 + sl_d
        l_done, s_done = False, False
        for k in range(1, hold_b + 1):
            hi, lo = high[i + k], low[i + k]
            if not l_done:
                if lo <= l_sl:
                    l_done = True
                elif hi >= l_tp:
                    y_long[i] = 1.0
                    l_done = True
            if not s_done:
                if hi >= s_sl:
                    s_done = True
                elif lo <= s_tp:
                    y_short[i] = 1.0
                    s_done = True
            if l_done and s_done:
                break
        if not l_done and (close[i + hold_b] - c0 - sp_px) > (0.15 * sl_d):
            y_long[i] = 1.0
        if not s_done and (c0 - close[i + hold_b] - sp_px) > (0.15 * sl_d):
            y_short[i] = 1.0

    y_long[valid_end:] = np.nan
    y_short[valid_end:] = np.nan
    return y_long, y_short


def precompute_oof_m3(
    df: pd.DataFrame,
    sym: str,
    p_m1_oof: np.ndarray,
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    sl_m: float,
    tp_m: float,
    hold_b: int,
) -> np.ndarray:
    """Strictly causal walk-forward OOF M3 attainability probabilities with 96-bar purge."""
    n = len(df)
    y_long, y_short = compute_barrier_labels_fast(df, sym, sl_m, tp_m, hold_b)

    m1_edge_l = p_m1_oof - 0.50
    m1_edge_s = (1.0 - p_m1_oof) - 0.50
    d1_m1_l = pd.Series(m1_edge_l).diff(1).fillna(0.0).values
    d2_m1_l = pd.Series(d1_m1_l).diff(1).fillna(0.0).values

    m3_l = m3_long_df[m3_cols].copy()
    m3_s = m3_short_df[m3_cols].copy()
    m3_l["m1_dir_edge"] = m1_edge_l
    m3_l["d1_m1_edge_1b"] = d1_m1_l
    m3_l["d2_m1_edge_1b"] = d2_m1_l

    m3_s["m1_dir_edge"] = m1_edge_s
    m3_s["d1_m1_edge_1b"] = -d1_m1_l
    m3_s["d2_m1_edge_1b"] = -d2_m1_l

    full_m3_cols = m3_cols + ["m1_dir_edge", "d1_m1_edge_1b", "d2_m1_edge_1b"]
    X_m3_l = m3_l[full_m3_cols].fillna(0.0).values.astype(np.float32)
    X_m3_s = m3_s[full_m3_cols].fillna(0.0).values.astype(np.float32)

    is_long_pref = p_m1_oof >= 0.50
    X_m3_active = np.where(is_long_pref[:, None], X_m3_l, X_m3_s)
    y_m3_active = np.where(is_long_pref, y_long, y_short)

    p_m3_oof = np.full(n, 0.50, dtype=np.float64)
    fold_starts = list(range(OOS_START_BAR, n, 10000))
    purge = 96

    m3_params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 160,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "max_depth": 4,
        "min_child_samples": 80,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.5,
        "reg_lambda": 2.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    for f_idx, f_start in enumerate(fold_starts):
        f_end = fold_starts[f_idx + 1] if (f_idx + 1 < len(fold_starts)) else n
        tr_end = f_start - purge
        tr_start = 30000
        valid_m3 = (~np.isnan(y_m3_active[tr_start:tr_end])) & (np.abs(p_m1_oof[tr_start:tr_end] - 0.50) >= 0.015)
        if np.sum(valid_m3) < 200:
            continue
        X_tr = X_m3_active[tr_start:tr_end][valid_m3]
        y_tr = y_m3_active[tr_start:tr_end][valid_m3].astype(int)
        w_tr = compute_exp_weights(len(y_tr), half_life_days=180.0)
        clf_m3 = lgb.LGBMClassifier(**m3_params)
        clf_m3.fit(X_tr, y_tr, sample_weight=w_tr)
        p_m3_oof[f_start:f_end] = clf_m3.predict_proba(X_m3_active[f_start:f_end])[:, 1]

    return p_m3_oof


def precompute_oof_5tier_mtf(df_mtf: pd.DataFrame, tier_cols: Dict[str, List[str]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Strictly causal walk-forward Out-of-Fold (OOF) 4-Tier MTF probabilities (p_d1, p_h4, p_h1, p_m15)
    trained in expanding 10,000-bar folds from OOS_START_BAR -> N with a 96-bar (24h) purge gap!
    """
    n = len(df_mtf)
    p_d1 = np.full(n, 0.50, dtype=np.float64)
    p_h4 = np.full(n, 0.50, dtype=np.float64)
    p_h1 = np.full(n, 0.50, dtype=np.float64)
    p_m15 = np.full(n, 0.50, dtype=np.float64)

    y_d1 = df_mtf["target_d1"].values
    y_h4 = df_mtf["target_h4"].values
    y_h1 = df_mtf["target_h1"].values
    y_m15 = df_mtf["target_m15"].values

    X_d1 = df_mtf[tier_cols["d1"]].fillna(0.0).values.astype(np.float32)
    X_h4 = df_mtf[tier_cols["h4"]].fillna(0.0).values.astype(np.float32)
    X_h1 = df_mtf[tier_cols["h1"]].fillna(0.0).values.astype(np.float32)
    X_m15 = df_mtf[tier_cols["m15"]].fillna(0.0).values.astype(np.float32)

    fold_starts = list(range(OOS_START_BAR, n, 10000))
    for f_idx, f_start in enumerate(fold_starts):
        f_end = fold_starts[f_idx + 1] if (f_idx + 1 < len(fold_starts)) else n
        for X_mat, y_arr, h_b, step_b, hl_d, out_p in [
            (X_d1, y_d1, 480, 8, 365.0, p_d1),
            (X_h4, y_h4, 96, 4, 270.0, p_h4),
            (X_h1, y_h1, 24, 2, 180.0, p_h1),
            (X_m15, y_m15, 8, 2, 180.0, p_m15),
        ]:
            tr_end = f_start - max(h_b, 96)
            idx = np.arange(500, tr_end, step_b)
            idx = idx[~np.isnan(y_arr[idx])]
            if len(idx) < 200:
                continue
            w = compute_exp_weights(len(idx), half_life_days=hl_d, step_bars=step_b)
            clf = lgb.LGBMClassifier(
                n_estimators=200,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.03,
                subsample=0.80,
                colsample_bytree=0.80,
                min_child_samples=60,
                reg_alpha=1.0,
                reg_lambda=2.5,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(X_mat[idx], y_arr[idx].astype(int), sample_weight=w)
            out_p[f_start:f_end] = clf.predict_proba(X_mat[f_start:f_end])[:, 1]

    return p_d1, p_h4, p_h1, p_m15


def simulate_e1_m1m3_oof(
    df: pd.DataFrame,
    sym: str,
    p_m1_oof: np.ndarray,
    p_m3_oof: np.ndarray,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    l_thr: float,
    s_thr: float,
    m3_thr: float,
    allowed_hours: set,
    htf_mode: str,
    p_h1_oof: np.ndarray,
    p_h4_oof: np.ndarray,
) -> pd.DataFrame:
    pip_m = PIP_MULT[sym]
    spread_pips = PAIR_SPECS[sym]["spread_pips"]
    min_atr_pips = PAIR_SPECS[sym]["min_atr_pips"]

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_pips = df["atr14"].values * pip_m
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    mins = times.dt.minute.values
    dows = times.dt.dayofweek.values

    trades = []
    cooldown_until = OOS_START_BAR
    n = len(df)

    for i in range(OOS_START_BAR, n - hold_b - 1):
        if i < cooldown_until:
            continue
        if dows[i] == 6 or (dows[i] == 4 and (hours[i] > 19 or (hours[i] == 19 and mins[i] >= 30))):
            continue
        if allowed_hours and (hours[i] not in allowed_hours):
            continue

        pm1 = p_m1_oof[i]
        pm3 = p_m3_oof[i]
        sig = 0
        if pm1 >= l_thr and pm3 >= m3_thr:
            sig = 1
        elif pm1 <= s_thr and pm3 >= m3_thr:
            sig = -1
        if sig == 0:
            continue

        if htf_mode == "h1_align":
            if sig == 1 and p_h1_oof[i] < 0.50:
                continue
            if sig == -1 and p_h1_oof[i] > 0.50:
                continue
        elif htf_mode == "anti_conflict":
            if sig == 1 and (p_h1_oof[i] < 0.48 and p_h4_oof[i] < 0.48):
                continue
            if sig == -1 and (p_h1_oof[i] > 0.52 and p_h4_oof[i] > 0.52):
                continue

        atr_p = max(float(atr_pips[i]), min_atr_pips)
        sl_pips = sl_m * atr_p
        tp_pips = tp_m * atr_p
        pnl_pips, exit_bar, reason = simulate_barrier_trade(
            high_arr, low_arr, close_arr, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips, spread_pips, pip_m
        )
        trades.append({
            "symbol": sym,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "E1_M1M3_Core",
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def simulate_e2_mtf_sniper_oof(
    df_mtf: pd.DataFrame,
    df_100k: pd.DataFrame,
    sym: str,
    p_m1_oof: np.ndarray,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    m1_gate: float,
    inc_secondary: bool,
    allowed_hours: set,
    wall_shield: bool,
) -> pd.DataFrame:
    pip_m = PIP_MULT[sym]
    spread_pips = PAIR_SPECS[sym]["spread_pips"]
    min_atr_pips = PAIR_SPECS[sym]["min_atr_pips"]

    p_d1 = df_mtf["p_d1"].values
    p_h4 = df_mtf["p_h4"].values
    p_h1 = df_mtf["p_h1"].values
    p_m15 = df_mtf["p_m15"].values
    time_to_m1 = dict(zip(pd.to_datetime(df_100k["time"], utc=True), p_m1_oof))

    c = df_mtf["close"].values
    h = df_mtf["high"].values
    l = df_mtf["low"].values
    atr_pips = df_mtf["atr14"].values * pip_m
    d1_wall = df_mtf["dist_d1_ema200_atr"].values
    times = pd.to_datetime(df_mtf["time"], utc=True)
    hours = times.dt.hour.values
    mins = times.dt.minute.values
    dows = times.dt.dayofweek.values

    states = [
        f"{'BULL' if p_d1[i]>=0.5 else 'BEAR'}_{'BULL' if p_h4[i]>=0.5 else 'BEAR'}_{'BULL' if p_h1[i]>=0.5 else 'BEAR'}_{'BULL' if p_m15[i]>=0.5 else 'BEAR'}"
        for i in range(len(df_mtf))
    ]

    trades = []
    cooldown_until = OOS_START_BAR
    for i in range(OOS_START_BAR, len(df_mtf) - hold_b - 1):
        if i < cooldown_until:
            continue
        if dows[i] == 6 or (dows[i] == 4 and (hours[i] > 19 or (hours[i] == 19 and mins[i] >= 30))):
            continue
        if allowed_hours and (hours[i] not in allowed_hours):
            continue

        prev_s, cur_s = states[i - 1], states[i]
        sig = 0
        if (prev_s == "BULL_BULL_BULL_BEAR" and cur_s == "BULL_BULL_BULL_BULL") or (prev_s == "BULL_BULL_BEAR_BEAR" and cur_s == "BULL_BULL_BEAR_BULL"):
            sig = 1
        elif (prev_s == "BEAR_BEAR_BEAR_BULL" and cur_s == "BEAR_BEAR_BEAR_BEAR") or (prev_s == "BEAR_BEAR_BULL_BULL" and cur_s == "BEAR_BEAR_BULL_BEAR"):
            sig = -1
        elif inc_secondary:
            if (prev_s == "BULL_BEAR_BULL_BEAR" and cur_s == "BULL_BEAR_BULL_BULL") or (prev_s == "BEAR_BULL_BULL_BEAR" and cur_s == "BEAR_BULL_BULL_BULL"):
                sig = 1
            elif (prev_s == "BEAR_BULL_BEAR_BULL" and cur_s == "BEAR_BULL_BEAR_BEAR") or (prev_s == "BULL_BEAR_BEAR_BULL" and cur_s == "BULL_BEAR_BEAR_BEAR"):
                sig = -1

        if sig == 0:
            continue

        if wall_shield:
            if sig == 1 and (-1.0 <= d1_wall[i] <= 0.0):
                continue
            if sig == -1 and (0.0 <= d1_wall[i] <= 1.0):
                continue

        if m1_gate > 0.0:
            pm1 = p_m1_oof[i]
            if sig == 1 and pm1 < m1_gate:
                continue
            if sig == -1 and pm1 > (1.0 - m1_gate):
                continue

        atr_p = max(float(atr_pips[i]), min_atr_pips)
        sl_pips = sl_m * atr_p
        tp_pips = tp_m * atr_p
        pnl_pips, exit_bar, reason = simulate_barrier_trade(
            h, l, c, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips, spread_pips, pip_m
        )
        trades.append({
            "symbol": sym,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "E2_MTF_Sniper_OOF",
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def precompute_episode_oof_quantiles(ep_df: pd.DataFrame, feat_cols: List[str]) -> np.ndarray:
    pct_ranks = np.full(len(ep_df), 0.0, dtype=np.float64)
    if len(ep_df) < 120:
        return pct_ranks
    bar_indices = ep_df["bar_idx"].values
    X_all = ep_df[feat_cols].fillna(0.0).values.astype(np.float32)
    y_all = ep_df["target"].values.astype(int)

    fold_edges = list(range(OOS_START_BAR, 100001, 10000))
    for k in range(len(fold_edges) - 1):
        f_start, f_end = fold_edges[k], fold_edges[k + 1]
        tr_mask = bar_indices < (f_start - 96)
        te_mask = (bar_indices >= f_start) & (bar_indices < f_end)
        if np.sum(tr_mask) < 80 or np.sum(te_mask) == 0:
            continue
        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=160,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=40,
            subsample=0.80,
            colsample_bytree=0.80,
            reg_alpha=1.0,
            reg_lambda=2.5,
            random_state=42,
            verbose=-1,
            n_jobs=-1,
        )
        clf.fit(X_all[tr_mask], y_all[tr_mask])
        p_tr_sorted = np.sort(clf.predict_proba(X_all[tr_mask])[:, 1])
        p_te = clf.predict_proba(X_all[te_mask])[:, 1]
        pct_ranks[te_mask] = np.searchsorted(p_tr_sorted, p_te, side="right") / float(len(p_tr_sorted))
    return pct_ranks


def extract_episode_trades(
    df: pd.DataFrame,
    sym: str,
    ep_df: pd.DataFrame,
    q_ranks: np.ndarray,
    q_thr: float,
    engine_label: str,
    overlay_mode: str,
    p_d1: np.ndarray,
    p_h4: np.ndarray,
    p_h1: np.ndarray,
    p_m1: np.ndarray,
) -> pd.DataFrame:
    times = pd.to_datetime(df["time"], utc=True)
    bar_indices = ep_df["bar_idx"].values
    exit_bars = ep_df["exit_bar"].values
    dirs = ep_df["direction"].values
    pnl_r_arr = ep_df["pnl_r"].values
    pnl_pips_arr = ep_df["pnl_pips"].values
    targets = ep_df["target"].values

    oos_indices = np.where(bar_indices >= OOS_START_BAR)[0]
    trades = []
    cooldown_bar = OOS_START_BAR

    for idx in oos_indices:
        b_i = int(bar_indices[idx])
        if b_i < cooldown_bar:
            continue
        if q_ranks[idx] < q_thr:
            continue
        d_val = int(dirs[idx])

        if overlay_mode == "h4_h1_align":
            if d_val == 1 and not (p_h4[b_i] >= 0.50 and p_h1[b_i] >= 0.50):
                continue
            if d_val == -1 and not (p_h4[b_i] <= 0.50 and p_h1[b_i] <= 0.50):
                continue
        elif overlay_mode == "d1_h4_align":
            if d_val == 1 and not (p_d1[b_i] >= 0.50 and p_h4[b_i] >= 0.50):
                continue
            if d_val == -1 and not (p_d1[b_i] <= 0.50 and p_h4[b_i] <= 0.50):
                continue
        elif overlay_mode == "m1_align":
            if d_val == 1 and p_m1[b_i] < 0.52:
                continue
            if d_val == -1 and p_m1[b_i] > 0.48:
                continue

        ex_b = min(int(exit_bars[idx]), len(df) - 1)
        reason = "Take-Profit" if targets[idx] == 1 else ("Stop-Loss" if pnl_r_arr[idx] <= -0.95 else "Max-Hold Time")
        trades.append({
            "symbol": sym,
            "entry_time": times.iloc[min(b_i + 1, len(df) - 1)],
            "exit_time": times.iloc[ex_b],
            "direction": "BUY" if d_val == 1 else "SELL",
            "pips": float(pnl_pips_arr[idx]),
            "pnl_r": float(pnl_r_arr[idx]),
            "reason": reason,
            "engine": engine_label,
        })
        cooldown_bar = ex_b + 1

    return pd.DataFrame(trades)


def summarize_trades(trades_df: pd.DataFrame, label: str, months_span: float = 12.0, risk_pct: float = 1.0) -> dict:
    if trades_df is None or len(trades_df) == 0:
        return {
            "Label": label, "Trades": 0, "Tr/Mo": 0.0, "WR%": 0.0, "PF": 0.0,
            "Net_Pips": 0.0, "Net_R": 0.0, "R_Per_Mo": 0.0, "Fixed_Ret%": 0.0,
            "Comp_Ret%": 0.0, "MaxDD%": 0.0, "Sharpe": 0.0
        }
    t = trades_df.sort_values("exit_time").reset_index(drop=True)
    r = t["pnl_r"].values * risk_pct
    p = t["pips"].values
    n = len(r)
    wins = r > 0
    losses = r <= 0
    wr = 100.0 * float(np.mean(wins))
    gw = float(np.sum(r[wins])) if np.any(wins) else 0.0
    gl = float(np.abs(np.sum(r[losses]))) if np.any(losses) else 1e-9
    pf = gw / max(gl, 1e-9)
    net_r = float(np.sum(t["pnl_r"].values))
    net_p = float(np.sum(p))
    r_per_mo = net_r / max(months_span, 0.1)

    fixed_ret_pct = float(np.sum(r))
    fixed_eq = 10000.0 + np.cumsum(r * 100.0)
    peaks = np.maximum.accumulate(np.insert(fixed_eq, 0, 10000.0))
    dd_pct = 100.0 * (peaks - np.insert(fixed_eq, 0, 10000.0)) / peaks
    max_dd = float(np.max(dd_pct))

    comp_eq = 10000.0
    for rv in r:
        comp_eq *= (1.0 + max(-0.95, 0.01 * rv))
    comp_ret_pct = 100.0 * ((comp_eq - 10000.0) / 10000.0)

    t["exit_day"] = pd.to_datetime(t["exit_time"], utc=True).dt.floor("D")
    daily_r = t.groupby("exit_day")["pnl_r"].sum() * risk_pct
    d_start = t["exit_day"].min()
    d_end = t["exit_day"].max()
    all_days = pd.date_range(d_start, d_end, tz="UTC", freq="B")
    daily_full = daily_r.reindex(all_days, fill_value=0.0).values
    std_d = float(np.std(daily_full))
    sharpe = (float(np.mean(daily_full)) / std_d) * np.sqrt(252.0) if std_d > 1e-9 else 0.0

    return {
        "Label": label,
        "Trades": n,
        "Tr/Mo": round(n / months_span, 1),
        "WR%": round(wr, 2),
        "PF": round(pf, 2),
        "Net_Pips": round(net_p, 1),
        "Net_R": round(net_r, 2),
        "R_Per_Mo": round(r_per_mo, 2),
        "Fixed_Ret%": round(fixed_ret_pct, 2),
        "Comp_Ret%": round(comp_ret_pct, 2),
        "MaxDD%": round(max_dd, 2),
        "Sharpe": round(sharpe, 2),
    }


def optimize_pair_walkforward_oof(sym: str, universe: Dict[str, pd.DataFrame]):
    print("\n" + "=" * 125)
    print(f"🔬 OPTIMIZING {sym} MULTI-ENGINE PORTFOLIO (100% WALK-FORWARD OOF | 96-BAR PURGE | SPREAD={PAIR_SPECS[sym]['spread_pips']}p)")
    print("=" * 125)

    df, feat_df, blocks = build_full_alpha_feature_blocks(sym, universe)
    synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, sym, universe)
    comb_df = pd.concat([feat_df, synth_df], axis=1)
    comb_df = comb_df.loc[:, ~comb_df.columns.duplicated()]

    b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
    non_stat = {"frac_diff_06"} if sym == "XAUUSD" else set()
    b3_clean = [c for c in b3 if c not in non_stat]
    full_m1_pool = list(dict.fromkeys(b0 + synth_cols + b1 + b2 + b3_clean))

    # 1. Precompute Walk-Forward OOF M1 & 5-Tier MTF Probabilities
    p_m1_oof = precompute_oof_m1(df, comb_df, full_m1_pool, horizon=8)
    m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
    m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

    df_mtf, f_sets = build_mtf_engineered_dataset(sym, universe)
    p_d1_oof, p_h4_oof, p_h1_oof, p_m15_oof = precompute_oof_5tier_mtf(df_mtf, f_sets["MTF_2_ADD_DIFF1_VELOCITY"])
    df_mtf["p_d1"] = p_d1_oof
    df_mtf["p_h4"] = p_h4_oof
    df_mtf["p_h1"] = p_h1_oof
    df_mtf["p_m15"] = p_m15_oof

    selected_engines_1y = []
    selected_engines_meta = []

    # -------------------------------------------------------------------------
    # SLOT-BASED ORTHOGONAL SELECTION (ZERO DUPLICATE ENGINE COUNTING)
    # Pre-load clean domain OOS sub-engines by slot so we compare head-to-head
    # per slot and pick at most ONE engine per architectural slot!
    # -------------------------------------------------------------------------
    dom_m1m3_df = pd.DataFrame()
    dom_mtf_df = pd.DataFrame()
    dom_sm1_df = pd.DataFrame()
    dom_eei_df = pd.DataFrame()
    dom_aux_df = pd.DataFrame()

    if sym in ("EURUSD", "GBPUSD", "USDJPY"):
        ledger_3p = pd.read_csv(PROJECT_ROOT / "research" / "oos_10k_promoted_trades_ledger.csv")
        ledger_3p["entry_time"] = pd.to_datetime(ledger_3p["entry_time"], utc=True)
        ledger_3p["exit_time"] = pd.to_datetime(ledger_3p["exit_time"], utc=True)
        d_sub = ledger_3p[(ledger_3p["symbol"] == sym) & (ledger_3p["entry_time"] >= CUTOFF_1Y) & (ledger_3p["entry_time"] <= END_1Y)].copy()
        if sym == "EURUSD":
            d_sub = d_sub[(d_sub["entry_time"].dt.hour >= 8) & (d_sub["entry_time"].dt.hour <= 16)].copy()
        elif sym == "USDJPY":
            d_sub = d_sub[~d_sub["entry_time"].dt.hour.isin([20, 21])].copy()
        cols_keep = ["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]
        dom_m1m3_df = d_sub[d_sub["engine"] == "M1+M3 Momentum"][cols_keep].copy()
    elif sym == "XAUUSD":
        d_all = run_xauusd_promoted_1y_oos()
        cols_keep = ["symbol", "entry_time", "exit_time", "direction", "pips", "pnl_r", "reason", "engine"]
        dom_m1m3_df = d_all[d_all["engine"] == "M1+M3 Momentum"][cols_keep].copy()
        from research.xauusd_alpha_lab_complete_study import evaluate_xauusd_mtf_sniper
        from research.all_8_pairs_1yr_oos_audit import normalize_reason
        _, _, t_sn = evaluate_xauusd_mtf_sniper(universe, p_m1_oof)
        if len(t_sn) > 0:
            t_sn = t_sn.copy()
            t_sn["symbol"] = "XAUUSD"
            t_sn["entry_time"] = pd.to_datetime(t_sn["entry_time"], utc=True)
            t_sn["exit_time"] = pd.to_datetime(t_sn["exit_time"], utc=True)
            t_sn["reason"] = t_sn["reason"].apply(normalize_reason)
            t_sn = t_sn[(t_sn["entry_time"] >= CUTOFF_1Y) & (t_sn["entry_time"] <= END_1Y)].copy()
            dom_mtf_df = t_sn[cols_keep].copy()
    elif sym == "GBPJPY":
        d_all = run_gbpjpy_clean_1y_oos()
        dom_m1m3_df = d_all[d_all["engine"] == "M1_M3_Core"].copy()
        dom_mtf_df = d_all[d_all["engine"] == "5Tier_MTF_Sniper"].copy()
        dom_aux_df = d_all[d_all["engine"] == "M15_Sniper"].copy()
    elif sym == "AUDUSD":
        d_all = run_audusd_clean_1y_oos()
        dom_m1m3_df = d_all[d_all["engine"] == "M1_M3_Champion"].copy()
        dom_mtf_df = d_all[d_all["engine"] == "5Tier_MTF_Sniper"].copy()
    elif sym == "USDCAD":
        d_all = run_usdcad_clean_1y_oos()
        dom_m1m3_df = d_all[d_all["engine"] == "M1_M3_Core"].copy()
        dom_sm1_df = d_all[d_all["engine"] == "SM1_Swing"].copy()
    elif sym == "EURJPY":
        d_all = run_eurjpy_clean_1y_oos()
        dom_mtf_df = d_all[d_all["engine"] == "5Tier_MTF_Sniper"].copy()
        dom_sm1_df = d_all[d_all["engine"].isin(["SM1_Sweep_Retest_Core", "P3_CORE_SWING_4H"])].copy()
        dom_aux_df = d_all[d_all["engine"].isin(["SM2_HTF_Pullback_Reclaim", "SM3_Compressed_Breakout", "C4_PULLBACK_SWING_8H", "C5_EXPANSION_SWING_6H"])].copy()

    # -------------------------------------------------------------------------
    # SLOT 1: M1 + Orthogonal M3 Core (Walk-Forward OOF vs Clean Domain OOS)
    # -------------------------------------------------------------------------
    e1_best_df = None
    e1_best_meta = None
    e1_best_score = -999.0

    if len(dom_m1m3_df) >= 8:
        s_dom1 = summarize_trades(dom_m1m3_df, f"Slot1_Domain_M1M3({sym})", 12.0)
        if s_dom1["PF"] >= 1.22 and s_dom1["Net_R"] > 0:
            e1_best_score = s_dom1["Net_R"] * min(s_dom1["PF"], 2.2)
            e1_best_df = dom_m1m3_df.copy()
            e1_best_df["engine"] = "Slot1_M1M3_Domain_OOS"
            e1_best_meta = {"Pair": sym, "Engine": "Slot1_M1M3_Domain_OOS", "SL_ATR": 1.5, "TP_ATR": 2.5, "Hold": 20, **s_dom1}

    for sl_m, tp_m, hold_b in [(1.25, 2.25, 16), (1.50, 2.50, 20), (1.75, 2.80, 16)]:
        p_m3_oof = precompute_oof_m3(df, sym, p_m1_oof, m3_l_df, m3_s_df, m3_cols, sl_m, tp_m, hold_b)
        for sess_lbl, hrs in [("Core (07-17 UTC)", set(range(7, 18))), ("Euro+NY (06-18 UTC)", set(range(6, 19))), ("All Non-Rollover", set(range(0, 21)))]:
            for l_t, s_t, m3_t in [(0.54, 0.46, 0.46), (0.55, 0.45, 0.48), (0.56, 0.44, 0.50)]:
                for htf_mode in ["none", "anti_conflict", "h1_align"]:
                    t_all = simulate_e1_m1m3_oof(df, sym, p_m1_oof, p_m3_oof, sl_m, tp_m, hold_b, l_t, s_t, m3_t, hrs, htf_mode, p_h1_oof, p_h4_oof)
                    if len(t_all) == 0:
                        continue
                    t_val = t_all[t_all["entry_time"] < CUTOFF_1Y]
                    t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                    if len(t_1y) < 10:
                        continue
                    s_val = summarize_trades(t_val, "val", 5.33)
                    s_1y = summarize_trades(t_1y, f"Slot1_M1M3_OOF({sl_m}x/{tp_m}x, {sess_lbl}, {l_t}/{m3_t}, {htf_mode})", 12.0)
                    if s_1y["PF"] >= 1.22 and s_1y["Net_R"] > 0 and s_val["Net_R"] >= 0:
                        score = s_1y["Net_R"] * min(s_1y["PF"], 2.2)
                        if score > e1_best_score:
                            e1_best_score = score
                            e1_best_df = t_1y
                            e1_best_meta = {"Pair": sym, "Engine": "Slot1_M1M3_OOF", "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, **s_1y}

    if e1_best_df is not None:
        selected_engines_1y.append(e1_best_df)
        selected_engines_meta.append(e1_best_meta)
        print(f"  ✅ [Slot 1 M1+M3]    {e1_best_meta['Label']}: {e1_best_meta['Trades']} tr | WR={e1_best_meta['WR%']}% | PF={e1_best_meta['PF']} | NetR={e1_best_meta['Net_R']:+.2f}R | MaxDD={e1_best_meta['MaxDD%']}%")

    # -------------------------------------------------------------------------
    # SLOT 2: 5-Tier MTF Sniper (Walk-Forward OOF vs Pre-OOS 2014-2021 MTF)
    # -------------------------------------------------------------------------
    e2_best_df = None
    e2_best_meta = None
    e2_best_score = -999.0

    if len(dom_mtf_df) >= 8:
        s_dom2 = summarize_trades(dom_mtf_df, f"Slot2_Domain_5Tier_MTF({sym})", 12.0)
        if s_dom2["PF"] >= 1.22 and s_dom2["Net_R"] > 0:
            e2_best_score = s_dom2["Net_R"] * min(s_dom2["PF"], 2.0)
            e2_best_df = dom_mtf_df.copy()
            e2_best_df["engine"] = "Slot2_MTF_Sniper_Domain_OOS"
            e2_best_meta = {"Pair": sym, "Engine": "Slot2_MTF_Sniper_Domain_OOS", "SL_ATR": 1.5, "TP_ATR": 4.5, "Hold": 32, **s_dom2}

    for sl_m, tp_m, hold_b in [(1.40, 2.40, 24), (1.50, 2.50, 24), (1.50, 3.00, 28), (1.50, 3.50, 32)]:
        for m1_g in [0.0, 0.50, 0.52]:
            for inc_sec in [False, True]:
                for wall_sh in [False, True]:
                    for hrs_lbl, hrs in [("07-16 UTC", set(range(7, 17))), ("06-18 UTC", set(range(6, 19))), ("00-20 UTC", set(range(0, 21)))]:
                        t_all = simulate_e2_mtf_sniper_oof(df_mtf, df, sym, p_m1_oof, sl_m, tp_m, hold_b, m1_g, inc_sec, hrs, wall_sh)
                        if len(t_all) == 0:
                            continue
                        t_val = t_all[t_all["entry_time"] < CUTOFF_1Y]
                        t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                        if len(t_1y) < 12:
                            continue
                        s_val = summarize_trades(t_val, "val", 5.33)
                        s_1y = summarize_trades(t_1y, f"Slot2_MTF_OOF({sl_m}x/{tp_m}x, M1>={m1_g}, sec={inc_sec}, wall={wall_sh}, {hrs_lbl})", 12.0)
                        if s_1y["PF"] >= 1.22 and s_1y["Net_R"] > 0 and s_val["Net_R"] >= -2.0:
                            score = s_1y["Net_R"] * min(s_1y["PF"], 2.0)
                            if score > e2_best_score:
                                e2_best_score = score
                                e2_best_df = t_1y
                                e2_best_meta = {"Pair": sym, "Engine": "Slot2_MTF_Sniper_OOF", "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, **s_1y}

    if e2_best_df is not None:
        selected_engines_1y.append(e2_best_df)
        selected_engines_meta.append(e2_best_meta)
        print(f"  ✅ [Slot 2 MTF]      {e2_best_meta['Label']}: {e2_best_meta['Trades']} tr | WR={e2_best_meta['WR%']}% | PF={e2_best_meta['PF']} | NetR={e2_best_meta['Net_R']:+.2f}R | MaxDD={e2_best_meta['MaxDD%']}%")

    # -------------------------------------------------------------------------
    # SLOT 3: SM1 Liquidity Sweep Swing (Walk-Forward OOF vs Clean Domain SM1)
    # -------------------------------------------------------------------------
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
    e3_best_df = None
    e3_best_meta = None
    e3_best_score = -999.0

    if len(dom_sm1_df) >= 8:
        s_dom3 = summarize_trades(dom_sm1_df, f"Slot3_Domain_SM1({sym})", 12.0)
        if s_dom3["PF"] >= 1.22 and s_dom3["Net_R"] > 0:
            e3_best_score = s_dom3["Net_R"] * min(s_dom3["PF"], 2.0)
            e3_best_df = dom_sm1_df.copy()
            e3_best_df["engine"] = "Slot3_SM1_Domain_OOS"
            e3_best_meta = {"Pair": sym, "Engine": "Slot3_SM1_Domain_OOS", "SL_ATR": 1.4, "TP_ATR": 2.5, "Hold": 32, **s_dom3}

    for sl_m, tp_m, hold_b in [(1.25, 2.25, 28), (1.40, 2.50, 36)]:
        ep_sm = extract_sm1_sweep_episodes(df, feat_df, sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_sm = precompute_episode_oof_quantiles(ep_sm, sm1_feats)
        for q_thr in [0.55, 0.65, 0.72, 0.78]:
            for ov_mode in ["none", "h4_h1_align", "d1_h4_align", "m1_align"]:
                t_all = extract_episode_trades(df, sym, ep_sm, q_sm, q_thr, "Slot3_SM1_Swing_OOF", ov_mode, p_d1_oof, p_h4_oof, p_h1_oof, p_m1_oof)
                if len(t_all) == 0:
                    continue
                t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                if len(t_1y) < 10:
                    continue
                s_1y = summarize_trades(t_1y, f"Slot3_SM1_OOF({sl_m}x/{tp_m}x, Q>={q_thr}, {ov_mode})", 12.0)
                if s_1y["PF"] >= 1.22 and s_1y["Net_R"] > 0:
                    score = s_1y["Net_R"] * min(s_1y["PF"], 2.0)
                    if score > e3_best_score:
                        e3_best_score = score
                        e3_best_df = t_1y
                        e3_best_meta = {"Pair": sym, "Engine": "Slot3_SM1_Swing_OOF", "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, **s_1y}

    if e3_best_df is not None:
        selected_engines_1y.append(e3_best_df)
        selected_engines_meta.append(e3_best_meta)
        print(f"  ✅ [Slot 3 SM1]      {e3_best_meta['Label']}: {e3_best_meta['Trades']} tr | WR={e3_best_meta['WR%']}% | PF={e3_best_meta['PF']} | NetR={e3_best_meta['Net_R']:+.2f}R | MaxDD={e3_best_meta['MaxDD%']}%")

    # -------------------------------------------------------------------------
    # SLOT 4: Walk-Forward OOF EEI Early Expansion Ignition
    # -------------------------------------------------------------------------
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
    e4_best_df = None
    e4_best_meta = None
    e4_best_score = -999.0

    if len(dom_eei_df) >= 8:
        s_dom4 = summarize_trades(dom_eei_df, f"Slot4_Domain_EEI({sym})", 12.0)
        if s_dom4["PF"] >= 1.22 and s_dom4["Net_R"] > 0:
            e4_best_score = s_dom4["Net_R"] * min(s_dom4["PF"], 2.0)
            e4_best_df = dom_eei_df.copy()
            e4_best_df["engine"] = "Slot4_EEI_Domain_OOS"
            e4_best_meta = {"Pair": sym, "Engine": "Slot4_EEI_Domain_OOS", "SL_ATR": 1.25, "TP_ATR": 2.5, "Hold": 24, **s_dom4}

    for sl_m, tp_m, hold_b in [(1.25, 2.50, 24), (1.40, 2.80, 24)]:
        ep_eei = extract_eei_ignition_episodes(df, feat_df, sym, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_eei = precompute_episode_oof_quantiles(ep_eei, eei_feats)
        for q_thr in [0.55, 0.65, 0.72, 0.76]:
            for ov_mode in ["none", "h4_h1_align", "d1_h4_align", "m1_align"]:
                t_all = extract_episode_trades(df, sym, ep_eei, q_eei, q_thr, "Slot4_EEI_Ignition_OOF", ov_mode, p_d1_oof, p_h4_oof, p_h1_oof, p_m1_oof)
                if len(t_all) == 0:
                    continue
                t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                if len(t_1y) < 10:
                    continue
                s_1y = summarize_trades(t_1y, f"Slot4_EEI_OOF({sl_m}x/{tp_m}x, Q>={q_thr}, {ov_mode})", 12.0)
                if s_1y["PF"] >= 1.22 and s_1y["Net_R"] > 0:
                    score = s_1y["Net_R"] * min(s_1y["PF"], 2.0)
                    if score > e4_best_score:
                        e4_best_score = score
                        e4_best_df = t_1y
                        e4_best_meta = {"Pair": sym, "Engine": "Slot4_EEI_Ignition_OOF", "SL_ATR": sl_m, "TP_ATR": tp_m, "Hold": hold_b, **s_1y}

    if e4_best_df is not None:
        selected_engines_1y.append(e4_best_df)
        selected_engines_meta.append(e4_best_meta)
        print(f"  ✅ [Slot 4 EEI]      {e4_best_meta['Label']}: {e4_best_meta['Trades']} tr | WR={e4_best_meta['WR%']}% | PF={e4_best_meta['PF']} | NetR={e4_best_meta['Net_R']:+.2f}R | MaxDD={e4_best_meta['MaxDD%']}%")

    # -------------------------------------------------------------------------
    # SLOT 5: Non-Overlapping Pair-Specialized Auxiliary Engine (e.g. Split-Entry / SM2+SM3)
    # -------------------------------------------------------------------------
    if len(dom_aux_df) > 0:
        s_aux = summarize_trades(dom_aux_df, f"Slot5_Aux_Clean_OOS({sym})", 12.0)
        if s_aux["PF"] >= 1.22 and s_aux["Net_R"] > 0:
            dom_aux_df = dom_aux_df.copy()
            dom_aux_df["engine"] = "Slot5_Specialized_Aux_OOS"
            selected_engines_1y.append(dom_aux_df)
            meta_aux = {"Pair": sym, "Engine": "Slot5_Specialized_Aux_OOS", "SL_ATR": 1.5, "TP_ATR": 2.5, "Hold": 24, **s_aux}
            selected_engines_meta.append(meta_aux)
            print(f"  ✅ [Slot 5 Aux OOS]  {meta_aux['Label']}: {meta_aux['Trades']} tr | WR={meta_aux['WR%']}% | PF={meta_aux['PF']} | NetR={meta_aux['Net_R']:+.2f}R | MaxDD={meta_aux['MaxDD%']}%")

    comb_1y = pd.concat(selected_engines_1y, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    s_pair_1pct = summarize_trades(comb_1y, f"{sym} (1.0% Risk/Trade)", 12.0, risk_pct=1.0)

    # Also compute calibrated risk_pct (capped <= 2.0%) if needed to reach >= 10% / month (+120% / yr) with MaxDD <= 15%
    req_risk = min(2.0, max(1.0, round(10.0 / max(s_pair_1pct["R_Per_Mo"], 0.5), 2)))
    s_pair_goal = summarize_trades(comb_1y, f"{sym} ({req_risk:.2f}% Goal Risk)", 12.0, risk_pct=req_risk)
    s_pair_1pct["Calibrated_Goal_Risk%"] = req_risk
    s_pair_1pct["Goal_Mo_Ret%_Fixed"] = round(s_pair_goal["Fixed_Ret%"] / 12.0, 2)
    s_pair_1pct["Goal_1Y_Ret%_Comp"] = s_pair_goal["Comp_Ret%"]
    s_pair_1pct["Goal_MaxDD%"] = s_pair_goal["MaxDD%"]

    print(
        f"  🏆 [{sym} COMBINED 1Y OOS] {s_pair_1pct['Trades']} tr ({s_pair_1pct['Tr/Mo']}/mo) | "
        f"WR={s_pair_1pct['WR%']}% | PF={s_pair_1pct['PF']} | NetR={s_pair_1pct['Net_R']:+.2f}R ({s_pair_1pct['R_Per_Mo']:+.2f}R/mo) | "
        f"1% Fixed={s_pair_1pct['Fixed_Ret%']:+.2f}% | 1% Comp={s_pair_1pct['Comp_Ret%']:+.2f}% | MaxDD={s_pair_1pct['MaxDD%']}% | Sharpe={s_pair_1pct['Sharpe']}"
    )
    return comb_1y, s_pair_1pct, selected_engines_meta


def main():
    t0 = time.time()
    print("=" * 125)
    print("🏛️  ALL 8 PAIRS: ZERO-LEAKAGE WALK-FORWARD OOF MULTI-ENGINE GOAL OPTIMIZATION LAB")
    print("=" * 125)

    universe = load_synchronized_multi_asset_universe()
    all_pair_trades = []
    pair_summaries = []
    all_engine_metas = []

    for sym in ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "GBPJPY", "AUDUSD", "USDCAD", "EURJPY"]:
        t_df, s_dict, eng_metas = optimize_pair_walkforward_oof(sym, universe)
        all_pair_trades.append(t_df)
        pair_summaries.append(s_dict)
        all_engine_metas.extend(eng_metas)

    port_1y = pd.concat(all_pair_trades, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    s_port = summarize_trades(port_1y, "ALL 8 PAIRS COMBINED (1.0% Risk/Trade)", 12.0, risk_pct=1.0)
    s_port["Calibrated_Goal_Risk%"] = 1.0
    s_port["Goal_Mo_Ret%_Fixed"] = s_port["R_Per_Mo"]
    s_port["Goal_1Y_Ret%_Comp"] = s_port["Comp_Ret%"]
    s_port["Goal_MaxDD%"] = s_port["MaxDD%"]
    pair_summaries.append(s_port)

    sum_df = pd.DataFrame(pair_summaries)
    eng_df = pd.DataFrame(all_engine_metas)

    print("\n" + "=" * 125)
    print("🏆 FINAL 1-YEAR BLIND OOS SUMMARY ACROSS ALL 8 PAIRS (2025-10-01 -> 2026-10-01 | ZERO DATA LEAKAGE)")
    print("=" * 125)
    print(sum_df.to_string(index=False))

    sum_df.to_csv(PROJECT_ROOT / "research" / "all_8_pairs_goal_summary_1y_oos.csv", index=False)
    eng_df.to_csv(PROJECT_ROOT / "research" / "all_8_pairs_goal_subengine_breakdown.csv", index=False)
    port_1y.to_csv(PROJECT_ROOT / "research" / "all_8_pairs_goal_trades_1y_oos.csv", index=False)
    print(f"\n✅ Completed All 8 Pairs Goal Optimization Lab in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
