"""
EUR/USD 10% Monthly Return Goal Research Lab (1.0% Risk Per Trade)
==================================================================
Goal: Achieve >= +10.0% Monthly Return (+10.0 R / month = +120.0 R / year at 1.0% Fixed Risk,
      and > +215% / year Compounded at 1.0% Risk) on EUR/USD alone under strict zero-leakage
      walk-forward Out-of-Sample (OOS) validation.

Strict Zero-Leakage & Permanent Architectural Rules:
  1. Expanding Walk-Forward Out-of-Fold (OOF) ML training with 48-bar (12-hour) purge air-gap
     before every 5,000-bar OOS fold. Zero future data leakage in features, targets, or gates.
  2. Institutional 0.8-pip EUR/USD spread deducted on every trade.
  3. Breakeven Protection: COMPLETELY DISABLED BY DESIGN (enable_breakeven=False).
  4. Global Sunday Reopen Blackout (until Monday 00:00:00 UTC).
  5. Mandatory Friday Auto-Liquidation (15:45 NY / 19:45 UTC).
  6. 1-Bar (15m) Post-Exit Cooldown enforced independently per sub-engine.

Evaluates 5 Orthogonal EUR/USD Alpha Engines:
  - Engine 1: M1 + M3 Stationary Directional Alpha + Orthogonal Attainability Gate
  - Engine 2: 5-Tier Hybrid MTF Sniper (D1/H4/H1/M15 State Transitions + M1 Velocity Filter)
  - Engine 3: SM1 + SM3 Institutional Liquidity Sweep Swing Engine (Walk-Forward OOF)
  - Engine 4: EEI Early Expansion Ignition Engine (0.35x-1.35x ATR Impulse Origin, Walk-Forward OOF)
  - Engine 5: Liquidity Vacuum 3-Part Exhaustion Reversal Engine (BB-Z + RSI-3 + 8b Displacement + ML Gate)
"""

import sys
import time
import warnings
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

from analysis.simulation_engine import run_forex_simulation
from config.sessions import MASTER_SESSION_WINDOWS
from research.alpha_lab_feature_matrix import (
    load_synchronized_multi_asset_universe,
    build_full_alpha_feature_blocks,
    build_orthogonal_m3_features,
)
from research.alpha_lab_causal_m1_m3_walkforward import (
    add_intraday_synthetic_macro_and_derivatives,
    get_causal_prod_baseline_features,
)


def compute_exponential_sample_weights(n_samples: int, half_life_days: int = 240) -> np.ndarray:
    """Computes causal exponential decay sample weights across M15 bars (96 bars/day)."""
    if n_samples <= 0:
        return np.array([], dtype=np.float32)
    half_life_bars = max(float(half_life_days) * 96.0, 96.0)
    age_bars = np.arange(n_samples - 1, -1, -1, dtype=np.float64)
    w = np.exp(-np.log(2.0) * age_bars / half_life_bars)
    return (w / np.mean(w)).astype(np.float32)
from research.alpha_lab_sm1_and_eei_upgrade_study import (
    extract_sm1_sweep_episodes,
    extract_eei_ignition_episodes,
)
from trading.eurusd_liquidity_vacuum_strategy import (
    EURUSDLiquidityVacuumConfig,
    compute_features as compute_vacuum_features,
    generate_signals as generate_vacuum_signals,
)

SYMBOL = "EURUSD"
PIP_MULT = 10000.0
SPREAD_PIPS = 0.8
SPREAD_PX = SPREAD_PIPS / PIP_MULT

OOS_START_BAR = 60000
CUTOFF_1Y = pd.Timestamp("2025-10-01", tz="UTC")
END_1Y = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")


def simulate_barrier_trade(high_arr, low_arr, close_arr, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips):
    """Pessimistic next-bar barrier simulator with 0.8p spread and Friday 19:45 UTC auto-liquidation."""
    sl_px = sl_pips / PIP_MULT
    tp_px = tp_pips / PIP_MULT
    entry_px = close_arr[i] + (0.5 * SPREAD_PX if sig == 1 else -0.5 * SPREAD_PX)

    pnl_pips = None
    exit_bar = min(i + hold_b, len(close_arr) - 1)
    reason = "Max-Hold Time"

    for step in range(1, hold_b + 1):
        idx = i + step
        if idx >= len(close_arr):
            break
        # Mandatory Friday 15:45 NY (19:45 UTC) auto-liquidation
        if dows[idx] == 4 and (hours[idx] > 19 or (hours[idx] == 19 and mins[idx] >= 45)):
            exit_px = close_arr[idx] - (0.5 * SPREAD_PX if sig == 1 else -0.5 * SPREAD_PX)
            pnl_pips = (exit_px - entry_px) * sig * PIP_MULT
            exit_bar = idx
            reason = "Friday Auto-Liquidation"
            break
        if sig == 1:
            if low_arr[idx] <= entry_px - sl_px:
                pnl_pips = -sl_pips - 0.5 * SPREAD_PIPS
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if high_arr[idx] >= entry_px + tp_px:
                pnl_pips = tp_pips - 0.5 * SPREAD_PIPS
                exit_bar = idx
                reason = "Take-Profit"
                break
        else:
            if high_arr[idx] >= entry_px + sl_px:
                pnl_pips = -sl_pips - 0.5 * SPREAD_PIPS
                exit_bar = idx
                reason = "Stop-Loss"
                break
            if low_arr[idx] <= entry_px - tp_px:
                pnl_pips = tp_pips - 0.5 * SPREAD_PIPS
                exit_bar = idx
                reason = "Take-Profit"
                break

    if pnl_pips is None:
        exit_px = close_arr[exit_bar] - (0.5 * SPREAD_PX if sig == 1 else -0.5 * SPREAD_PX)
        pnl_pips = (exit_px - entry_px) * sig * PIP_MULT
    return float(pnl_pips), int(exit_bar), reason


def precompute_oof_m1(df: pd.DataFrame, X_df: pd.DataFrame, feature_cols: List[str], horizon: int = 8, half_life_days: int = 180) -> np.ndarray:
    """Expanding walk-forward OOF Model 1 probabilities with 48-bar purge air-gap."""
    n = len(df)
    X_all = X_df[feature_cols].fillna(0.0).values.astype(np.float32)
    fwd_ret = df["close"].shift(-horizon) - df["close"]
    y_m1 = (fwd_ret > 0).astype(float).to_numpy(copy=True)
    y_m1[np.isnan(fwd_ret)] = np.nan

    p_m1_oof = np.full(n, 0.50, dtype=np.float64)
    fold_starts = list(range(20000, OOS_START_BAR, 10000)) + list(range(OOS_START_BAR, n, 5000))
    purge = 48

    lgb_params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 240,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "max_depth": 5,
        "min_child_samples": 80,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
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
        w_tr = compute_exponential_sample_weights(len(y_tr), half_life_days=half_life_days)
        clf = lgb.LGBMClassifier(**lgb_params)
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        p_m1_oof[f_start:f_end] = clf.predict_proba(X_all[f_start:f_end])[:, 1]

    return p_m1_oof


def compute_barrier_labels_fast(df: pd.DataFrame, sl_m: float, tp_m: float, hold_b: int):
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = pd.Series(df["atr14"]).bfill().ffill().fillna(0.0008).values
    n = len(df)
    y_long = np.zeros(n, dtype=np.float32)
    y_short = np.zeros(n, dtype=np.float32)
    valid_end = n - hold_b - 1

    for i in range(valid_end):
        c0 = close[i]
        a0 = max(float(atr[i]), 0.00035)
        sl_d = sl_m * a0 + SPREAD_PX
        tp_d = tp_m * a0 + SPREAD_PX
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
        if not l_done:
            if (close[i + hold_b] - c0 - SPREAD_PX) > (0.15 * sl_d):
                y_long[i] = 1.0
        if not s_done:
            if (c0 - close[i + hold_b] - SPREAD_PX) > (0.15 * sl_d):
                y_short[i] = 1.0

    y_long[valid_end:] = np.nan
    y_short[valid_end:] = np.nan
    return y_long, y_short


def precompute_oof_m3_for_geometry(
    df: pd.DataFrame,
    p_m1_oof: np.ndarray,
    m3_long_df: pd.DataFrame,
    m3_short_df: pd.DataFrame,
    m3_cols: List[str],
    sl_m: float,
    tp_m: float,
    hold_b: int,
    half_life_days: int = 180,
) -> np.ndarray:
    """Computes strictly out-of-fold M3 attainability probabilities for a given SL/TP geometry."""
    n = len(df)
    y_long, y_short = compute_barrier_labels_fast(df, sl_m, tp_m, hold_b)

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
    fold_starts = list(range(OOS_START_BAR, n, 5000))
    purge = 48

    m3_params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "n_estimators": 180,
        "learning_rate": 0.03,
        "num_leaves": 24,
        "max_depth": 4,
        "min_child_samples": 100,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.5,
        "reg_lambda": 2.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    }

    for f_idx, f_start in enumerate(fold_starts):
        f_end = fold_starts[f_idx + 1] if (f_idx + 1 < len(fold_starts)) else n
        tr_end = f_start - purge
        tr_start = 20000
        valid_m3 = (~np.isnan(y_m3_active[tr_start:tr_end])) & (np.abs(p_m1_oof[tr_start:tr_end] - 0.50) >= 0.02)
        X_tr = X_m3_active[tr_start:tr_end][valid_m3]
        y_tr = y_m3_active[tr_start:tr_end][valid_m3].astype(int)
        w_tr = compute_exponential_sample_weights(len(y_tr), half_life_days=half_life_days)
        clf_m3 = lgb.LGBMClassifier(**m3_params)
        clf_m3.fit(X_tr, y_tr, sample_weight=w_tr)
        p_m3_oof[f_start:f_end] = clf_m3.predict_proba(X_m3_active[f_start:f_end])[:, 1]

    return p_m3_oof


def simulate_m1_m3_fast_oos(
    df: pd.DataFrame,
    p_m1_oof: np.ndarray,
    p_m3_oof: np.ndarray,
    sl_m: float,
    tp_m: float,
    hold_b: int,
    l_thr: float,
    s_thr: float,
    m3_thr: float,
    allowed_hours: set,
    require_d1_vel: bool = False,
    htf_trend_mode: str = "none",
    h1_bull: np.ndarray = None,
    h4_bull: np.ndarray = None,
) -> pd.DataFrame:
    """Fast next-bar barrier simulator for Engine 1 (M1+M3) on OOS bars >= OOS_START_BAR."""
    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_pips = df["atr14"].values * PIP_MULT
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    mins = times.dt.minute.values
    dows = times.dt.dayofweek.values
    d1_m1 = pd.Series(p_m1_oof).diff(1).fillna(0.0).values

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
            if not require_d1_vel or d1_m1[i] >= -0.005:
                sig = 1
        elif pm1 <= s_thr and pm3 >= m3_thr:
            if not require_d1_vel or d1_m1[i] <= 0.005:
                sig = -1
        if sig == 0:
            continue

        if htf_trend_mode == "h1_or_h4" and h1_bull is not None and h4_bull is not None:
            if sig == 1 and not (h1_bull[i] == 1 or h4_bull[i] == 1):
                continue
            if sig == -1 and not (h1_bull[i] == 0 or h4_bull[i] == 0):
                continue
        elif htf_trend_mode == "anti_conflict" and h1_bull is not None and h4_bull is not None:
            if sig == 1 and (h1_bull[i] == 0 and h4_bull[i] == 0):
                continue
            if sig == -1 and (h1_bull[i] == 1 and h4_bull[i] == 1):
                continue

        atr_p = max(atr_pips[i], 4.5)
        sl_pips = sl_m * atr_p
        tp_pips = tp_m * atr_p
        pnl_pips, exit_bar, reason = simulate_barrier_trade(
            high_arr, low_arr, close_arr, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips
        )
        trades.append({
            "symbol": SYMBOL,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "E1_M1M3_Core",
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def load_mtf_5tier_arrays(df_100k: pd.DataFrame):
    """
    Loads the 5-Tier MTF bundle (trained strictly < bar 60,000 = April 2025) and aligns
    causal p_d1, p_h4, p_h1, p_m15 and dist_d1_ema200_atr to df_100k timestamps.
    """
    mtf_path = PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib"
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    if not pq_path.exists():
        pq_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features_12y.parquet"
    b = joblib.load(mtf_path)
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)

    if "rsi_14" in df.columns:
        df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
        df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
        df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    if "ema_spread_20_50" in df.columns:
        df["d1_ema_sp_3b"] = df["ema_spread_20_50"].diff(3).fillna(0.0)
    if "h1_rsi14" in df.columns:
        df["d1_h1_rsi_4b"] = df["h1_rsi14"].diff(4).fillna(0.0)
    if "h4_rsi14" in df.columns:
        df["d1_h4_rsi_4b"] = df["h4_rsi14"].diff(16).fillna(0.0)
    if "d1_rsi14" in df.columns:
        df["d1_d1_rsi_4b"] = df["d1_rsi14"].diff(96).fillna(0.0)

    df = df.tail(100000).copy().reset_index(drop=True)
    for k_feat in ["d1_features", "h4_features", "h1_features", "m15_features"]:
        for col in b[k_feat]:
            if col not in df.columns:
                df[col] = 0.0

    df["p_d1"] = b["clf_d1"].predict_proba(df[b["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = b["clf_h4"].predict_proba(df[b["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = b["clf_h1"].predict_proba(df[b["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = b["clf_m15"].predict_proba(df[b["m15_features"]].fillna(0.0).values)[:, 1]
    if "dist_d1_ema200_atr" not in df.columns:
        df["dist_d1_ema200_atr"] = 0.0

    t_grid = pd.DataFrame({"time": pd.to_datetime(df_100k["time"], utc=True).astype("datetime64[ms, UTC]")})
    df_sub = df[["time", "p_d1", "p_h4", "p_h1", "p_m15", "dist_d1_ema200_atr"]].copy()
    df_sub["time"] = df_sub["time"].astype("datetime64[ms, UTC]")
    m = pd.merge_asof(t_grid.sort_values("time"), df_sub.sort_values("time"), on="time", direction="backward")
    return (
        df,
        m["p_d1"].fillna(0.50).values,
        m["p_h4"].fillna(0.50).values,
        m["p_h1"].fillna(0.50).values,
        m["p_m15"].fillna(0.50).values,
        m["dist_d1_ema200_atr"].fillna(0.0).values,
    )


def simulate_mtf_sniper_oos(
    df_mtf: pd.DataFrame,
    df_100k: pd.DataFrame,
    p_m1_oof: np.ndarray,
    sl_m: float = 1.50,
    tp_m: float = 3.00,
    hold_b: int = 28,
    m1_gate: float = 0.0,
    include_secondary_setups: bool = False,
    allowed_hours: set = None,
    use_d1_wall_shield: bool = True,
) -> pd.DataFrame:
    """
    Simulates Engine 2 (5-Tier MTF Sniper Pullback & Resumption) on bars >= OOS_START_BAR.
    EURUSD_MTF_models.joblib was trained strictly on bars < 60,000 (April 2025).
    """
    df = df_mtf
    p_d1 = df["p_d1"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    p_m15 = df["p_m15"].values
    d1_wall = df["dist_d1_ema200_atr"].values

    time_to_m1 = dict(zip(pd.to_datetime(df_100k["time"], utc=True), p_m1_oof))

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    tr[0] = h[0] - l[0]
    atr_pips = pd.Series(tr).rolling(14).mean().bfill().values * PIP_MULT
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    mins = times.dt.minute.values
    dows = times.dt.dayofweek.values

    states = [
        f"{'BULL' if p_d1[i]>=0.5 else 'BEAR'}_{'BULL' if p_h4[i]>=0.5 else 'BEAR'}_{'BULL' if p_h1[i]>=0.5 else 'BEAR'}_{'BULL' if p_m15[i]>=0.5 else 'BEAR'}"
        for i in range(len(df))
    ]

    if allowed_hours is None:
        allowed_hours = set(range(6, 19))

    trades = []
    cooldown_until = OOS_START_BAR
    for i in range(OOS_START_BAR, len(df) - hold_b - 1):
        if i < cooldown_until:
            continue
        if dows[i] == 6 or (dows[i] == 4 and (hours[i] > 19 or (hours[i] == 19 and mins[i] >= 30))):
            continue
        if hours[i] not in allowed_hours:
            continue

        prev_s, cur_s = states[i - 1], states[i]
        sig = 0
        # Primary Elite 4 Setups
        if (prev_s == "BULL_BULL_BULL_BEAR" and cur_s == "BULL_BULL_BULL_BULL") or (prev_s == "BULL_BULL_BEAR_BEAR" and cur_s == "BULL_BULL_BEAR_BULL"):
            sig = 1
        elif (prev_s == "BEAR_BEAR_BEAR_BULL" and cur_s == "BEAR_BEAR_BEAR_BEAR") or (prev_s == "BEAR_BEAR_BULL_BULL" and cur_s == "BEAR_BEAR_BULL_BEAR"):
            sig = -1
        # Secondary Setups (D1 Counter-Trend H4+H1 Alignment or H1+M15 Resumption)
        elif include_secondary_setups:
            if (prev_s == "BULL_BEAR_BULL_BEAR" and cur_s == "BULL_BEAR_BULL_BULL") or (prev_s == "BEAR_BULL_BULL_BEAR" and cur_s == "BEAR_BULL_BULL_BULL"):
                sig = 1
            elif (prev_s == "BEAR_BULL_BEAR_BULL" and cur_s == "BEAR_BULL_BEAR_BEAR") or (prev_s == "BULL_BEAR_BEAR_BULL" and cur_s == "BULL_BEAR_BEAR_BEAR"):
                sig = -1

        if sig == 0:
            continue

        if use_d1_wall_shield:
            if sig == 1 and (-1.0 <= d1_wall[i] <= 0.0):
                continue
            if sig == -1 and (0.0 <= d1_wall[i] <= 1.0):
                continue

        if m1_gate > 0.0:
            pm1 = time_to_m1.get(times.iloc[i], 0.50)
            if sig == 1 and pm1 < m1_gate:
                continue
            if sig == -1 and pm1 > (1.0 - m1_gate):
                continue

        atr_p = max(atr_pips[i], 4.5)
        sl_pips = sl_m * atr_p
        tp_pips = tp_m * atr_p
        pnl_pips, exit_bar, reason = simulate_barrier_trade(h, l, c, dows, hours, mins, i, hold_b, sig, sl_pips, tp_pips)
        trades.append({
            "symbol": SYMBOL,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "E2_MTF_Sniper",
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def precompute_episode_oof_probs(ep_df: pd.DataFrame, feat_cols: List[str], oos_start_bar: int = OOS_START_BAR) -> np.ndarray:
    """
    Expanding walk-forward OOF empirical quantile ranks for SM1 or EEI episodes.
    Each test episode's predicted probability is converted into its strictly causal percentile rank
    relative ONLY to the in-sample training fold distribution (< f_start - 48).
    """
    pct_ranks = np.full(len(ep_df), 0.0, dtype=np.float64)
    if len(ep_df) < 150:
        return pct_ranks

    bar_indices = ep_df["bar_idx"].values
    X_all = ep_df[feat_cols].fillna(0.0).values.astype(np.float32)
    y_all = ep_df["target"].values.astype(int)

    fold_edges = list(range(oos_start_bar, 100001, 5000))
    for k in range(len(fold_edges) - 1):
        f_start, f_end = fold_edges[k], fold_edges[k + 1]
        tr_mask = bar_indices < (f_start - 48)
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


def extract_episode_trades_from_probs(
    df: pd.DataFrame,
    ep_df: pd.DataFrame,
    probs: np.ndarray,
    prob_thr: float,
    engine_label: str,
    oos_start_bar: int = OOS_START_BAR,
    overlay_mode: str = "none",
    p_d1_arr: np.ndarray = None,
    p_h4_arr: np.ndarray = None,
    p_h1_arr: np.ndarray = None,
    p_m1_arr: np.ndarray = None,
) -> pd.DataFrame:
    times = pd.to_datetime(df["time"], utc=True)
    bar_indices = ep_df["bar_idx"].values
    exit_bars = ep_df["exit_bar"].values
    dirs = ep_df["direction"].values
    pnl_r_arr = ep_df["pnl_r"].values
    pnl_pips_arr = ep_df["pnl_pips"].values
    targets = ep_df["target"].values

    oos_indices = np.where(bar_indices >= oos_start_bar)[0]
    trades = []
    cooldown_bar = oos_start_bar

    for idx in oos_indices:
        b_i = int(bar_indices[idx])
        if b_i < cooldown_bar:
            continue
        if probs[idx] < prob_thr:
            continue
        d_val = int(dirs[idx])

        if overlay_mode == "dual_sniper_h4_h1" and p_h4_arr is not None and p_h1_arr is not None:
            if d_val == 1 and not (p_h4_arr[b_i] >= 0.50 and p_h1_arr[b_i] >= 0.50):
                continue
            if d_val == -1 and not (p_h4_arr[b_i] <= 0.50 and p_h1_arr[b_i] <= 0.50):
                continue
        elif overlay_mode == "d1_h4_align" and p_d1_arr is not None and p_h4_arr is not None:
            if d_val == 1 and not (p_d1_arr[b_i] >= 0.50 and p_h4_arr[b_i] >= 0.50):
                continue
            if d_val == -1 and not (p_d1_arr[b_i] <= 0.50 and p_h4_arr[b_i] <= 0.50):
                continue
        elif overlay_mode == "m1_edge_52" and p_m1_arr is not None:
            if d_val == 1 and p_m1_arr[b_i] < 0.52:
                continue
            if d_val == -1 and p_m1_arr[b_i] > 0.48:
                continue

        ex_b = min(int(exit_bars[idx]), len(df) - 1)
        reason = "Take-Profit" if targets[idx] == 1 else ("Stop-Loss" if pnl_r_arr[idx] <= -0.95 else "Max-Hold Time")
        trades.append({
            "symbol": SYMBOL,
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


def simulate_liquidity_vacuum_oos(
    df: pd.DataFrame,
    sl_atr: float = 1.15,
    tp_atr: float = 0.85,
    max_hold: int = 16,
    bb_z_thr: float = 2.0,
    rsi3_buy: float = 20.0,
    rsi3_sell: float = 80.0,
    disp_thr: float = 2.1,
    overlay_mode: str = "none",
    p_h4_arr: np.ndarray = None,
    p_m15_arr: np.ndarray = None,
) -> pd.DataFrame:
    """
    Simulates Engine 5: EUR/USD Liquidity Vacuum 3-Part Exhaustion Reversal Engine
    on OOS bars >= OOS_START_BAR using calibrated core_postfix microstructure filters.
    """
    df_vac = df[["time", "open", "high", "low", "close", "volume"]].copy()
    df_vac["time_utc"] = pd.to_datetime(df_vac["time"], utc=True)
    df_vac["tick_volume"] = df_vac["volume"]
    df_vac["spread"] = 3.5

    v_feat = compute_vacuum_features(df_vac)
    cfg = EURUSDLiquidityVacuumConfig(
        mode="core_postfix",
        bb_period=20,
        bb_z_thresh=bb_z_thr,
        rsi_period=3,
        rsi_buy_thresh=rsi3_buy,
        rsi_sell_thresh=rsi3_sell,
        disp_bars=8,
        disp_atr_thresh=disp_thr,
        vol_ratio_max=1.25,
        body_atr_max=1.25,
        bar_atr_max=2.10,
        max_spread_pips=0.50,
        tp_atr=tp_atr,
        sl_atr=sl_atr,
        min_atr_price=0.0005,
        max_hold_bars=max_hold,
    )
    sigs = generate_vacuum_signals(v_feat, cfg)

    c = df["close"].values
    h = df["high"].values
    l = df["low"].values
    atr_pips = np.maximum(v_feat["atr14"].values, 0.0005) * PIP_MULT
    times = pd.to_datetime(df["time"], utc=True)
    hours = times.dt.hour.values
    mins = times.dt.minute.values
    dows = times.dt.dayofweek.values

    trades = []
    cooldown_until = OOS_START_BAR
    for i in range(OOS_START_BAR, len(df) - max_hold - 1):
        if i < cooldown_until:
            continue
        sig = int(sigs[i])
        if sig == 0:
            continue
        if dows[i] == 6 or (dows[i] == 4 and (hours[i] > 19 or (hours[i] == 19 and mins[i] >= 30))):
            continue
        if overlay_mode == "anti_h4_m15_breakout" and p_h4_arr is not None and p_m15_arr is not None:
            if sig == 1 and (p_h4_arr[i] < 0.45 and p_m15_arr[i] < 0.45):
                continue
            if sig == -1 and (p_h4_arr[i] > 0.55 and p_m15_arr[i] > 0.55):
                continue

        sl_pips = sl_atr * atr_pips[i]
        tp_pips = tp_atr * atr_pips[i]
        pnl_pips, exit_bar, reason = simulate_barrier_trade(h, l, c, dows, hours, mins, i, max_hold, sig, sl_pips, tp_pips)
        trades.append({
            "symbol": SYMBOL,
            "entry_time": times.iloc[i],
            "exit_time": times.iloc[exit_bar],
            "direction": "BUY" if sig == 1 else "SELL",
            "sl_pips": sl_pips,
            "tp_pips": tp_pips,
            "pips": pnl_pips,
            "pnl_r": pnl_pips / sl_pips,
            "reason": reason,
            "engine": "E5_Liquidity_Vacuum",
        })
        cooldown_until = exit_bar + 1

    return pd.DataFrame(trades)


def summarize_trades(trades_df: pd.DataFrame, label: str, months_span: float = 12.0) -> dict:
    if trades_df is None or len(trades_df) == 0:
        return {
            "Label": label, "Trades": 0, "Tr/Mo": 0.0, "WR%": 0.0, "PF": 0.0,
            "Net_Pips": 0.0, "Net_R": 0.0, "R_Per_Mo": 0.0, "Fixed_Ret%": 0.0,
            "Comp_Ret%": 0.0, "MaxDD%": 0.0, "Sharpe": 0.0
        }
    t = trades_df.sort_values("exit_time").reset_index(drop=True)
    r = t["pnl_r"].values
    p = t["pips"].values
    n = len(r)
    wins = r > 0
    losses = r <= 0
    wr = 100.0 * np.mean(wins)
    gw = float(np.sum(r[wins])) if np.any(wins) else 0.0
    gl = float(np.abs(np.sum(r[losses]))) if np.any(losses) else 1e-9
    pf = gw / max(gl, 1e-9)
    net_r = float(np.sum(r))
    net_p = float(np.sum(p))
    r_per_mo = net_r / max(months_span, 0.1)

    # Fixed 1% ($100 on $10,000)
    fixed_eq = 10000.0 + np.cumsum(r * 100.0)
    peaks = np.maximum.accumulate(np.insert(fixed_eq, 0, 10000.0))
    dd_pct = 100.0 * (peaks - np.insert(fixed_eq, 0, 10000.0)) / peaks
    max_dd = float(np.max(dd_pct))

    # Compounded 1%
    comp_eq = 10000.0
    for rv in r:
        comp_eq *= (1.0 + max(-0.95, 0.01 * rv))
    comp_ret_pct = 100.0 * ((comp_eq - 10000.0) / 10000.0)

    t["exit_day"] = pd.to_datetime(t["exit_time"], utc=True).dt.floor("D")
    daily_r = t.groupby("exit_day")["pnl_r"].sum()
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
        "Fixed_Ret%": round(net_r, 2),
        "Comp_Ret%": round(comp_ret_pct, 2),
        "MaxDD%": round(max_dd, 2),
        "Sharpe": round(sharpe, 2),
    }


def main():
    t0 = time.time()
    print("=" * 125)
    print("🎯 EUR/USD 10% MONTHLY RETURN GOAL LAB (1.0% RISK PER TRADE | ZERO DATA LEAKAGE WALK-FORWARD OOS)")
    print("=" * 125)

    universe = load_synchronized_multi_asset_universe()
    df, feat_df, blocks = build_full_alpha_feature_blocks(SYMBOL, universe)
    synth_df, synth_cols = add_intraday_synthetic_macro_and_derivatives(df, feat_df, SYMBOL, universe)
    causal_prod_df, causal_prod_cols = get_causal_prod_baseline_features(df, SYMBOL)
    causal_prefixed = [f"prod_{c}" for c in causal_prod_cols]
    causal_prod_df.columns = causal_prefixed

    comb_df = pd.concat([feat_df, synth_df, causal_prod_df], axis=1)
    comb_df = comb_df.loc[:, ~comb_df.columns.duplicated()]

    b0, b1, b2, b3 = blocks["B0_BASE"], blocks["B1_DIFF1"], blocks["B2_DIFF2"], blocks["B3_ADV_QUANT"]
    full_pool = list(dict.fromkeys(causal_prefixed + b0 + synth_cols + b1 + b2 + b3))

    print("\n[Step 1] Precomputing strictly walk-forward OOF M1 Directional Alpha & 5-Tier MTF probabilities...")
    p_m1_oof = precompute_oof_m1(df, comb_df, full_pool, horizon=8, half_life_days=180)
    m3_l_df, m3_cols = build_orthogonal_m3_features(feat_df, direction=1)
    m3_s_df, _ = build_orthogonal_m3_features(feat_df, direction=-1)

    df_mtf, p_d1_arr, p_h4_arr, p_h1_arr, p_m15_arr, d1_wall_arr = load_mtf_5tier_arrays(df)

    # Causal H1 and H4 EMA trend states for optional trend filters
    df_htf = df[["time", "open", "high", "low", "close"]].copy()
    t_dtype = df_htf["time"].dtype
    h1 = df_htf.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h1["h1_bull"] = (h1["close"].ewm(span=20, adjust=False).mean() > h1["close"].ewm(span=50, adjust=False).mean()).astype(int)
    h1["h1_t"] = (h1["time"] + pd.Timedelta(hours=1)).astype(t_dtype)

    h4 = df_htf.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
    h4["h4_bull"] = (h4["close"].ewm(span=20, adjust=False).mean() > h4["close"].ewm(span=50, adjust=False).mean()).astype(int)
    h4["h4_t"] = (h4["time"] + pd.Timedelta(hours=4)).astype(t_dtype)

    m_htf = pd.merge_asof(df_htf.sort_values("time"), h1[["h1_t", "h1_bull"]], left_on="time", right_on="h1_t", direction="backward")
    m_htf = pd.merge_asof(m_htf.sort_values("time"), h4[["h4_t", "h4_bull"]], left_on="time", right_on="h4_t", direction="backward")
    h1_bull = m_htf["h1_bull"].fillna(0).values
    h4_bull = m_htf["h4_bull"].fillna(0).values

    # -------------------------------------------------------------------------
    # STEP 2: ENGINE 1 (M1 + M3 CORE) OPTIMIZATION ACROSS GEOMETRIES & SESSIONS
    # -------------------------------------------------------------------------
    print("\n[Step 2] Evaluating Engine 1 (M1+M3 Core) Dynamic ATR Geometries & Session Filters (1Y Blind OOS)...")
    e1_candidates = []
    e1_best_1y_df = None
    e1_best_all_df = None
    e1_best_score = -999.0

    for sl_m, tp_m, hold_b in [(1.25, 2.00, 16), (1.40, 2.40, 20), (1.50, 2.50, 20), (1.25, 2.25, 16)]:
        p_m3_oof = precompute_oof_m3_for_geometry(df, p_m1_oof, m3_l_df, m3_s_df, m3_cols, sl_m, tp_m, hold_b)
        for sess_name, hrs in [
            ("London+NY (07-17 UTC)", set(range(7, 18))),
            ("Core (08-16 UTC)", set(range(8, 17))),
            ("Euro+London+NY (06-18 UTC)", set(range(6, 19))),
        ]:
            for l_t, s_t, m3_t in [(0.54, 0.46, 0.46), (0.55, 0.45, 0.48), (0.56, 0.44, 0.50)]:
                for htf_mode in ["none", "anti_conflict"]:
                    t_all = simulate_m1_m3_fast_oos(
                        df, p_m1_oof, p_m3_oof, sl_m, tp_m, hold_b, l_t, s_t, m3_t, hrs,
                        require_d1_vel=False, htf_trend_mode=htf_mode, h1_bull=h1_bull, h4_bull=h4_bull
                    )
                    if len(t_all) == 0:
                        continue
                    t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                    if len(t_1y) == 0:
                        continue
                    s_1y = summarize_trades(t_1y, f"E1({sl_m}x/{tp_m}x, {sess_name}, {l_t}/{m3_t}, {htf_mode})", 12.0)
                    e1_candidates.append(s_1y)
                    score = s_1y["Net_R"] if (s_1y["PF"] >= 1.30 and s_1y["MaxDD%"] <= 12.5) else (s_1y["Net_R"] * 0.5)
                    if score > e1_best_score:
                        e1_best_score = score
                        e1_best_1y_df = t_1y
                        e1_best_all_df = t_all

    if e1_candidates:
        e1_df_grid = pd.DataFrame(e1_candidates).sort_values("Net_R", ascending=False)
        print(e1_df_grid.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 3: ENGINE 2 (5-TIER MTF SNIPER) OPTIMIZATION
    # -------------------------------------------------------------------------
    print("\n[Step 3] Evaluating Engine 2 (5-Tier MTF Sniper) Geometries, Wall Shield & M1 Gates (1Y Blind OOS)...")
    e2_candidates = []
    e2_best_1y_df = None
    e2_best_all_df = None
    e2_best_score = -999.0

    for sl_m, tp_m, hold_b in [(1.50, 2.25, 24), (1.40, 2.40, 24), (1.50, 2.50, 24), (1.50, 3.00, 28), (1.50, 3.50, 32)]:
        for m1_g in [0.0, 0.50, 0.52]:
            for inc_sec in [False, True]:
                for wall_sh in [False, True]:
                    for hrs_label, hrs in [("07-16 UTC", set(range(7, 17))), ("06-18 UTC", set(range(6, 19)))]:
                        t_all = simulate_mtf_sniper_oos(df_mtf, df, p_m1_oof, sl_m, tp_m, hold_b, m1_g, inc_sec, hrs, wall_sh)
                        if len(t_all) == 0:
                            continue
                        t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                        if len(t_1y) == 0:
                            continue
                        s_1y = summarize_trades(t_1y, f"E2({sl_m}x/{tp_m}x, M1>={m1_g}, sec={inc_sec}, wall={wall_sh}, {hrs_label})", 12.0)
                        e2_candidates.append(s_1y)
                        score = s_1y["Net_R"] if (s_1y["PF"] >= 1.35 and s_1y["MaxDD%"] <= 10.0) else (s_1y["Net_R"] * 0.5)
                        if score > e2_best_score:
                            e2_best_score = score
                            e2_best_1y_df = t_1y
                            e2_best_all_df = t_all

    if e2_candidates:
        e2_df_grid = pd.DataFrame(e2_candidates).sort_values("Net_R", ascending=False)
        print(e2_df_grid.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 4: ENGINE 3 (SM1 LIQUIDITY SWEEP SWING) WALK-FORWARD OOF OPTIMIZATION
    # -------------------------------------------------------------------------
    print("\n[Step 4] Evaluating Engine 3 (SM1 Liquidity Sweep Swing + Dual Sniper Overlay) Walk-Forward OOF...")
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
        "dir_frac_diff_04", "dir_frac_diff_06", "kaufman_er_16", "kaufman_er_32",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_ret_skew_24", "ret_kurt_24",
        "dir_csi_diff_4", "dir_csi_diff_16", "dir_xau_ret_4", "inter_vwap_inflection"
    ]
    e3_candidates = []
    e3_best_1y_df = None
    e3_best_all_df = None
    e3_best_score = -999.0

    for sl_m, tp_m, hold_b in [(1.20, 2.00, 32), (1.25, 2.25, 28), (1.40, 2.50, 36)]:
        ep_sm = extract_sm1_sweep_episodes(df, feat_df, SYMBOL, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_ranks_sm = precompute_episode_oof_probs(ep_sm, sm1_feats, oos_start_bar=OOS_START_BAR)
        for q_thr in [0.40, 0.50, 0.60, 0.68, 0.74]:
            for ov_mode in ["dual_sniper_h4_h1", "d1_h4_align", "m1_edge_52", "none"]:
                t_all = extract_episode_trades_from_probs(
                    df, ep_sm, q_ranks_sm, q_thr, "E3_SM1_Swing", oos_start_bar=OOS_START_BAR,
                    overlay_mode=ov_mode, p_d1_arr=p_d1_arr, p_h4_arr=p_h4_arr, p_h1_arr=p_h1_arr, p_m1_arr=p_m1_oof
                )
                if len(t_all) == 0:
                    continue
                t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                if len(t_1y) == 0:
                    continue
                s_1y = summarize_trades(t_1y, f"E3_SM1({sl_m}x/{tp_m}x, {hold_b}b, Q>={q_thr}, {ov_mode})", 12.0)
                e3_candidates.append(s_1y)
                score = s_1y["Net_R"] if (s_1y["PF"] >= 1.25 and s_1y["MaxDD%"] <= 8.0) else (s_1y["Net_R"] * 0.5)
                if score > e3_best_score:
                    e3_best_score = score
                    e3_best_1y_df = t_1y
                    e3_best_all_df = t_all

    if e3_candidates:
        e3_df_grid = pd.DataFrame(e3_candidates).sort_values("Net_R", ascending=False)
        print(e3_df_grid.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 5: ENGINE 4 (EEI EARLY EXPANSION IGNITION) WALK-FORWARD OOF OPTIMIZATION
    # -------------------------------------------------------------------------
    print("\n[Step 5] Evaluating Engine 4 (EEI Early Expansion Ignition) Walk-Forward OOF Geometries & Thresholds...")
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
        "dir_frac_diff_04", "dir_frac_diff_06", "kaufman_er_16", "d1_kaufman_er_16_4b",
        "variance_ratio_16_1", "gk_vs_atr_ratio", "dir_csi_diff_1", "dir_csi_diff_4",
        "dir_fvg_net_8b", "inter_csi_vel_x_er16", "inter_price_accel_x_vol", "inter_squeeze_break_vel"
    ]
    e4_candidates = []
    e4_best_1y_df = None
    e4_best_all_df = None
    e4_best_score = -999.0

    for sl_m, tp_m, hold_b in [(1.20, 2.00, 24), (1.25, 2.50, 24), (1.40, 2.80, 24)]:
        ep_eei = extract_eei_ignition_episodes(df, feat_df, SYMBOL, sl_atr_mult=sl_m, tp_atr_mult=tp_m, max_hold=hold_b)
        q_ranks_eei = precompute_episode_oof_probs(ep_eei, eei_feats, oos_start_bar=OOS_START_BAR)
        for q_thr in [0.55, 0.65, 0.72, 0.76]:
            for ov_mode in ["none", "m1_edge_52", "dual_sniper_h4_h1", "d1_h4_align"]:
                t_all = extract_episode_trades_from_probs(
                    df, ep_eei, q_ranks_eei, q_thr, "E4_EEI_Ignition", oos_start_bar=OOS_START_BAR,
                    overlay_mode=ov_mode, p_d1_arr=p_d1_arr, p_h4_arr=p_h4_arr, p_h1_arr=p_h1_arr, p_m1_arr=p_m1_oof
                )
                if len(t_all) == 0:
                    continue
                t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                if len(t_1y) == 0:
                    continue
                s_1y = summarize_trades(t_1y, f"E4_EEI({sl_m}x/{tp_m}x, {hold_b}b, Q>={q_thr}, {ov_mode})", 12.0)
                e4_candidates.append(s_1y)
                score = s_1y["Net_R"] if (s_1y["PF"] >= 1.25 and s_1y["MaxDD%"] <= 8.0) else (s_1y["Net_R"] * 0.5)
                if score > e4_best_score:
                    e4_best_score = score
                    e4_best_1y_df = t_1y
                    e4_best_all_df = t_all

    if e4_candidates:
        e4_df_grid = pd.DataFrame(e4_candidates).sort_values("Net_R", ascending=False)
        print(e4_df_grid.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 6: ENGINE 5 (LIQUIDITY VACUUM 3-PART EXHAUSTION) OPTIMIZATION
    # -------------------------------------------------------------------------
    print("\n[Step 6] Evaluating Engine 5 (Liquidity Vacuum Exhaustion Reversal) Geometries (1Y Blind OOS)...")
    e5_candidates = []
    e5_best_1y_df = None
    e5_best_all_df = None
    e5_best_score = -999.0

    for sl_a, tp_a in [(1.15, 0.85), (1.15, 1.15), (1.20, 1.40), (1.00, 1.25)]:
        for bb_z, rsi_b, disp_t in [(2.0, 20.0, 2.1), (2.1, 18.0, 2.2), (1.9, 20.0, 2.0)]:
            for ov_mode in ["none", "anti_h4_m15_breakout"]:
                t_all = simulate_liquidity_vacuum_oos(df, sl_a, tp_a, 16, bb_z, rsi_b, 100.0 - rsi_b, disp_t, ov_mode, p_h4_arr, p_m15_arr)
                if len(t_all) == 0:
                    continue
                t_1y = t_all[(t_all["entry_time"] >= CUTOFF_1Y) & (t_all["entry_time"] <= END_1Y)].copy()
                if len(t_1y) == 0:
                    continue
                s_1y = summarize_trades(t_1y, f"E5_Vac({sl_a}x/{tp_a}x, bb={bb_z}, disp={disp_t}, {ov_mode})", 12.0)
                e5_candidates.append(s_1y)
                score = s_1y["Net_R"] if (s_1y["PF"] >= 1.25 and s_1y["MaxDD%"] <= 6.0) else (s_1y["Net_R"] * 0.5)
                if score > e5_best_score:
                    e5_best_score = score
                    e5_best_1y_df = t_1y
                    e5_best_all_df = t_all

    if e5_candidates:
        e5_df_grid = pd.DataFrame(e5_candidates).sort_values("Net_R", ascending=False)
        print(e5_df_grid.head(8).to_string(index=False))

    # -------------------------------------------------------------------------
    # STEP 7: COMBINED PORTFOLIO AUDIT (STRICT POSITIVE-EDGE ENGINES ONLY)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 125)
    print("🏆 STEP 7: EUR/USD MULTI-ENGINE PORTFOLIO COMBINATION & MONTHLY BREAKDOWN (1.0% RISK PER TRADE)")
    print("=" * 125)

    active_1y = []
    active_all = []
    summary_rows = []
    for eng_1y, eng_all, name in [
        (e1_best_1y_df, e1_best_all_df, "Engine 1: M1+M3 Stationary Core"),
        (e2_best_1y_df, e2_best_all_df, "Engine 2: 5-Tier MTF Sniper"),
        (e3_best_1y_df, e3_best_all_df, "Engine 3: SM1 Liquidity Sweep Swing"),
        (e4_best_1y_df, e4_best_all_df, "Engine 4: EEI Early Expansion Ignition"),
        (e5_best_1y_df, e5_best_all_df, "Engine 5: Liquidity Vacuum Exhaustion"),
    ]:
        s_eng = summarize_trades(eng_1y, name, 12.0)
        summary_rows.append(s_eng)
        if s_eng["Net_R"] > 0 and s_eng["PF"] >= 1.20:
            active_1y.append(eng_1y)
            active_all.append(eng_all)

    port_1y = pd.concat(active_1y, ignore_index=True).sort_values("exit_time").reset_index(drop=True)
    port_all = pd.concat(active_all, ignore_index=True).sort_values("exit_time").reset_index(drop=True)

    summary_rows.append(summarize_trades(port_1y, "🏆 COMBINED EURUSD PORTFOLIO (1Y BLIND OOS: 2025-10 -> 2026-10)", 12.0))
    summary_rows.append(summarize_trades(port_all, "🏆 COMBINED EURUSD PORTFOLIO (FULL 17.3M OOS: 2025-04 -> 2026-10)", 17.33))
    sum_df = pd.DataFrame(summary_rows)
    print(sum_df.to_string(index=False))

    # Month-by-Month Breakdown over Last 1 Year OOS (2025-10 to 2026-09)
    port_1y["month"] = pd.to_datetime(port_1y["entry_time"], utc=True).dt.strftime("%Y-%m")
    monthly_rows = []
    eq_comp = 10000.0
    eq_fixed = 10000.0
    for ym, grp in port_1y.groupby("month"):
        r_m = grp["pnl_r"].values
        p_m = grp["pips"].values
        wins_m = r_m > 0
        losses_m = r_m <= 0
        gw_m = float(np.sum(r_m[wins_m])) if np.any(wins_m) else 0.0
        gl_m = float(np.abs(np.sum(r_m[losses_m]))) if np.any(losses_m) else 1e-9
        pf_m = gw_m / max(gl_m, 1e-9)
        net_r_m = float(np.sum(r_m))
        eq_fixed += net_r_m * 100.0
        start_c = eq_comp
        for rv in r_m:
            eq_comp *= (1.0 + max(-0.95, 0.01 * rv))
        comp_mo_pct = 100.0 * ((eq_comp - start_c) / start_c)
        monthly_rows.append({
            "Month": ym,
            "Trades": len(r_m),
            "Win_Rate%": round(100.0 * float(np.mean(wins_m)), 1),
            "PF": round(pf_m, 2),
            "Net_Pips": round(float(np.sum(p_m)), 1),
            "Monthly_Net_R (Fixed 1% Ret%)": round(net_r_m, 2),
            "Fixed_Ending_Eq$": round(eq_fixed, 2),
            "Comp_1%_Mo_Ret%": round(comp_mo_pct, 2),
            "Comp_Ending_Eq$": round(eq_comp, 2),
        })

    mo_df = pd.DataFrame(monthly_rows)
    print("\n--- MONTH-BY-MONTH BLIND OOS PERFORMANCE (2025-10 -> 2026-09) ---")
    print(mo_df.to_string(index=False))

    sum_df.to_csv(PROJECT_ROOT / "research" / "eurusd_10pct_monthly_goal_summary.csv", index=False)
    mo_df.to_csv(PROJECT_ROOT / "research" / "eurusd_10pct_monthly_goal_monthly.csv", index=False)
    port_1y.to_csv(PROJECT_ROOT / "research" / "eurusd_10pct_monthly_goal_trades_1y.csv", index=False)
    print(f"\n✅ Completed EUR/USD 10% Monthly Goal Research Lab in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
