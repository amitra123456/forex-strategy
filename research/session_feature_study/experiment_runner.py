"""
EUR/USD Isolated Research Experiment: "The Clock vs Alpha Dilemma"
Evaluates whether removing raw integer 'hour' and training strictly on active session candles
with cyclical time & microstructure ratios improves out-of-sample directional alpha and trading edge.

Architectures Evaluated:
1. Model A (Status Quo Production Baseline):
   - 25 features including raw integer 'hour'
   - Trained across all 24 hours of candles (continuous)
2. Model B (Session-Filtered, No Hour):
   - Technical & macro features without raw 'hour'
   - Trained strictly on active session candles
3. Model C (Recommended Quant Architecture):
   - Session-Filtered training data
   - Raw 'hour' replaced with:
     * Cyclical sin/cos diurnal encoding
     * Relative intraday volatility ratio (ATR14 / ATR96)
     * Microstructure relative volume ratio
     * Institutional phase flags (London open, NY rush, London fix)

COMPLETELY ISOLATED RESEARCH CODEBASE - ZERO MODIFICATIONS TO PRODUCTION MODELS.
"""

import sys
import os
from pathlib import Path
from typing import Dict, Any, List, Tuple
from datetime import datetime, timezone
import json

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import log_loss, brier_score_loss, roc_auc_score
import joblib

# Add project root to path for data loading utilities
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.macro_data_loader import align_macro_features
from data.data_loader import compute_atr, get_pip_multiplier
from config.sessions import PAIR_SESSIONS_CONFIG

EXP_DIR = Path(__file__).resolve().parent
MODEL_SAVE_DIR = EXP_DIR / "models"
MODEL_SAVE_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------------------
# 1. FEATURE ENGINEERING
# ------------------------------------------------------------------------------
def compute_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Builds base technical indicators on EUR/USD candles."""
    close = df["close"]
    high = df["high"]
    low = df["low"]
    vol = df["volume"]
    pip_mult = 10000.0  # EUR/USD

    feat = pd.DataFrame(index=df.index)
    feat["ret_1"] = close.pct_change(1)
    feat["ret_3"] = close.pct_change(3)
    feat["ret_6"] = close.pct_change(6)
    feat["ret_12"] = close.pct_change(12)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    feat["rsi_14"] = 100 - (100 / (1 + (gain / (loss + 1e-10))))

    feat["dist_ema20"] = (close / close.ewm(span=20).mean()) - 1
    feat["dist_ema50"] = (close / close.ewm(span=50).mean()) - 1
    feat["dist_ema200"] = (close / close.ewm(span=200).mean()) - 1
    feat["ema_spread"] = (close.ewm(span=20).mean() / close.ewm(span=50).mean()) - 1

    feat["atr_pct"] = ((high - low) / close).rolling(14).mean()
    feat["vol_ratio"] = vol / (vol.rolling(20).mean() + 1e-5)
    feat["candle_body_ratio"] = (close - df["open"]).abs() / (high - low + 1e-5)

    return feat


def add_macro_features(feat: pd.DataFrame, m_df: pd.DataFrame) -> pd.DataFrame:
    """Attaches aligned global macro features."""
    macro_cols = [
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d",
        "us10y_diff_1d", "vix_diff_1d", "gold_ret_1d",
        "risk_sentiment", "fx_vs_dxy_divergence"
    ]
    for mc in macro_cols:
        feat[mc] = m_df.get(mc, 0.0)
    return feat


def compute_sample_weights(times: pd.Series, half_life_days: float = 540.0) -> np.ndarray:
    """Computes exponential decay weights favoring modern market conditions."""
    if not half_life_days or half_life_days <= 0:
        return np.ones(len(times))
    ts = pd.to_datetime(times, utc=True).values.astype(np.int64) / 1e9
    max_ts = ts.max()
    age_days = (max_ts - ts) / 86400.0
    decay_rate = np.log(2.0) / half_life_days
    weights = np.exp(-decay_rate * age_days)
    return weights / np.mean(weights)


# ------------------------------------------------------------------------------
# 2. FEATURE SET BUILDERS FOR THE 3 MODELS
# ------------------------------------------------------------------------------
def build_dataset_model_a(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Model A: Status Quo Production Baseline.
    - 25 features including raw integer 'hour'
    - Includes all 24 hours of data
    """
    feat = compute_base_features(df)
    time_series = pd.to_datetime(df["time"], utc=True)
    feat["hour"] = time_series.dt.hour
    feat["day_of_week"] = time_series.dt.dayofweek
    feat["is_london"] = feat["hour"].between(3, 11).astype(int)
    feat["is_ny"] = feat["hour"].between(8, 16).astype(int)
    feat["is_overlap"] = feat["hour"].between(8, 12).astype(int)

    feat = add_macro_features(feat, df)
    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "dist_ema20", "dist_ema50", "dist_ema200", "ema_spread",
        "atr_pct", "vol_ratio", "candle_body_ratio",
        "hour", "day_of_week", "is_london", "is_ny", "is_overlap",
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d",
        "vix_diff_1d", "gold_ret_1d", "risk_sentiment", "fx_vs_dxy_divergence"
    ]
    return feat[feature_cols], df["time"], df["close"], feature_cols


def build_dataset_model_b(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Model B: Session-Filtered, Raw 'hour' stripped.
    """
    feat = compute_base_features(df)
    time_series = pd.to_datetime(df["time"], utc=True)
    feat["day_of_week"] = time_series.dt.dayofweek
    feat = add_macro_features(feat, df)

    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "dist_ema20", "dist_ema50", "dist_ema200", "ema_spread",
        "atr_pct", "vol_ratio", "candle_body_ratio",
        "day_of_week",
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d",
        "vix_diff_1d", "gold_ret_1d", "risk_sentiment", "fx_vs_dxy_divergence"
    ]
    return feat[feature_cols], df["time"], df["close"], feature_cols


def build_dataset_model_c(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, pd.Series, List[str]]:
    """
    Model C: Recommended Quant Architecture.
    - Session-Filtered
    - Cyclical continuous time: sin(2pi*h/24), cos(2pi*h/24)
    - Relative Volatility Ratio (ATR14 / ATR96)
    - Relative Volume Ratio (Vol / Vol_SMA20)
    - Macro Session Phase Flags (London Open, NY Open Rush, London Fix)
    """
    feat = compute_base_features(df)
    time_series = pd.to_datetime(df["time"], utc=True)
    hour = time_series.dt.hour
    minute = time_series.dt.minute

    # 1. Continuous Cyclical Encoding
    time_frac = hour + (minute / 60.0)
    feat["sin_hour"] = np.sin(2.0 * np.pi * time_frac / 24.0)
    feat["cos_hour"] = np.cos(2.0 * np.pi * time_frac / 24.0)
    feat["day_of_week"] = time_series.dt.dayofweek

    # 2. Intraday Volatility Ratio (Current bar ATR14 / 24h 96-bar ATR baseline)
    pip_mult = 10000.0
    atr14 = compute_atr(df, pip_mult, 14)
    atr96 = compute_atr(df, pip_mult, 96)
    feat["rel_atr_ratio"] = (atr14 / (atr96 + 1e-5)).fillna(1.0)

    # 3. Volume Flow Momentum
    feat["vol_mom_3"] = df["volume"].pct_change(3).fillna(0.0).clip(-3.0, 3.0)

    feat = add_macro_features(feat, df)

    feature_cols = [
        "ret_1", "ret_3", "ret_6", "ret_12", "rsi_14",
        "dist_ema20", "dist_ema50", "dist_ema200", "ema_spread",
        "atr_pct", "vol_ratio", "candle_body_ratio",
        "sin_hour", "cos_hour", "day_of_week",
        "rel_atr_ratio", "vol_mom_3",
        "spy_ret_1d", "spy_ret_5d", "dxy_ret_1d", "us10y_diff_1d",
        "vix_diff_1d", "gold_ret_1d", "risk_sentiment", "fx_vs_dxy_divergence"
    ]
    return feat[feature_cols], df["time"], df["close"], feature_cols


# ------------------------------------------------------------------------------
# 3. FAST SIMULATION BACKTEST ENGINE
# ------------------------------------------------------------------------------
def run_fast_backtest(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    long_thresh: float = 0.55,
    short_thresh: float = 0.35,
    sl_atr_mult: float = 2.0,
    sl_buffer_pips: float = 1.0,
    tp_atr_mult: float = 2.8,
    max_hold_bars: int = 16,
    spread_pips: float = 0.8,
    allowed_hours: List[Tuple[int, int]] = [(7, 11), (16, 20)]
) -> Dict[str, Any]:
    """Simulates trades across the evaluation candles within configured session hours."""
    n = len(df_eval)
    pip_mult = 10000.0
    open_arr = df_eval["open"].values
    high_arr = df_eval["high"].values
    low_arr = df_eval["low"].values
    close_arr = df_eval["close"].values
    time_series = pd.to_datetime(df_eval["time"], utc=True)
    hour_arr = time_series.dt.hour.values
    atr_arr = compute_atr(df_eval, pip_mult, 14).values

    def is_in_session(h: int) -> bool:
        for s_start, s_end in allowed_hours:
            if s_start <= h < s_end:
                return True
        return False

    in_pos = False
    pos_dir = 0
    pos_entry = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    bars_held = 0

    trades = []

    for i in range(1, n):
        # Manage open position
        if in_pos:
            bars_held += 1
            exit_price = None
            exit_reason = None

            if pos_dir == 1:
                if low_arr[i] <= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif high_arr[i] >= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Time"
            else:
                if high_arr[i] >= pos_sl:
                    exit_price = pos_sl
                    exit_reason = "SL"
                elif low_arr[i] <= pos_tp:
                    exit_price = pos_tp
                    exit_reason = "TP"
                elif bars_held >= max_hold_bars:
                    exit_price = close_arr[i]
                    exit_reason = "Time"

            if exit_price is not None:
                pips = ((exit_price - pos_entry) if pos_dir == 1 else (pos_entry - exit_price)) * pip_mult
                net_pips = pips - spread_pips
                trades.append({
                    "pips": net_pips,
                    "win": net_pips > 0,
                    "reason": exit_reason
                })
                in_pos = False
                pos_dir = 0
                bars_held = 0

        # Check new entry if not in position
        if not in_pos and i < n - 1:
            if not is_in_session(hour_arr[i]):
                continue

            p = probs[i - 1]
            signal = 0
            if p >= long_thresh:
                signal = 1
            elif p <= short_thresh:
                signal = -1

            if signal != 0:
                in_pos = True
                pos_dir = signal
                pos_entry = open_arr[i]
                bars_held = 0
                cur_atr = max(atr_arr[i - 1], 3.0)
                sl_pips = cur_atr * sl_atr_mult + sl_buffer_pips
                tp_pips = cur_atr * tp_atr_mult

                if signal == 1:
                    pos_sl = pos_entry - (sl_pips / pip_mult)
                    pos_tp = pos_entry + (tp_pips / pip_mult)
                else:
                    pos_sl = pos_entry + (sl_pips / pip_mult)
                    pos_tp = pos_entry - (tp_pips / pip_mult)

    if not trades:
        return {
            "trades": 0, "win_rate": 0.0, "profit_factor": 0.0,
            "total_pips": 0.0, "max_drawdown_pips": 0.0, "sharpe": 0.0
        }

    tr_df = pd.DataFrame(trades)
    tot = len(tr_df)
    wins = tr_df[tr_df["pips"] > 0]
    losses = tr_df[tr_df["pips"] <= 0]
    wr = (len(wins) / tot) * 100.0
    gp = wins["pips"].sum() if not wins.empty else 0.0
    gl = abs(losses["pips"].sum()) if not losses.empty else 0.0
    pf = (gp / gl) if gl > 0 else (99.0 if gp > 0 else 0.0)
    net_pips = tr_df["pips"].sum()

    cum_pips = tr_df["pips"].cumsum()
    peak = cum_pips.cummax()
    dd = cum_pips - peak
    max_dd = abs(dd.min()) if not dd.empty else 0.0

    ret_std = tr_df["pips"].std()
    sharpe = (tr_df["pips"].mean() / (ret_std + 1e-8)) * np.sqrt(252 * 4) if ret_std > 1e-8 else 0.0

    return {
        "trades": tot,
        "win_rate": round(wr, 1),
        "profit_factor": round(pf, 2),
        "total_pips": round(net_pips, 1),
        "max_drawdown_pips": round(max_dd, 1),
        "sharpe": round(sharpe, 2)
    }


# ------------------------------------------------------------------------------
# 4. MASTER EXPERIMENT EXECUTION PIPELINE
# ------------------------------------------------------------------------------
def run_experiment():
    print("=" * 80)
    print("[RESEARCH STUDY] EUR/USD: THE CLOCK VS ALPHA DILEMMA")
    print("Comparing Model A (Status Quo), Model B (No Hour), and Model C (Quant Best Practice)")
    print("=" * 80)

    # 1. Load Data
    parquet_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    if not parquet_path.exists():
        raise FileNotFoundError(f"Missing {parquet_path}")

    print(f"Loading {parquet_path.name}...")
    raw_df = pd.read_parquet(parquet_path)
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    print(f"Loaded {len(raw_df):,} candles: {raw_df['time'].iloc[0]} to {raw_df['time'].iloc[-1]}")

    # Align macro features
    print("Aligning macroeconomic drivers (DXY, US10Y, SPY, VIX, Gold)...")
    m_df = align_macro_features(raw_df, "EURUSD")

    # Define target: 8-bar horizon forward return (2 hours)
    fwd_ret = m_df["close"].shift(-8) - m_df["close"]
    y_full = (fwd_ret > 0).astype(int)

    # Train / Test Split:
    # In-Sample (Train): 2022-09-08 to 2025-12-31
    # Out-of-Sample (Test): 2026-01-01 to 2026-09-25 (Forward validation)
    split_date = pd.Timestamp("2026-01-01", tz="UTC")
    train_mask = (m_df["time"] < split_date) & ~np.isnan(fwd_ret) & (m_df.index >= 100)
    test_mask = (m_df["time"] >= split_date) & ~np.isnan(fwd_ret)

    print(f"\nDataset Partition:")
    print(f"  In-Sample (Train):  {train_mask.sum():,} bars (2022 to end of 2025)")
    print(f"  Out-of-Sample (Test): {test_mask.sum():,} bars (2026 Walk-Forward)")

    # Session hours filter for EUR/USD
    sess_tuples = [(7, 11), (16, 20)]
    hours = pd.to_datetime(m_df["time"], utc=True).dt.hour
    is_session_bar = hours.isin(list(range(7, 11)) + list(range(16, 20)))

    results_summary = {}

    # ==========================================================================
    # EXPERIMENT 1: MODEL A (STATUS QUO BASELINE)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[1/3] TRAINING MODEL A: Status Quo Production Baseline (25 feats, 24h continuous)")
    print("-" * 80)
    XA, timesA, closeA, colsA = build_dataset_model_a(m_df)
    
    # Model A trains on ALL 24 hours of data
    XA_tr = XA[train_mask]
    yA_tr = y_full[train_mask].values
    timesA_tr = timesA[train_mask]
    weightsA = compute_sample_weights(timesA_tr, 540.0)

    clf_A = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    clf_A.fit(XA_tr, yA_tr, sample_weight=weightsA)

    # Feature Importance
    imps_A = clf_A.feature_importances_
    tot_A = sum(imps_A)
    fi_A = sorted(zip(colsA, imps_A), key=lambda x: x[1], reverse=True)
    hour_rank_A = [i+1 for i, (f, imp) in enumerate(fi_A) if f == "hour"][0]
    hour_pct_A = (clf_A.feature_importances_[colsA.index("hour")] / tot_A) * 100.0

    print(f"Model A Feature Count: {len(colsA)}")
    print(f"  'hour' feature split rank: #{hour_rank_A} ({hour_pct_A:.2f}% of total tree capacity)")
    print(f"  Top 5 features: {[x[0] for x in fi_A[:5]]}")

    # Evaluate on OOS Test Data
    XA_te = XA[test_mask]
    yA_te = y_full[test_mask].values
    probs_A_oos = clf_A.predict_proba(XA_te)[:, 1]
    
    loss_A = log_loss(yA_te, probs_A_oos)
    brier_A = brier_score_loss(yA_te, probs_A_oos)
    auc_A = roc_auc_score(yA_te, probs_A_oos)
    high_conv_mask_A = (probs_A_oos >= 0.55) | (probs_A_oos <= 0.35)
    high_conv_acc_A = np.mean((probs_A_oos[high_conv_mask_A] >= 0.50) == yA_te[high_conv_mask_A]) * 100.0 if np.sum(high_conv_mask_A) > 0 else 50.0

    # Backtest OOS Test Data (filtered to session hours)
    df_oos = m_df[test_mask].reset_index(drop=True)
    bt_A = run_fast_backtest(df_oos, probs_A_oos, allowed_hours=sess_tuples)
    print(f"OOS Validation: Log-Loss={loss_A:.4f} | Brier={brier_A:.4f} | AUC={auc_A:.4f} | High-Conv Acc={high_conv_acc_A:.1f}%")
    print(f"OOS Trading:    Trades={bt_A['trades']} | Win Rate={bt_A['win_rate']:.1f}% | Profit Factor={bt_A['profit_factor']:.2f} | Net Pips={bt_A['total_pips']:+.1f}p | Max DD={bt_A['max_drawdown_pips']:.1f}p")

    # ==========================================================================
    # EXPERIMENT 2: MODEL B (SESSION-FILTERED, NO RAW HOUR)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[2/3] TRAINING MODEL B: Session-Filtered Training, No Raw 'hour'")
    print("-" * 80)
    XB, timesB, closeB, colsB = build_dataset_model_b(m_df)

    # Model B trains ONLY on active session bars
    train_mask_B = train_mask & is_session_bar
    XB_tr = XB[train_mask_B]
    yB_tr = y_full[train_mask_B].values
    timesB_tr = timesB[train_mask_B]
    weightsB = compute_sample_weights(timesB_tr, 540.0)

    clf_B = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    clf_B.fit(XB_tr, yB_tr, sample_weight=weightsB)

    imps_B = clf_B.feature_importances_
    tot_B = sum(imps_B)
    fi_B = sorted(zip(colsB, imps_B), key=lambda x: x[1], reverse=True)

    print(f"Model B Feature Count: {len(colsB)} (hour stripped)")
    print(f"  Top 5 features: {[x[0] for x in fi_B[:5]]}")

    # Evaluate on OOS Test Data
    XB_te = XB[test_mask]
    yB_te = y_full[test_mask].values
    probs_B_oos = clf_B.predict_proba(XB_te)[:, 1]

    loss_B = log_loss(yB_te, probs_B_oos)
    brier_B = brier_score_loss(yB_te, probs_B_oos)
    auc_B = roc_auc_score(yB_te, probs_B_oos)
    high_conv_mask_B = (probs_B_oos >= 0.55) | (probs_B_oos <= 0.35)
    high_conv_acc_B = np.mean((probs_B_oos[high_conv_mask_B] >= 0.50) == yB_te[high_conv_mask_B]) * 100.0 if np.sum(high_conv_mask_B) > 0 else 50.0

    bt_B = run_fast_backtest(df_oos, probs_B_oos, allowed_hours=sess_tuples)
    print(f"OOS Validation: Log-Loss={loss_B:.4f} | Brier={brier_B:.4f} | AUC={auc_B:.4f} | High-Conv Acc={high_conv_acc_B:.1f}%")
    print(f"OOS Trading:    Trades={bt_B['trades']} | Win Rate={bt_B['win_rate']:.1f}% | Profit Factor={bt_B['profit_factor']:.2f} | Net Pips={bt_B['total_pips']:+.1f}p | Max DD={bt_B['max_drawdown_pips']:.1f}p")

    # ==========================================================================
    # EXPERIMENT 3: MODEL C (RECOMMENDED QUANT ARCHITECTURE)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[3/3] TRAINING MODEL C: Session-Filtered + Cyclical & Microstructure Features")
    print("-" * 80)
    XC, timesC, closeC, colsC = build_dataset_model_c(m_df)

    # Model C trains ONLY on active session bars
    train_mask_C = train_mask & is_session_bar
    XC_tr = XC[train_mask_C]
    yC_tr = y_full[train_mask_C].values
    timesC_tr = timesC[train_mask_C]
    weightsC = compute_sample_weights(timesC_tr, 540.0)

    clf_C = lgb.LGBMClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=5, num_leaves=24,
        subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
    )
    clf_C.fit(XC_tr, yC_tr, sample_weight=weightsC)

    imps_C = clf_C.feature_importances_
    tot_C = sum(imps_C)
    fi_C = sorted(zip(colsC, imps_C), key=lambda x: x[1], reverse=True)

    print(f"Model C Feature Count: {len(colsC)}")
    print(f"  Top 5 features: {[x[0] for x in fi_C[:5]]}")

    # Evaluate on OOS Test Data
    XC_te = XC[test_mask]
    yC_te = y_full[test_mask].values
    probs_C_oos = clf_C.predict_proba(XC_te)[:, 1]

    loss_C = log_loss(yC_te, probs_C_oos)
    brier_C = brier_score_loss(yC_te, probs_C_oos)
    auc_C = roc_auc_score(yC_te, probs_C_oos)
    high_conv_mask_C = (probs_C_oos >= 0.55) | (probs_C_oos <= 0.35)
    high_conv_acc_C = np.mean((probs_C_oos[high_conv_mask_C] >= 0.50) == yC_te[high_conv_mask_C]) * 100.0 if np.sum(high_conv_mask_C) > 0 else 50.0

    bt_C = run_fast_backtest(df_oos, probs_C_oos, allowed_hours=sess_tuples)
    print(f"OOS Validation: Log-Loss={loss_C:.4f} | Brier={brier_C:.4f} | AUC={auc_C:.4f} | High-Conv Acc={high_conv_acc_C:.1f}%")
    print(f"OOS Trading:    Trades={bt_C['trades']} | Win Rate={bt_C['win_rate']:.1f}% | Profit Factor={bt_C['profit_factor']:.2f} | Net Pips={bt_C['total_pips']:+.1f}p | Max DD={bt_C['max_drawdown_pips']:.1f}p")

    # ==========================================================================
    # SAVE RESEARCH MODELS (ISOLATED)
    # ==========================================================================
    joblib.dump({"model": clf_A, "features": colsA}, MODEL_SAVE_DIR / "model_A_baseline.joblib")
    joblib.dump({"model": clf_B, "features": colsB}, MODEL_SAVE_DIR / "model_B_session_only.joblib")
    joblib.dump({"model": clf_C, "features": colsC}, MODEL_SAVE_DIR / "model_C_recommended.joblib")

    # Export Results Dictionary
    final_results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_A": {
            "name": "Model A (Status Quo 24h Baseline)",
            "features_count": len(colsA),
            "hour_pct": round(hour_pct_A, 2),
            "top_features": [f"{f} ({imp/tot_A*100:.1f}%)" for f, imp in fi_A[:5]],
            "log_loss": round(loss_A, 4),
            "brier_score": round(brier_A, 4),
            "auc": round(auc_A, 4),
            "high_conv_acc": round(high_conv_acc_A, 2),
            "backtest": bt_A
        },
        "model_B": {
            "name": "Model B (Session Filtered, No Hour)",
            "features_count": len(colsB),
            "top_features": [f"{f} ({imp/tot_B*100:.1f}%)" for f, imp in fi_B[:5]],
            "log_loss": round(loss_B, 4),
            "brier_score": round(brier_B, 4),
            "auc": round(auc_B, 4),
            "high_conv_acc": round(high_conv_acc_B, 2),
            "backtest": bt_B
        },
        "model_C": {
            "name": "Model C (Session Filtered + Cyclical & Microstructure)",
            "features_count": len(colsC),
            "top_features": [f"{f} ({imp/tot_C*100:.1f}%)" for f, imp in fi_C[:5]],
            "log_loss": round(loss_C, 4),
            "brier_score": round(brier_C, 4),
            "auc": round(auc_C, 4),
            "high_conv_acc": round(high_conv_acc_C, 2),
            "backtest": bt_C
        }
    }

    results_path = EXP_DIR / "results.json"
    with open(results_path, "w") as f:
        json.dump(final_results, f, indent=2)

    print("\n" + "=" * 80)
    print("[COMPLETE] EXPERIMENT SUMMARY SCORECARD:")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Model A (Status Quo)':<20} | {'Model B (No Hour)':<20} | {'Model C (Recommended)':<20}")
    print("-" * 92)
    s_focus_A = f"Hour: {hour_pct_A:.1f}% splits"
    s_hacc_A = f"{high_conv_acc_A:.1f}%"
    s_hacc_B = f"{high_conv_acc_B:.1f}%"
    s_hacc_C = f"{high_conv_acc_C:.1f}%"
    s_wr_A = f"{bt_A['win_rate']:.1f}%"
    s_wr_B = f"{bt_B['win_rate']:.1f}%"
    s_wr_C = f"{bt_C['win_rate']:.1f}%"
    s_pips_A = f"{bt_A['total_pips']:+.1f}p"
    s_pips_B = f"{bt_B['total_pips']:+.1f}p"
    s_pips_C = f"{bt_C['total_pips']:+.1f}p"
    s_dd_A = f"{bt_A['max_drawdown_pips']:.1f}p"
    s_dd_B = f"{bt_B['max_drawdown_pips']:.1f}p"
    s_dd_C = f"{bt_C['max_drawdown_pips']:.1f}p"

    print(f"{'Tree Feature Focus':<25} | {s_focus_A:<20} | {'Alpha Only':<20} | {'Microstructure/Cyc':<20}")
    print(f"{'OOS Log-Loss':<25} | {loss_A:<20.4f} | {loss_B:<20.4f} | {loss_C:<20.4f}")
    print(f"{'OOS Brier Score':<25} | {brier_A:<20.4f} | {brier_B:<20.4f} | {brier_C:<20.4f}")
    print(f"{'OOS High-Conv Accuracy':<25} | {s_hacc_A:<20} | {s_hacc_B:<20} | {s_hacc_C:<20}")
    print(f"{'OOS Win Rate':<25} | {s_wr_A:<20} | {s_wr_B:<20} | {s_wr_C:<20}")
    print(f"{'OOS Profit Factor':<25} | {bt_A['profit_factor']:^20.2f} | {bt_B['profit_factor']:^20.2f} | {bt_C['profit_factor']:^20.2f}")
    print(f"{'OOS Net Pips':<25} | {s_pips_A:<20} | {s_pips_B:<20} | {s_pips_C:<20}")
    print(f"{'OOS Max Drawdown':<25} | {s_dd_A:<20} | {s_dd_B:<20} | {s_dd_C:<20}")
    print(f"{'OOS Sharpe Ratio':<25} | {bt_A['sharpe']:^20.2f} | {bt_B['sharpe']:^20.2f} | {bt_C['sharpe']:^20.2f}")
    print("=" * 92)

    return final_results


if __name__ == "__main__":
    run_experiment()
