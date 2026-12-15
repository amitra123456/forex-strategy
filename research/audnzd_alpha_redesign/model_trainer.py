"""
Dedicated AUD/NZD Model Trainer & Experimentation Engine (ANT_FOREX Research)
Exclusively designed for AUD/NZD to optimize alpha signal generation, trade frequency,
and predictive power across diverse feature families and target formulations.
"""

import sys
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.audnzd_alpha_redesign.features import load_audnzd_m15, build_audnzd_features
from research.audnzd_alpha_redesign.labeling import compute_tbm_targets

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def compute_sample_weights(dates: pd.Series, half_life_days: float) -> np.ndarray:
    """Computes exponential decay sample weights based on bar timestamps."""
    if half_life_days <= 0 or np.isinf(half_life_days):
        return np.ones(len(dates), dtype=np.float32)
    t_seconds = pd.to_datetime(dates, utc=True).astype("int64") // 10**9
    t_max = t_seconds.max()
    dt_days = (t_max - t_seconds) / 86400.0
    decay_rate = np.log(2.0) / half_life_days
    weights = np.exp(-decay_rate * dt_days)
    return (weights / weights.mean()).astype(np.float32)


def generate_targets(
    df: pd.DataFrame,
    target_type: str = "tbm",
    tp_mult: float = 1.8,
    sl_mult: float = 1.8,
    horizon_bars: int = 12
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates target labels and valid boolean mask:
    - 'tbm': Triple Barrier Method (1 if long barrier hit first, 0 if short barrier hit first).
    - 'fwd_dir': Simple forward return direction (close[t+H] > close[t]).
    - 'fwd_filter': Forward return direction with noise band deadzone (|ret| > 0.15 * ATR).
    - 'mfe_mae': Max favorable excursion vs max adverse excursion superiority.
    """
    n = len(df)
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    open_p = df["open"].values

    prev_c = np.roll(close, 1)
    prev_c[0] = open_p[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    if target_type == "tbm":
        df_tbm = compute_tbm_targets(df, tp_atr_mult=tp_mult, sl_atr_mult=sl_mult, max_hold_bars=horizon_bars)
        y = df_tbm["target_directional"].values
        valid_mask = ~np.isnan(y)
        return y.astype(int), valid_mask

    elif target_type == "fwd_dir":
        fwd_ret = np.roll(close, -horizon_bars) - close
        y = (fwd_ret > 0).astype(int)
        valid_mask = np.ones(n, dtype=bool)
        valid_mask[-horizon_bars:] = False
        return y, valid_mask

    elif target_type == "fwd_filter":
        fwd_ret = np.roll(close, -horizon_bars) - close
        deadzone = 0.15 * atr
        y = np.full(n, np.nan)
        y[fwd_ret > deadzone] = 1.0
        y[fwd_ret < -deadzone] = 0.0
        valid_mask = ~np.isnan(y)
        valid_mask[-horizon_bars:] = False
        y_out = np.zeros(n, dtype=int)
        y_out[valid_mask] = y[valid_mask].astype(int)
        return y_out, valid_mask

    elif target_type == "mfe_mae":
        y = np.full(n, np.nan)
        for i in range(n - horizon_bars):
            cur_atr = max(atr[i], 1e-5)
            h_slice = high[i+1 : i+horizon_bars+1]
            l_slice = low[i+1 : i+horizon_bars+1]
            c_now = close[i]
            mfe_l = (h_slice.max() - c_now) / cur_atr
            mae_l = (c_now - l_slice.min()) / cur_atr
            mfe_s = (c_now - l_slice.min()) / cur_atr
            mae_s = (h_slice.max() - c_now) / cur_atr

            if mfe_l >= tp_mult and mae_l < sl_mult:
                y[i] = 1.0
            elif mfe_s >= tp_mult and mae_s < sl_mult:
                y[i] = 0.0
            else:
                y[i] = 1.0 if close[i+horizon_bars] > c_now else 0.0
        valid_mask = ~np.isnan(y)
        y_out = np.zeros(n, dtype=int)
        y_out[valid_mask] = y[valid_mask].astype(int)
        return y_out, valid_mask

    else:
        raise ValueError(f"Unknown target_type: {target_type}")


def train_lgbm_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    weights_train: Optional[np.ndarray] = None,
    params: Optional[Dict[str, Any]] = None
) -> lgb.LGBMClassifier:
    """Trains a production-grade LightGBM classifier with controlled regularization."""
    default_params = {
        "n_estimators": 280,
        "learning_rate": 0.035,
        "max_depth": 5,
        "num_leaves": 24,
        "min_child_samples": 60,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "reg_alpha": 0.25,
        "reg_lambda": 2.5,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1
    }
    if params:
        default_params.update(params)

    clf = lgb.LGBMClassifier(**default_params)
    clf.fit(X_train, y_train, sample_weight=weights_train)
    return clf


def cross_validate_model(
    X: pd.DataFrame,
    y: np.ndarray,
    dates: pd.Series,
    half_life_days: float = 365.0,
    n_splits: int = 5,
    lgb_params: Optional[Dict[str, Any]] = None
) -> Tuple[float, np.ndarray]:
    """
    Computes expanding-window out-of-fold predictions across TimeSeriesSplit.
    Returns (mean_cv_accuracy, oof_probabilities).
    """
    tscv = TimeSeriesSplit(n_splits=n_splits)
    oof_probs = np.full(len(X), np.nan, dtype=np.float32)
    scores = []

    for train_idx, val_idx in tscv.split(X):
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_va, y_val = X.iloc[val_idx], y[val_idx]
        dates_tr = dates.iloc[train_idx]

        w_tr = compute_sample_weights(dates_tr, half_life_days)
        clf = train_lgbm_model(X_tr, y_tr, weights_train=w_tr, params=lgb_params)

        val_probs = clf.predict_proba(X_va)[:, 1]
        oof_probs[val_idx] = val_probs
        acc = np.mean((val_probs >= 0.50).astype(int) == y_val)
        scores.append(acc)

    return float(np.mean(scores)), oof_probs
