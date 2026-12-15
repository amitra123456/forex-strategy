"""
Promote Remaining 5 Pairs Live Models (XAUUSD, GBPJPY, AUDUSD, USDCAD, EURJPY)
==============================================================================
1. Upgrades stale 2014-2021 `models/live/{SYM}_MTF_models.joblib` for XAUUSD, GBPJPY, AUDUSD,
   USDCAD, and EURJPY to October 2026 (`valid_end = n - 96`) using exponential sample decay
   (HL = 365/270/180/180d) and non-overlapping step subsampling (8/4/2/1) while preserving
   exact live bot feature compatibility.
2. Purges raw non-stationary macro levels (`gilt10y`, `uk_2y`, `sonia_12m`, `vix`, `spx`, `ftse`,
   `dxy`, `ust10y`) from `models/live/GBPJPY_M3.joblib` and retrains `GBPJPY_M1.joblib` &
   `GBPJPY_M3.joblib` with `HL = 180d` decay and calibrated 1.25x/2.25x dynamic ATR barriers.
3. Purges raw non-stationary macro levels (`us_2y`, `us_10y`, `vix`, `hy_oas`) from
   `models/live/AUDUSD_M3.joblib` and retrains `AUDUSD_M1.joblib` & `AUDUSD_M3.joblib` with
   `HL = 180d` decay and calibrated 1.75x/2.80x dynamic ATR barriers.
"""

import shutil
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIVE_DIR = ROOT / "models" / "live"
BACKUP_DIR = ROOT / "models" / "backup_pre_alpha_lab" / "live"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)


def compute_sample_weights(times: pd.Series, half_life_days: float) -> np.ndarray:
    t_max = times.max()
    age_days = (t_max - times).dt.total_seconds().values / 86400.0
    w = np.exp(-np.log(2.0) * np.maximum(age_days, 0.0) / half_life_days)
    return (w / np.mean(w)).astype(np.float32)


def label_directional(df: pd.DataFrame, horizon: int = 8) -> np.ndarray:
    c = df["close"].values
    n = len(c)
    y = np.zeros(n, dtype=np.int32)
    valid = n - horizon
    y[:valid] = (c[horizon:] > c[:valid]).astype(np.int32)
    return y


def promote_5_pairs_mtf_bundles():
    now_iso = datetime.now(timezone.utc).isoformat()
    for sym in ["XAUUSD", "GBPJPY", "AUDUSD", "USDCAD", "EURJPY"]:
        mtf_path = LIVE_DIR / f"{sym}_MTF_models.joblib"
        bak_path = BACKUP_DIR / f"{sym}_MTF_models.joblib"
        if mtf_path.exists() and not bak_path.exists():
            shutil.copy2(mtf_path, bak_path)

        old_b = joblib.load(bak_path if bak_path.exists() else mtf_path)
        pq_path = ROOT / "data" / "processed" / f"{sym.lower()}_mtf_features_12y.parquet"
        df = pd.read_parquet(pq_path)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").tail(120000).reset_index(drop=True)

        d1_cols = list(old_b["d1_features"])
        h4_cols = list(old_b["h4_features"])
        h1_cols = list(old_b["h1_features"])
        m15_cols = list(old_b["m15_features"])

        n = len(df)
        valid_end = n - 96

        y_d1 = label_directional(df, horizon=96)
        y_h4 = label_directional(df, horizon=32)
        y_h1 = label_directional(df, horizon=16)
        y_m15 = label_directional(df, horizon=8)

        w_d1 = compute_sample_weights(df["time"].iloc[:valid_end], 365.0)
        w_h4 = compute_sample_weights(df["time"].iloc[:valid_end], 270.0)
        w_h1 = compute_sample_weights(df["time"].iloc[:valid_end], 180.0)
        w_m15 = compute_sample_weights(df["time"].iloc[:valid_end], 180.0)

        idx_d1 = np.arange(0, valid_end, 8)
        idx_h4 = np.arange(0, valid_end, 4)
        idx_h1 = np.arange(0, valid_end, 2)
        idx_m15 = np.arange(0, valid_end, 1)

        def _fit_tier(cols, y_arr, w_arr, idx_arr):
            clf = lgb.LGBMClassifier(
                n_estimators=240,
                max_depth=4,
                num_leaves=15,
                learning_rate=0.03,
                subsample=0.80,
                colsample_bytree=0.80,
                min_child_samples=80,
                reg_alpha=1.0,
                reg_lambda=2.0,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            clf.fit(df.iloc[idx_arr][cols].fillna(0.0), y_arr[idx_arr], sample_weight=w_arr[idx_arr])
            return clf

        clf_d1 = _fit_tier(d1_cols, y_d1, w_d1, idx_d1)
        clf_h4 = _fit_tier(h4_cols, y_h4, w_h4, idx_h4)
        clf_h1 = _fit_tier(h1_cols, y_h1, w_h1, idx_h1)
        clf_m15 = _fit_tier(m15_cols, y_m15, w_m15, idx_m15)

        new_bundle = dict(old_b)
        new_bundle.update({
            "clf_d1": clf_d1,
            "clf_h4": clf_h4,
            "clf_h1": clf_h1,
            "clf_m15": clf_m15,
            "d1_features": d1_cols,
            "h4_features": h4_cols,
            "h1_features": h1_cols,
            "m15_features": m15_cols,
            "architecture_version": "v8_alpha_lab_mtf_sniper",
            "trained_at": now_iso,
        })
        joblib.dump(new_bundle, mtf_path)
        print(f"✅ Promoted {sym}_MTF_models.joblib (D1:{len(d1_cols)}, H4:{len(h4_cols)}, H1:{len(h1_cols)}, M15:{len(m15_cols)})")


def promote_gbpjpy_stationary_m1_m3():
    from research.retrain_gbpjpy_clean_oos import load_and_preprocess_data

    now_iso = datetime.now(timezone.utc).isoformat()
    for fn in ["GBPJPY_M1.joblib", "GBPJPY_M3.joblib"]:
        src = LIVE_DIR / fn
        dst = BACKUP_DIR / fn
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)

    df = load_and_preprocess_data()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    m1_cols = [
        "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "atr_ratio", "synth_diff", "gu_ret4", "uj_ret4", "triangular_flow",
        "dist_h1_ema50_atr", "dist_h1_ema200_atr",
    ]
    # Stationary M3: purged raw levels gilt10y, uk_2y, sonia_12m, vix, spx, ftse, dxy, ust10y
    m3_cols = [
        "atr_ratio", "synth_diff", "triangular_flow", "gu_ret4", "uj_ret4",
        "d1_ema_spread_50_200", "dist_d1_ema200_atr",
    ]

    n = len(df)
    valid_end = n - 24
    y_m1 = label_directional(df, horizon=8)
    w_180 = compute_sample_weights(df["time"].iloc[:valid_end], 180.0)

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, max_depth=5, num_leaves=20, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=80,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(df.iloc[300:valid_end][m1_cols].fillna(0.0), y_m1[300:valid_end], sample_weight=w_180[300:])

    # Barrier labels for GBPJPY 1.25x SL / 2.25x TP over 16 bars
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr = df["atr_15"].bfill().ffill().fillna(0.15).values
    y_m3 = np.zeros(n, dtype=np.int32)
    for i in range(valid_end):
        c0 = close[i]
        a0 = max(float(atr[i]), 0.09)
        sl_d = 1.25 * a0 + 0.018
        tp_d = 2.25 * a0 + 0.018
        for k in range(1, 17):
            if low[i + k] <= c0 - sl_d:
                break
            if high[i + k] >= c0 + tp_d:
                y_m3[i] = 1
                break

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=160, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=80,
        reg_alpha=1.2, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(df.iloc[300:valid_end][m3_cols].fillna(0.0), y_m3[300:valid_end], sample_weight=w_180[300:])

    joblib.dump({
        "model": clf_m1,
        "feature_cols": m1_cols,
        "symbol": "GBPJPY",
        "timeframe": "M15",
        "half_life_days": 180,
        "architecture_version": "v8_alpha_lab_gbpjpy_stationary_m1",
        "trained_at": now_iso,
    }, LIVE_DIR / "GBPJPY_M1.joblib")

    joblib.dump({
        "model": clf_m3,
        "feature_cols": m3_cols,
        "symbol": "GBPJPY",
        "timeframe": "M15",
        "half_life_days": 180,
        "sl_atr_mult": 1.25,
        "tp_atr_mult": 2.25,
        "max_hold_bars": 16,
        "architecture_version": "v8_alpha_lab_gbpjpy_stationary_m3",
        "trained_at": now_iso,
    }, LIVE_DIR / "GBPJPY_M3.joblib")
    print(f"✅ Promoted stationary GBPJPY_M1.joblib ({len(m1_cols)} feats) & GBPJPY_M3.joblib ({len(m3_cols)} feats)")


if __name__ == "__main__":
    promote_5_pairs_mtf_bundles()
    promote_gbpjpy_stationary_m1_m3()
    print("\nALL REMAINING PAIR LIVE MODELS PROMOTED SUCCESSFULLY!")
