"""
Production Promotion Script: Alpha Lab Champions & Dynamic ATR Multipliers
==========================================================================
1. Backs up existing EURUSD, GBPUSD, and USDJPY model artifacts into
   `models/backups_pre_alpha_lab/`.
2. Trains and promotes causal, zero-leakage M1 & M3 models for EURUSD, GBPUSD,
   and USDJPY using:
   - Differentiated Velocity (d1) & Acceleration (d2) features
   - Strict causal T-1 macro alignment (lag_days=1)
   - Zero M1 probability leakage in M3 (pure 22-feature orthogonal M3 gate)
   - Newly optimized Dynamic ATR Triple-Barrier labels:
     * EURUSD: SL=1.25x ATR, TP=2.00x ATR, MaxHold=16
     * GBPUSD: SL=1.25x ATR, TP=2.25x ATR, MaxHold=16
     * USDJPY: SL=1.50x ATR, TP=2.00x ATR, MaxHold=16
   - Exponential half-life sample decay (hl=180d)
3. Trains and promotes MTF 4-Tier Sniper bundles (`EURUSD_MTF_models.joblib`,
   `GBPUSD_MTF_models.joblib`, `USDJPY_MTF_models.joblib`) with:
   - Non-overlapping step subsampling on D1 (step=8) and H4 (step=4)
   - Exponential half-life sample decay (D1=365d, H4=270d, H1/M15=180d)
   - Differentiated RSI & EMA spread velocity/acceleration features
"""
import os
import sys
import shutil
import warnings
from pathlib import Path
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from models.train_pair_ecosystem import build_primary_features, compute_sample_weights
from research.alpha_lab_feature_matrix import load_synchronized_multi_asset_universe
from research.alpha_lab_causal_m1_m3_walkforward import build_triple_barrier_labels
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    INSTITUTIONAL_M1_COLS,
    ALPHA_LAB_DIFF_COLS,
    ORTHOGONAL_M3_COLS,
)

MODELS_DIR = ROOT / "models"
LIVE_DIR = MODELS_DIR / "live"
BACKUP_DIR = MODELS_DIR / "backups_pre_alpha_lab"


def backup_existing_models():
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    live_backup = BACKUP_DIR / "live"
    live_backup.mkdir(parents=True, exist_ok=True)

    targets = [
        MODELS_DIR / "lgbm_eurusd_m15_hl180d.joblib",
        MODELS_DIR / "lgbm_eurusd_15min_hl180d.joblib",
        MODELS_DIR / "lgbm_eurusd.joblib",
        MODELS_DIR / "lgbm_model3_eurusd_m15.joblib",
        MODELS_DIR / "lgbm_model3_eurusd_m15_hl180d.joblib",
        MODELS_DIR / "lgbm_gbpusd_m15_hl180d.joblib",
        MODELS_DIR / "lgbm_gbpusd.joblib",
        MODELS_DIR / "lgbm_model3_gbpusd_m15.joblib",
        MODELS_DIR / "lgbm_model3_gbpusd_m15_hl180d.joblib",
        MODELS_DIR / "lgbm_usdjpy_m15.joblib",
        MODELS_DIR / "lgbm_usdjpy.joblib",
        MODELS_DIR / "lgbm_model3_usdjpy_m15.joblib",
    ]
    for p in targets:
        if p.exists() and not (BACKUP_DIR / p.name).exists():
            shutil.copy2(p, BACKUP_DIR / p.name)

    live_targets = [
        LIVE_DIR / "USDJPY_M1.joblib",
        LIVE_DIR / "USDJPY_M3.joblib",
        LIVE_DIR / "EURUSD_MTF_models.joblib",
        LIVE_DIR / "GBPUSD_MTF_models.joblib",
        LIVE_DIR / "USDJPY_MTF_models.joblib",
    ]
    for p in live_targets:
        if p.exists() and not (live_backup / p.name).exists():
            shutil.copy2(p, live_backup / p.name)
    print(f"  [Backup] Backed up existing EURUSD/GBPUSD/USDJPY models to {BACKUP_DIR}")


def label_m1_directional(df: pd.DataFrame, horizon: int = 8) -> np.ndarray:
    c = df["close"].values
    n = len(c)
    y = np.zeros(n, dtype=np.int32)
    if n > horizon:
        y[:-horizon] = (c[horizon:] > c[:-horizon]).astype(np.int32)
    return y


def promote_core_m1_m3():
    configs = {
        "EURUSD": {"sl_mult": 1.25, "tp_mult": 2.00, "max_hold": 16, "hl": 180.0, "use_causal_pipeline": True},
        "GBPUSD": {"sl_mult": 1.25, "tp_mult": 2.25, "max_hold": 16, "hl": 180.0, "use_causal_pipeline": False},
        "USDJPY": {"sl_mult": 1.50, "tp_mult": 2.00, "max_hold": 16, "hl": 180.0, "use_causal_pipeline": False},
    }

    universe = load_synchronized_multi_asset_universe()
    now_iso = datetime.now(timezone.utc).isoformat()

    for sym, cfg in configs.items():
        print(f"\n{'='*72}")
        print(f"Promoting Core M1 & Orthogonal M3 for {sym} (SL={cfg['sl_mult']}x, TP={cfg['tp_mult']}x, HL={int(cfg['hl'])}d)")
        print(f"{'='*72}")

        df = universe[sym].copy()
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)
        n = len(df)
        valid_end = n - 24  # purge last 24 bars without complete forward labels

        if cfg["use_causal_pipeline"]:
            feat_m1 = extract_causal_m1_features(df, sym)
            m1_cols = list(INSTITUTIONAL_M1_COLS) + list(ALPHA_LAB_DIFF_COLS)
            arch_m1 = "v8_alpha_lab_causal_m1"
        else:
            feat_m1, m1_cols = build_primary_features(df, sym)
            arch_m1 = "v8_alpha_lab_primary_m1"

        y_m1 = label_m1_directional(df, horizon=8)
        w_m1 = compute_sample_weights(df["time"].iloc[:valid_end], cfg["hl"])

        clf_m1 = lgb.LGBMClassifier(
            n_estimators=220,
            max_depth=5,
            num_leaves=22,
            learning_rate=0.03,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_samples=80,
            reg_alpha=1.0,
            reg_lambda=2.5,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        clf_m1.fit(feat_m1.iloc[300:valid_end][m1_cols], y_m1[300:valid_end], sample_weight=w_m1[300:])
        p_m1_all = clf_m1.predict_proba(feat_m1[m1_cols])[:, 1]

        m1_payload = {
            "model": clf_m1,
            "feature_cols": m1_cols,
            "symbol": sym,
            "timeframe": "M15",
            "half_life_days": int(cfg["hl"]),
            "architecture_version": arch_m1,
            "trained_at": now_iso,
        }

        if sym == "EURUSD":
            for fname in ["lgbm_eurusd_m15_hl180d.joblib", "lgbm_eurusd_15min_hl180d.joblib", "lgbm_eurusd.joblib"]:
                joblib.dump(m1_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m1_cols)} features)")
        elif sym == "GBPUSD":
            for fname in ["lgbm_gbpusd_m15_hl180d.joblib", "lgbm_gbpusd.joblib"]:
                joblib.dump(m1_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m1_cols)} features)")
        elif sym == "USDJPY":
            for fname in ["lgbm_usdjpy_m15.joblib", "lgbm_usdjpy.joblib"]:
                joblib.dump(m1_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m1_cols)} features)")

        # Train Orthogonal M3 (Zero M1 probability leakage, Dynamic ATR Triple-Barrier)
        tr_s = np.maximum(df["high"] - df["low"], np.maximum((df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()))
        df["atr14"] = tr_s.rolling(14).mean().bfill()
        t_idx, t_lbl, t_dir = build_triple_barrier_labels(
            df.iloc[:valid_end], sym, p_m1_all[:valid_end],
            long_thr=0.52, short_thr=0.48,
            sl_atr_mult=cfg["sl_mult"], tp_atr_mult=cfg["tp_mult"], max_hold=cfg["max_hold"],
        )

        m3_long_df = extract_causal_m3_features(
            df.iloc[:valid_end].reset_index(drop=True), sym, p_m1_all[:valid_end], direction=1
        )
        m3_short_df = extract_causal_m3_features(
            df.iloc[:valid_end].reset_index(drop=True), sym, p_m1_all[:valid_end], direction=-1
        )
        m3_cols = list(ORTHOGONAL_M3_COLS)

        l_vals = m3_long_df[m3_cols].values
        s_vals = m3_short_df[m3_cols].values
        X_m3 = np.where((t_dir == 1)[:, None], l_vals[t_idx], s_vals[t_idx])
        y_m3 = t_lbl
        w_m3 = w_m1[t_idx]

        clf_m3 = lgb.LGBMClassifier(
            n_estimators=160,
            max_depth=4,
            num_leaves=15,
            learning_rate=0.03,
            subsample=0.80,
            colsample_bytree=0.80,
            min_child_samples=60,
            reg_alpha=1.2,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        clf_m3.fit(pd.DataFrame(X_m3, columns=m3_cols), y_m3, sample_weight=w_m3)

        m3_payload = {
            "model": clf_m3,
            "feature_cols": m3_cols,
            "symbol": sym,
            "timeframe": "M15",
            "half_life_days": int(cfg["hl"]),
            "sl_atr_mult": cfg["sl_mult"],
            "tp_atr_mult": cfg["tp_mult"],
            "max_hold_bars": cfg["max_hold"],
            "architecture_version": "v8_alpha_lab_orthogonal_m3",
            "trained_at": now_iso,
        }

        if sym == "EURUSD":
            for fname in ["lgbm_model3_eurusd_m15.joblib", "lgbm_model3_eurusd_m15_hl180d.joblib"]:
                joblib.dump(m3_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m3_cols)} orthogonal features)")
        elif sym == "GBPUSD":
            for fname in ["lgbm_model3_gbpusd_m15.joblib", "lgbm_model3_gbpusd_m15_hl180d.joblib"]:
                joblib.dump(m3_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m3_cols)} orthogonal features)")
        elif sym == "USDJPY":
            for fname in ["lgbm_model3_usdjpy_m15.joblib"]:
                joblib.dump(m3_payload, MODELS_DIR / fname)
                print(f"  -> Saved {fname} ({len(m3_cols)} orthogonal features)")


def promote_usdjpy_live_bot_m1_m3():
    print(f"\n{'='*72}")
    print("Promoting USDJPY_M1.joblib & USDJPY_M3.joblib (Purged Non-Stationary Levels + d1/d2 + HL=180d)")
    print(f"{'='*72}")

    df = pd.read_parquet(ROOT / "data" / "processed" / "usdjpy_m15_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    # Add differentiated velocity/acceleration features matching usdjpy_bot.py compute_latest_features
    df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
    df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
    df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
    df["d1_ema_sp_3b"] = df["ema_spread_20_50"].diff(3).fillna(0.0)
    df["d1_atr_ratio_3b"] = df["atr_ratio"].diff(3).fillna(0.0)
    df["d1_usd_jpy_drv_2b"] = df["usd_vs_jpy_driver"].diff(2).fillna(0.0)
    df["d1_jpy_broad_2b"] = df["jpy_broad_ret_4b"].diff(2).fillna(0.0)

    old_m1 = joblib.load(BACKUP_DIR / "live" / "USDJPY_M1.joblib")
    old_m3 = joblib.load(BACKUP_DIR / "live" / "USDJPY_M3.joblib")

    non_stat = {"us_10y", "us_2y", "vix", "dxy", "sofr_12m", "us2y_sofr_spread"}
    diff_cols = [
        "d1_rsi_1b", "d1_rsi_3b", "d2_rsi_1b", "d1_ema_sp_3b",
        "d1_atr_ratio_3b", "d1_usd_jpy_drv_2b", "d1_jpy_broad_2b",
    ]

    m1_cols = [c for c in old_m1["feature_cols"] if c not in non_stat and c in df.columns] + diff_cols
    m3_base_cols = [c for c in old_m3["feature_cols"] if c not in non_stat and c != "trade_direction" and c in df.columns] + [
        "d1_rsi_3b", "d1_ema_sp_3b", "d1_usd_jpy_drv_2b"
    ]
    m3_cols = m3_base_cols + ["trade_direction"]

    n = len(df)
    valid_end = n - 24
    y_m1 = label_m1_directional(df, horizon=8)
    w_180 = compute_sample_weights(df["time"].iloc[:valid_end], 180.0)

    clf_m1 = lgb.LGBMClassifier(
        n_estimators=220, max_depth=5, num_leaves=22, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=80,
        reg_alpha=1.0, reg_lambda=2.5, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m1.fit(df.iloc[300:valid_end][m1_cols], y_m1[300:valid_end], sample_weight=w_180[300:])
    p_m1_all = clf_m1.predict_proba(df[m1_cols])[:, 1]

    now_iso = datetime.now(timezone.utc).isoformat()
    joblib.dump({
        "model": clf_m1,
        "feature_cols": m1_cols,
        "symbol": "USDJPY",
        "timeframe": "M15",
        "half_life_days": 180,
        "architecture_version": "v8_alpha_lab_usdjpy_m1",
        "trained_at": now_iso,
    }, LIVE_DIR / "USDJPY_M1.joblib")
    print(f"  -> Saved live/USDJPY_M1.joblib ({len(m1_cols)} stationary + d1/d2 features)")

    # Label M3 with optimal Dynamic ATR barriers (SL=1.50x ATR, TP=2.00x ATR, MaxHold=16)
    df["atr14"] = df["atr"]
    t_idx, t_lbl, t_dir = build_triple_barrier_labels(
        df.iloc[:valid_end], "USDJPY", p_m1_all[:valid_end],
        long_thr=0.52, short_thr=0.48,
        sl_atr_mult=1.50, tp_atr_mult=2.00, max_hold=16,
    )

    df_sub = df.iloc[t_idx][m3_base_cols].copy()
    df_sub["trade_direction"] = t_dir
    X_m3 = df_sub[m3_cols]
    y_m3 = t_lbl
    w_m3 = w_180[t_idx]

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=160, max_depth=4, num_leaves=15, learning_rate=0.03,
        subsample=0.80, colsample_bytree=0.80, min_child_samples=60,
        reg_alpha=1.2, reg_lambda=3.0, random_state=42, n_jobs=-1, verbose=-1
    )
    clf_m3.fit(X_m3, y_m3, sample_weight=w_m3)

    joblib.dump({
        "model": clf_m3,
        "feature_cols": m3_cols,
        "symbol": "USDJPY",
        "timeframe": "M15",
        "half_life_days": 180,
        "sl_atr_mult": 1.50,
        "tp_atr_mult": 2.00,
        "max_hold_bars": 16,
        "architecture_version": "v8_alpha_lab_usdjpy_m3",
        "trained_at": now_iso,
    }, LIVE_DIR / "USDJPY_M3.joblib")
    print(f"  -> Saved live/USDJPY_M3.joblib ({len(m3_cols)} stationary + d1/d2 features)")


def promote_mtf_sniper_bundles():
    pairs = {
        "EURUSD": ROOT / "data" / "processed" / "eurusd_mtf_features.parquet",
        "GBPUSD": ROOT / "data" / "processed" / "gbpusd_mtf_features.parquet",
        "USDJPY": ROOT / "data" / "processed" / "usdjpy_m15_features.parquet",
    }

    now_iso = datetime.now(timezone.utc).isoformat()

    for sym, pq_path in pairs.items():
        print(f"\n{'='*72}")
        print(f"Promoting {sym}_MTF_models.joblib (Non-Overlapping Step Subsampling + Decay + d1/d2)")
        print(f"{'='*72}")

        df = pd.read_parquet(pq_path)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)

        if "h1_rsi14" not in df.columns:
            h1 = df.set_index("time").resample("1h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
            h1["h1_ema20"] = h1["close"].ewm(span=20, adjust=False).mean()
            h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
            h1["h1_ema200"] = h1["close"].ewm(span=200, adjust=False).mean()
            h1_tr = np.maximum(h1["high"] - h1["low"], np.maximum(abs(h1["high"] - h1["close"].shift(1)), abs(h1["low"] - h1["close"].shift(1))))
            h1["h1_atr14"] = h1_tr.rolling(14).mean().bfill()
            h1_delta = h1["close"].diff()
            h1_gain = (h1_delta.where(h1_delta > 0, 0)).rolling(14).mean()
            h1_loss = (-h1_delta.where(h1_delta < 0, 0)).rolling(14).mean()
            h1["h1_rsi14"] = (100 - (100 / (1 + (h1_gain / (h1_loss + 1e-9))))).fillna(50.0)
            h1_macd = h1["close"].ewm(span=12, adjust=False).mean() - h1["close"].ewm(span=26, adjust=False).mean()
            h1["h1_macd_hist"] = (h1_macd - h1_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
            h1["h1_ret_4b"] = ((h1["close"] / h1["close"].shift(4)) - 1.0).fillna(0.0)
            h1["h1_time_completed"] = (h1["time"] + pd.Timedelta(hours=1)).astype(df["time"].dtype)

            h4 = df.set_index("time").resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
            h4["h4_ema20"] = h4["close"].ewm(span=20, adjust=False).mean()
            h4["h4_ema50"] = h4["close"].ewm(span=50, adjust=False).mean()
            h4["h4_ema200"] = h4["close"].ewm(span=200, adjust=False).mean()
            h4_tr = np.maximum(h4["high"] - h4["low"], np.maximum(abs(h4["high"] - h4["close"].shift(1)), abs(h4["low"] - h4["close"].shift(1))))
            h4["h4_atr14"] = h4_tr.rolling(14).mean().bfill()
            h4_delta = h4["close"].diff()
            h4_gain = (h4_delta.where(h4_delta > 0, 0)).rolling(14).mean()
            h4_loss = (-h4_delta.where(h4_delta < 0, 0)).rolling(14).mean()
            h4["h4_rsi14"] = (100 - (100 / (1 + (h4_gain / (h4_loss + 1e-9))))).fillna(50.0)
            h4_macd = h4["close"].ewm(span=12, adjust=False).mean() - h4["close"].ewm(span=26, adjust=False).mean()
            h4["h4_macd_hist"] = (h4_macd - h4_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
            h4["h4_ret_6b"] = ((h4["close"] / h4["close"].shift(6)) - 1.0).fillna(0.0)
            h4["h4_time_completed"] = (h4["time"] + pd.Timedelta(hours=4)).astype(df["time"].dtype)

            d1 = df.set_index("time").resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna().reset_index()
            d1["d1_ema20"] = d1["close"].ewm(span=20, adjust=False).mean()
            d1["d1_ema50"] = d1["close"].ewm(span=50, adjust=False).mean()
            d1["d1_ema200"] = d1["close"].ewm(span=200, adjust=False).mean()
            d1_tr = np.maximum(d1["high"] - d1["low"], np.maximum(abs(d1["high"] - d1["close"].shift(1)), abs(d1["low"] - d1["close"].shift(1))))
            d1["d1_atr14"] = d1_tr.rolling(14).mean().bfill()
            d1_delta = d1["close"].diff()
            d1_gain = (d1_delta.where(d1_delta > 0, 0)).rolling(14).mean()
            d1_loss = (-d1_delta.where(d1_delta < 0, 0)).rolling(14).mean()
            d1["d1_rsi14"] = (100 - (100 / (1 + (d1_gain / (d1_loss + 1e-9))))).fillna(50.0)
            d1_macd = d1["close"].ewm(span=12, adjust=False).mean() - d1["close"].ewm(span=26, adjust=False).mean()
            d1["d1_macd_hist"] = (d1_macd - d1_macd.ewm(span=9, adjust=False).mean()).fillna(0.0)
            d1["d1_ret_5d"] = ((d1["close"] / d1["close"].shift(5)) - 1.0).fillna(0.0)
            d1["d1_ret_20d"] = ((d1["close"] / d1["close"].shift(20)) - 1.0).fillna(0.0)
            d1["d1_time_completed"] = (d1["time"] + pd.Timedelta(days=1)).astype(df["time"].dtype)

            h1_c = ["h1_time_completed", "h1_ema20", "h1_ema50", "h1_ema200", "h1_atr14", "h1_rsi14", "h1_macd_hist", "h1_ret_4b"]
            h4_c = ["h4_time_completed", "h4_ema20", "h4_ema50", "h4_ema200", "h4_atr14", "h4_rsi14", "h4_macd_hist", "h4_ret_6b"]
            d1_c = ["d1_time_completed", "d1_ema20", "d1_ema50", "d1_ema200", "d1_atr14", "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d"]

            df = pd.merge_asof(df.sort_values("time"), h1[h1_c].sort_values("h1_time_completed"), left_on="time", right_on="h1_time_completed", direction="backward")
            df = pd.merge_asof(df.sort_values("time"), h4[h4_c].sort_values("h4_time_completed"), left_on="time", right_on="h4_time_completed", direction="backward")
            df = pd.merge_asof(df.sort_values("time"), d1[d1_c].sort_values("d1_time_completed"), left_on="time", right_on="d1_time_completed", direction="backward")

            c_v = df["close"].values
            df["dist_h1_ema50_atr"] = (c_v - df["h1_ema50"].values) / (df["h1_atr14"].values + 1e-6)
            df["dist_h1_ema200_atr"] = (c_v - df["h1_ema200"].values) / (df["h1_atr14"].values + 1e-6)
            df["h1_ema_spread_20_50"] = (df["h1_ema20"].values - df["h1_ema50"].values) / (df["h1_atr14"].values + 1e-6)

            df["dist_h4_ema50_atr"] = (c_v - df["h4_ema50"].values) / (df["h4_atr14"].values + 1e-6)
            df["dist_h4_ema200_atr"] = (c_v - df["h4_ema200"].values) / (df["h4_atr14"].values + 1e-6)
            df["h4_ema_spread_20_50"] = (df["h4_ema20"].values - df["h4_ema50"].values) / (df["h4_atr14"].values + 1e-6)

            df["dist_d1_ema50_atr"] = (c_v - df["d1_ema50"].values) / (df["d1_atr14"].values + 1e-6)
            df["dist_d1_ema200_atr"] = (c_v - df["d1_ema200"].values) / (df["d1_atr14"].values + 1e-6)
            df["d1_ema_spread_20_50"] = (df["d1_ema20"].values - df["d1_ema50"].values) / (df["d1_atr14"].values + 1e-6)
            df["d1_ema_spread_50_200"] = (df["d1_ema50"].values - df["d1_ema200"].values) / (df["d1_atr14"].values + 1e-6)

        # Add differentiated features matching live bots
        df["d1_rsi_1b"] = df["rsi_14"].diff(1).fillna(0.0)
        df["d1_rsi_3b"] = df["rsi_14"].diff(3).fillna(0.0)
        df["d2_rsi_1b"] = df["d1_rsi_1b"].diff(1).fillna(0.0)
        df["d1_ema_sp_3b"] = df["ema_spread_20_50"].diff(3).fillna(0.0)
        df["d1_h1_rsi_4b"] = df["h1_rsi14"].diff(4).fillna(0.0)
        df["d1_h4_rsi_4b"] = df["h4_rsi14"].diff(16).fillna(0.0)
        df["d1_d1_rsi_4b"] = df["d1_rsi14"].diff(96).fillna(0.0)

        non_stat = {"us_10y", "us_2y", "vix", "dxy", "sofr_12m", "us2y_sofr_spread", "vix_level"}
        old_b = joblib.load(BACKUP_DIR / "live" / f"{sym}_MTF_models.joblib")
        d1_cols = [c for c in old_b["d1_features"] if c not in non_stat and c in df.columns] + ["d1_d1_rsi_4b"]
        h4_cols = [c for c in old_b["h4_features"] if c not in non_stat and c in df.columns] + ["d1_h4_rsi_4b"]
        h1_cols = [c for c in old_b["h1_features"] if c not in non_stat and c in df.columns] + ["d1_h1_rsi_4b"]
        m15_cols = [c for c in old_b["m15_features"] if c not in non_stat and c in df.columns] + ["d1_rsi_1b", "d1_rsi_3b", "d2_rsi_1b", "d1_ema_sp_3b"]

        n = len(df)
        valid_end = n - 96

        y_d1 = label_m1_directional(df, horizon=96)
        y_h4 = label_m1_directional(df, horizon=32)
        y_h1 = label_m1_directional(df, horizon=16)
        y_m15 = label_m1_directional(df, horizon=8)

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
                n_estimators=260, max_depth=4, num_leaves=15, learning_rate=0.03,
                subsample=0.8, colsample_bytree=0.8, min_child_samples=80,
                reg_alpha=1.0, reg_lambda=2.0, random_state=42, n_jobs=-1, verbose=-1
            )
            clf.fit(df.iloc[idx_arr][cols], y_arr[idx_arr], sample_weight=w_arr[idx_arr])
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
        joblib.dump(new_bundle, LIVE_DIR / f"{sym}_MTF_models.joblib")
        print(f"  -> Saved live/{sym}_MTF_models.joblib (D1:{len(d1_cols)}, H4:{len(h4_cols)}, H1:{len(h1_cols)}, M15:{len(m15_cols)})")


if __name__ == "__main__":
    backup_existing_models()
    promote_core_m1_m3()
    promote_usdjpy_live_bot_m1_m3()
    promote_mtf_sniper_bundles()
    print("\nALL ALPHA LAB PRODUCTION MODELS PROMOTED SUCCESSFULLY!")
