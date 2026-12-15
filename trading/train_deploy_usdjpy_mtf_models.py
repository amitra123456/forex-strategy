"""
TRAIN & DEPLOY: USD/JPY Multi-Timeframe Trend Classifiers for Live Production
Trains LightGBM classifiers for D1, H4, H1, M15 on all available historical data up to the current date.
Saves models to models/live/USDJPY_MTF_models.joblib for live inference in trading/usdjpy_bot.py.
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
import warnings
warnings.filterwarnings("ignore")

from research.usdjpy_mtf_trend_model import build_mtf_features

def train_and_deploy():
    print("=" * 90)
    print("🚀 TRAINING & DEPLOYING USD/JPY MULTI-TIMEFRAME PRODUCTION MODELS")
    print("=" * 90)

    print("\n[Step 1] Building multi-timeframe feature matrix...")
    df = build_mtf_features()

    macro_features = [
        "us_10y", "us_2y", "us10y_diff_1d", "us2y_diff_1d", "yield_curve_2_10", "yield_curve_diff_1d",
        "vix", "vix_diff_1d", "dxy", "dxy_diff_1d", "sofr_12m", "us_surprise",
        "jpy_broad_ret_4b", "dxy_ex_jpy_ret_4b", "usd_vs_jpy_driver",
        "mins_to_tokyo_fix", "gotobi_day", "dist_to_zone", "zone_regime"
    ]
    d1_features = macro_features + [
        "dist_d1_ema50_atr", "dist_d1_ema200_atr", "d1_ema_spread_20_50", "d1_ema_spread_50_200",
        "d1_rsi14", "d1_macd_hist", "d1_ret_5d", "d1_ret_20d",
        "dist_h4_ema50_atr", "h4_macd_hist"
    ]
    h4_features = macro_features + [
        "dist_h4_ema50_atr", "dist_h4_ema200_atr", "h4_ema_spread_20_50",
        "h4_rsi14", "h4_macd_hist", "h4_ret_6b",
        "dist_d1_ema50_atr", "d1_rsi14",
        "dist_h1_ema50_atr", "h1_macd_hist"
    ]
    h1_features = macro_features + [
        "dist_h1_ema50_atr", "dist_h1_ema200_atr", "h1_ema_spread_20_50",
        "h1_rsi14", "h1_macd_hist", "h1_ret_4b",
        "dist_h4_ema50_atr", "h4_rsi14",
        "dist_ema200_atr", "rsi_14", "atr_ratio"
    ]
    m15_features = macro_features + [
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50",
        "rsi_14", "atr_ratio", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio", "close_loc",
        "ret_1", "ret_3", "ret_5", "ret_8",
        "dist_h1_ema50_atr", "h1_rsi14", "h1_macd_hist",
        "dist_h4_ema50_atr"
    ]

    df["target_m15"] = (df["close"].shift(-8) > df["close"]).astype(int)

    valid_mask = df["target_d1"].notna() & df["target_h4"].notna() & df["target_h1"].notna() & df["target_m15"].notna() & df["d1_ema200"].notna()
    train_df = df[valid_mask].copy().reset_index(drop=True)
    print(f"Training on full historical dataset: {len(train_df):,} bars from {train_df['time'].iloc[0]} to {train_df['time'].iloc[-1]}")

    print("\n[Step 2] Fitting Daily (D1) Trend Classifier...")
    clf_d1 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    ).fit(train_df[d1_features].values, train_df["target_d1"].values)

    print("[Step 3] Fitting 4-Hour (H4) Trend Classifier...")
    clf_h4 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    ).fit(train_df[h4_features].values, train_df["target_h4"].values)

    print("[Step 4] Fitting 1-Hour (H1) Trend Classifier...")
    clf_h1 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    ).fit(train_df[h1_features].values, train_df["target_h1"].values)

    print("[Step 5] Fitting 15-Minute (M15) Trend Classifier...")
    clf_m15 = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
    ).fit(train_df[m15_features].values, train_df["target_m15"].values)

    bundle = {
        "clf_d1": clf_d1,
        "clf_h4": clf_h4,
        "clf_h1": clf_h1,
        "clf_m15": clf_m15,
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "macro_features": macro_features,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "trained_bars": len(train_df),
        "version": "1.0.0-production"
    }

    target_path = PROJECT_ROOT / "models" / "live" / "USDJPY_MTF_models.joblib"
    joblib.dump(bundle, target_path)
    print(f"\n✅ SUCCESS: Multi-Timeframe Production Models deployed to {target_path} ({target_path.stat().st_size / 1024:.1f} KB)")

if __name__ == "__main__":
    train_and_deploy()
