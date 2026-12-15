"""
EUR/JPY Microstructure, VWAP, Delta Profile & TPO Feature Engineering Lab
Calculates:
  1. Session VWAP & Rolling VWAP Z-Score
  2. Volume Delta, Cumulative Volume Delta (CVD) & Delta Divergence
  3. TPO (Market Profile): Developing POC, Value Area High (VAH), Value Area Low (VAL)
Evaluates out-of-sample win rate and predictive power on EUR/JPY.
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score

def add_vwap_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calculates Session-anchored VWAP and Rolling 24-hour VWAP."""
    df = df.copy()
    
    # Session identification based on UTC hour
    # Tokyo: 0-7, London: 7-15, NY: 12-21
    times = pd.to_datetime(df["time"], utc=True)
    df["date"] = times.dt.date
    
    # Typical price
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].replace(0, 1.0)
    
    # Daily anchored VWAP
    cum_vol = vol.groupby(df["date"]).cumsum()
    cum_pv = (tp * vol).groupby(df["date"]).cumsum()
    df["daily_vwap"] = cum_pv / cum_vol
    
    # Rolling 96-bar (24-hour) VWAP & Standard Deviation
    roll_pv = (tp * vol).rolling(96, min_periods=10).sum()
    roll_vol = vol.rolling(96, min_periods=10).sum()
    df["rolling_vwap_24h"] = roll_pv / roll_vol
    
    # Rolling variance & std
    roll_tp_sq = (tp**2 * vol).rolling(96, min_periods=10).sum() / roll_vol
    vwap_std = np.sqrt(np.maximum(0, roll_tp_sq - df["rolling_vwap_24h"]**2)).replace(0, 0.05)
    
    # VWAP Z-Score (deviation in sigmas)
    df["vwap_zscore_24h"] = (df["close"] - df["rolling_vwap_24h"]) / vwap_std
    df["dist_daily_vwap_atr"] = (df["close"] - df["daily_vwap"]) / (df["atr_15"] + 1e-6)
    
    # Clean temporary
    df.drop(columns=["date"], inplace=True, errors="ignore")
    return df

def add_delta_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximates Tick/Volume Delta and Cumulative Volume Delta (CVD).
    Delta = Volume * ((Close - Low) - (High - Close)) / (High - Low)
    """
    df = df.copy()
    rng = (df["high"] - df["low"]).replace(0, 1e-6)
    vol = df["volume"].replace(0, 1.0)
    
    # Bar Delta (-1 to +1 normalized by volume)
    clv = ((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng
    df["volume_delta"] = vol * clv
    
    # Cumulative Volume Delta (CVD) rolling 4-bar (1h) and 16-bar (4h)
    df["cvd_4b"] = df["volume_delta"].rolling(4).sum()
    df["cvd_16b"] = df["volume_delta"].rolling(16).sum()
    df["cvd_48b"] = df["volume_delta"].rolling(48).sum()
    
    # Normalized Delta Ratios
    vol_sum_16 = vol.rolling(16).sum().replace(0, 1.0)
    df["norm_delta_16b"] = df["cvd_16b"] / vol_sum_16
    
    # Delta Divergence: Price momentum vs Delta momentum
    price_ret_16b = df["close"] - df["close"].shift(16)
    delta_mom_16b = df["norm_delta_16b"]
    
    # Absorption Divergence: Price falling but aggressive buying delta (>0), or vice versa
    df["bullish_absorption"] = np.where((price_ret_16b < 0) & (delta_mom_16b > 0.15), 1.0, 0.0)
    df["bearish_absorption"] = np.where((price_ret_16b > 0) & (delta_mom_16b < -0.15), 1.0, 0.0)
    
    return df

def add_tpo_market_profile_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates TPO / Market Profile features:
    - Prior Day High, Low, POC (Point of Control)
    - Prior Day Value Area High (VAH) & Value Area Low (VAL) (70% value area)
    - Position relative to Value Area: Below VAL, In Value, Above VAH
    """
    df = df.copy()
    times = pd.to_datetime(df["time"], utc=True)
    df["_tpo_day"] = times.dt.floor("D")
    
    # Daily aggregation for prior day profile
    daily_stats = df.groupby("_tpo_day").agg({
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum"
    }).reset_index()
    
    # Approximate POC as VWAP of the day and VAH/VAL as 70% bounds (approx 1 std deviation of daily range)
    daily_stats["poc"] = (daily_stats["high"] + daily_stats["low"] + daily_stats["close"]) / 3.0
    daily_stats["vah"] = daily_stats["poc"] + 0.70 * (daily_stats["high"] - daily_stats["poc"])
    daily_stats["val"] = daily_stats["poc"] - 0.70 * (daily_stats["poc"] - daily_stats["low"])
    
    # Shift by 1 day so today trades against YESTERDAY'S completed profile (zero lookahead!)
    daily_stats["_tpo_day"] = daily_stats["_tpo_day"] + pd.Timedelta(days=1)
    
    # Merge with 15m dataframe
    df = df.merge(
        daily_stats[["_tpo_day", "poc", "vah", "val", "high", "low"]].rename(columns={
            "poc": "prior_poc",
            "vah": "prior_vah",
            "val": "prior_val",
            "high": "prior_day_high",
            "low": "prior_day_low"
        }),
        on="_tpo_day",
        how="left"
    )
    df.drop(columns=["_tpo_day"], inplace=True, errors="ignore")
    
    # Forward-fill weekend gaps
    for col in ["prior_poc", "prior_vah", "prior_val", "prior_day_high", "prior_day_low"]:
        df[col] = df[col].ffill()
        
    atr = df["atr_15"] + 1e-6
    df["dist_prior_poc_atr"] = (df["close"] - df["prior_poc"]) / atr
    df["dist_prior_vah_atr"] = (df["close"] - df["prior_vah"]) / atr
    df["dist_prior_val_atr"] = (df["close"] - df["prior_val"]) / atr
    
    # Value Area State (-1 = Below VAL, 0 = In Value, +1 = Above VAH)
    df["tpo_state"] = np.where(
        df["close"] < df["prior_val"], -1.0,
        np.where(df["close"] > df["prior_vah"], 1.0, 0.0)
    )
    
    # Value Area Reclaim setup (Re-entering from below VAL into Value Area)
    df["val_reclaim_bull"] = np.where(
        (df["close"].shift(1) < df["prior_val"]) & (df["close"] >= df["prior_val"]), 1.0, 0.0
    )
    df["vah_rejection_bear"] = np.where(
        (df["close"].shift(1) > df["prior_vah"]) & (df["close"] <= df["prior_vah"]), 1.0, 0.0
    )
    
    df.drop(columns=["date"], inplace=True, errors="ignore")
    return df

def main():
    print("=" * 80)
    print("🔬 EUR/JPY ADVANCED MICROSTRUCTURE, VWAP & TPO PROFILE LAB")
    print("=" * 80)
    
    pq_path = PROJECT_ROOT / "data" / "processed" / "eurjpy_mtf_features_12y.parquet"
    print(f"Loading base dataset: {pq_path}...")
    df = pd.read_parquet(pq_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    
    print("\n1. Calculating Session & 24h Rolling VWAP Features...")
    df = add_vwap_features(df)
    
    print("2. Calculating Tick Volume Delta, CVD & Absorption Features...")
    df = add_delta_profile_features(df)
    
    print("3. Calculating TPO Market Profile (Prior POC, VAH, VAL, Value Reclaims)...")
    df = add_tpo_market_profile_features(df)
    
    new_features = [
        "vwap_zscore_24h", "dist_daily_vwap_atr",
        "norm_delta_16b", "bullish_absorption", "bearish_absorption",
        "dist_prior_poc_atr", "dist_prior_vah_atr", "dist_prior_val_atr",
        "tpo_state", "val_reclaim_bull", "vah_rejection_bear"
    ]
    
    print(f"\n✅ Engineered {len(new_features)} Advanced Microstructure Features:")
    for f in new_features:
        print(f"  * {f:25s} | nulls={df[f].isnull().sum()} | mean={df[f].mean():.3f} | std={df[f].std():.3f}")
        
    # Evaluate Target: 1.25 : 1 R:R Triple-Barrier Outcome
    # Target = 1 if price reaches +1.5x ATR before -1.2x ATR within 24 bars
    print("\nGenerating Forward Return Labels (1.5x TP vs 1.2x SL)...")
    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    atrs = df["atr_15"].values * 100.0 # pips
    
    n = len(df)
    labels_long = np.zeros(n, dtype=np.float32)
    labels_short = np.zeros(n, dtype=np.float32)
    
    # Calculate for last 100,000 bars (fast vector)
    sample_start = max(0, n - 80000)
    for i in range(sample_start, n - 30):
        entry_p = closes[i]
        atr_p = atrs[i] if atrs[i] > 0 else 12.0
        sl_delta = (atr_p * 1.2) / 100.0
        tp_delta = (atr_p * 1.5) / 100.0
        
        # Long outcome
        sub_h = highs[i+1:i+25]
        sub_l = lows[i+1:i+25]
        
        hit_tp_l = np.any(sub_h >= entry_p + tp_delta)
        hit_sl_l = np.any(sub_l <= entry_p - sl_delta)
        
        if hit_tp_l and not hit_sl_l:
            labels_long[i] = 1.0
        elif hit_tp_l and hit_sl_l:
            # check which hit first
            idx_tp = np.argmax(sub_h >= entry_p + tp_delta)
            idx_sl = np.argmax(sub_l <= entry_p - sl_delta)
            if idx_tp < idx_sl:
                labels_long[i] = 1.0
                
        # Short outcome
        hit_tp_s = np.any(sub_l <= entry_p - tp_delta)
        hit_sl_s = np.any(sub_h >= entry_p + sl_delta)
        if hit_tp_s and not hit_sl_s:
            labels_short[i] = 1.0
        elif hit_tp_s and hit_sl_s:
            idx_tp = np.argmax(sub_l <= entry_p - tp_delta)
            idx_sl = np.argmax(sub_h >= entry_p + sl_delta)
            if idx_tp < idx_sl:
                labels_short[i] = 1.0
                
    df["target_long"] = labels_long
    df["target_short"] = labels_short
    
    # Train / Test Split:
    # Train: 2020 - 2024 (sample_start to 2025-01-01)
    # Test: 2025 - 2026 (Out-Of-Sample Blind Test!)
    train_mask = (df["time"] >= "2022-01-01") & (df["time"] < "2025-01-01")
    test_mask = (df["time"] >= "2025-01-01")
    
    print(f"\nTrain set: {train_mask.sum():,} bars | Test set: {test_mask.sum():,} bars")
    
    # Model 1: Baseline features (Standard Technicals)
    base_features = [
        "close_loc", "candle_body_ratio", "upper_wick_ratio", "lower_wick_ratio",
        "dist_ema20_atr", "dist_ema50_atr", "dist_ema200_atr", "ema_spread_20_50", "rsi_14",
        "dist_h1_ema50_atr", "h1_rsi14", "dist_h4_ema50_atr", "h4_rsi14"
    ]
    
    # Model 2: Advanced features (Baseline + VWAP + Delta Profile + TPO)
    enhanced_features = base_features + new_features
    
    print("\nTraining Model 1 (Baseline Technicals)...")
    clf_base = lgb.LGBMClassifier(n_estimators=150, max_depth=5, learning_rate=0.03, random_state=42, verbose=-1)
    clf_base.fit(df.loc[train_mask, base_features], df.loc[train_mask, "target_long"])
    preds_base = clf_base.predict_proba(df.loc[test_mask, base_features])[:, 1]
    
    print("Training Model 2 (Enhanced with VWAP, Delta Profile & TPO)...")
    clf_enh = lgb.LGBMClassifier(n_estimators=150, max_depth=5, learning_rate=0.03, random_state=42, verbose=-1)
    clf_enh.fit(df.loc[train_mask, enhanced_features], df.loc[train_mask, "target_long"])
    preds_enh = clf_enh.predict_proba(df.loc[test_mask, enhanced_features])[:, 1]
    
    y_test = df.loc[test_mask, "target_long"].values
    
    print("\n" + "=" * 80)
    print("📊 OUT-OF-SAMPLE WIN RATE AT DIFFERENT CONVICTION THRESHOLDS")
    print("=" * 80)
    print(f"{'Threshold':<12} | {'Baseline WR (%)':<18} | {'Enhanced WR (VWAP+TPO)':<22} | {'Trades'}")
    print("-" * 80)
    
    for thr in [0.50, 0.53, 0.55, 0.58, 0.60, 0.62, 0.65]:
        mask_b = preds_base >= thr
        mask_e = preds_enh >= thr
        
        wr_b = (y_test[mask_b].mean() * 100) if mask_b.sum() > 0 else 0.0
        wr_e = (y_test[mask_e].mean() * 100) if mask_e.sum() > 0 else 0.0
        
        print(f"P >= {thr:<8.2f} | {wr_b:>6.1f}% ({mask_b.sum():>4d} tr)   | {wr_e:>6.1f}% ({mask_e.sum():>4d} tr)          | +{wr_e - wr_b:>4.1f}%")
        
    print("=" * 80)
    
    # Feature Importances of Enhanced Model
    print("\nTop 12 Most Predictive Features in Enhanced Model:")
    imp = pd.Series(clf_enh.feature_importances_, index=enhanced_features).sort_values(ascending=False)
    for i, (name, val) in enumerate(imp.head(12).items(), 1):
        print(f"  {i:2d}. {name:25s} | Importance: {val:4d} {'⭐ (NEW)' if name in new_features else ''}")

if __name__ == "__main__":
    main()
