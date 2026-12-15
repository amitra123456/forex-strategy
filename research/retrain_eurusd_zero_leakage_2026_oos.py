"""
Master Zero-Leakage EUR/USD Retraining Pipeline (2026 OOS Validation)
====================================================================
Airtight Temporal Split:
- In-Sample (Train) Cutoff: December 24, 2025 23:59:59 UTC
- Purge Embargo Buffer:    December 25, 2025 00:00:00 to December 31, 2025 23:59:59 UTC (7 Days)
- Out-of-Sample (Holdout):  January 01, 2026 00:00:00 UTC to Present (October 2026)

Models Retrained and Saved:
1. models/live/EURUSD_MTF_models.joblib (D1, H4, H1, M15 Trend Classifiers)
2. models/lgbm_eurusd.joblib (Model 1 Directional LightGBM)
3. models/lgbm_model3_eurusd_m15.joblib (Model 3 Orthogonal Gate)
"""

import sys
import os
import joblib
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss
import warnings
warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

PURGE_CUTOFF = pd.Timestamp("2025-12-24 23:59:59", tz="UTC")
OOS_START = pd.Timestamp("2026-01-01 00:00:00", tz="UTC")

def retrain_eurusd_zero_leakage():
    print("=" * 85)
    print("🚀 ZERO-LEAKAGE EUR/USD RETRAINING (STRICT PRE-2026 IN-SAMPLE)")
    print(f"   In-Sample Training End:  {PURGE_CUTOFF}")
    print(f"   Purge Embargo Buffer:    Dec 25 - Dec 31, 2025 (7-Day Physical Air Gap)")
    print(f"   Out-of-Sample Holdout:   {OOS_START} to Present (100% Blind Validation)")
    print("=" * 85)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Data
    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    df = pd.read_parquet(data_path)
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)
    if "volume" not in df.columns and "tick_volume" in df.columns:
        df["volume"] = df["tick_volume"]

    n_bars = len(df)
    is_mask_all = (df["time"] <= PURGE_CUTOFF)
    oos_mask_all = (df["time"] >= OOS_START)
    print(f"Total Dataset: {n_bars:,} bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    print(f"In-Sample Bars (< {PURGE_CUTOFF.strftime('%Y-%m-%d')}): {is_mask_all.sum():,} bars")
    print(f"Out-of-Sample Bars (>= {OOS_START.strftime('%Y-%m-%d')}): {oos_mask_all.sum():,} bars")

    # =========================================================================
    # PART 1: MTF-TRENDNET MODELS (D1, H4, H1, M15)
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 1: Retraining EUR/USD MTF Trend Classifiers (Zero Leakage)")
    print("-" * 75)

    # Load pre-built feature parquet if exists, or build cleanly
    features_path = PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet"
    if features_path.exists():
        mtf_df = pd.read_parquet(features_path)
        mtf_df["time"] = pd.to_datetime(mtf_df["time"], utc=True)
    else:
        from research.eurusd_mtf_trend_model import build_eurusd_mtf_features
        mtf_df = build_eurusd_mtf_features()

    macro_features = [
        "ust10y", "bund_10y", "us_2y", "us_de_10y_spread", "btp_bund_spread",
        "rate_diff_12m", "dxy", "dxy_diff_1d", "vix", "vix_diff_1d", "spx", "brent", "ttf_gas"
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

    is_mask_mtf = (mtf_df["time"] <= PURGE_CUTOFF) & mtf_df["target_d1"].notna() & mtf_df["d1_ema200"].notna() & mtf_df["us_de_10y_spread"].notna()
    oos_mask_mtf = (mtf_df["time"] >= OOS_START) & mtf_df["target_d1"].notna()

    # Causal Decay Weights strictly relative to PURGE_CUTOFF
    t_is = mtf_df.loc[is_mask_mtf, "time"]
    days_is = (PURGE_CUTOFF - t_is).dt.total_seconds() / 86400.0
    w_is = np.exp(-np.log(2) * days_is / 365.0).values
    w_is_norm = w_is / w_is.mean()

    mtf_models = {}
    timeframes = [
        ("D1", d1_features, "target_d1"),
        ("H4", h4_features, "target_h4"),
        ("H1", h1_features, "target_h1"),
        ("M15", m15_features, "target_m15"),
    ]

    for tf_name, feat_cols, target_col in timeframes:
        X_tr = mtf_df.loc[is_mask_mtf, feat_cols].values
        y_tr = mtf_df.loc[is_mask_mtf, target_col].values
        X_te = mtf_df.loc[oos_mask_mtf, feat_cols].values
        y_te = mtf_df.loc[oos_mask_mtf, target_col].values

        clf = lgb.LGBMClassifier(
            n_estimators=160, learning_rate=0.03, num_leaves=25, max_depth=5,
            subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1, verbose=-1
        )
        clf.fit(X_tr, y_tr, sample_weight=w_is_norm)

        # OOS Evaluation
        p_te = clf.predict_proba(X_te)[:, 1]
        auc_oos = roc_auc_score(y_te, p_te)
        acc_oos = accuracy_score(y_te, (p_te >= 0.50).astype(int))
        print(f"  • {tf_name:4s} TrendNet -> In-Sample Fitted (<= 2025) | 2026 OOS AUC: {auc_oos:.4f} | 2026 OOS Acc: {acc_oos*100:.2f}%")
        mtf_models[f"clf_{tf_name.lower()}"] = clf

    mtf_bundle = {
        "clf_d1": mtf_models["clf_d1"],
        "clf_h4": mtf_models["clf_h4"],
        "clf_h1": mtf_models["clf_h1"],
        "clf_m15": mtf_models["clf_m15"],
        "d1_features": d1_features,
        "h4_features": h4_features,
        "h1_features": h1_features,
        "m15_features": m15_features,
        "macro_features": macro_features,
        "split_cutoff": str(PURGE_CUTOFF),
        "oos_start": str(OOS_START),
        "trained_bars": int(is_mask_mtf.sum()),
        "trained_date": datetime.now(timezone.utc).isoformat()
    }
    mtf_bundle_path = PROJECT_ROOT / "models" / "live" / "EURUSD_MTF_models.joblib"
    joblib.dump(mtf_bundle, mtf_bundle_path)
    print(f"✅ Saved clean OOS MTF Bundle to: {mtf_bundle_path}")

    # =========================================================================
    # PART 2: MODEL 1 DIRECTIONAL LIGHTGBM (365d DECAY)
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 2: Retraining EUR/USD Model 1 Directional Alpha (Zero Leakage)")
    print("-" * 75)

    feat_m1 = extract_causal_m1_features(df, symbol)
    m1_cols = feat_m1.columns.tolist()

    horizon_m1 = 10
    fwd_ret = (df["close"].shift(-horizon_m1) - df["close"]) * pip_mult
    y_m1 = (fwd_ret > 0).astype(int).values

    # In-sample mask with horizon safety
    is_mask_m1 = (df["time"] <= (PURGE_CUTOFF - pd.Timedelta(hours=4))) & (np.arange(n_bars) >= 200) & ~np.isnan(fwd_ret)
    oos_mask_m1 = (df["time"] >= OOS_START) & (np.arange(n_bars) < n_bars - horizon_m1) & ~np.isnan(fwd_ret)

    # Weights relative to PURGE_CUTOFF
    t_is_m1 = df.loc[is_mask_m1, "time"]
    days_is_m1 = (PURGE_CUTOFF - t_is_m1).dt.total_seconds() / 86400.0
    w_m1 = np.exp(-np.log(2) * days_is_m1 / 365.0).values
    w_m1_norm = w_m1 / w_m1.mean()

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
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    model_m1 = lgb.LGBMClassifier(**params_m1)
    model_m1.fit(feat_m1.loc[is_mask_m1, m1_cols].values, y_m1[is_mask_m1], sample_weight=w_m1_norm)

    # Evaluate 2026 OOS
    p_te_m1 = model_m1.predict_proba(feat_m1.loc[oos_mask_m1, m1_cols].values)[:, 1]
    auc_oos_m1 = roc_auc_score(y_m1[oos_mask_m1], p_te_m1)
    acc_oos_m1 = accuracy_score(y_m1[oos_mask_m1], (p_te_m1 >= 0.50).astype(int))
    print(f"  • EURUSD Model 1 Directional -> 2026 OOS AUC: {auc_oos_m1:.4f} | 2026 OOS Acc: {acc_oos_m1*100:.2f}%")

    payload_m1 = {
        "model": model_m1,
        "feature_cols": m1_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay365d_m1",
        "best_half_life": 365,
        "horizon_bars": horizon_m1,
        "trained_bars": int(is_mask_m1.sum()),
        "oos_auc_2026": float(auc_oos_m1),
        "split_cutoff": str(PURGE_CUTOFF),
        "oos_start": str(OOS_START),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m1_save_path = PROJECT_ROOT / "models" / "lgbm_eurusd.joblib"
    joblib.dump(payload_m1, m1_save_path)
    joblib.dump(payload_m1, PROJECT_ROOT / "models" / "lgbm_m1_eurusd_research.joblib")
    print(f"✅ Saved clean OOS Model 1 to: {m1_save_path}")

    # =========================================================================
    # PART 3: MODEL 3 PURE ORTHOGONAL GATE
    # =========================================================================
    print("\n" + "-" * 75)
    print("STEP 3: Retraining EUR/USD Model 3 Orthogonal Gate (Zero Leakage)")
    print("-" * 75)

    p_m1_all = model_m1.predict_proba(feat_m1[m1_cols].values)[:, 1]

    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values
    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, n_bars - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.53:
            d = 1
        elif p <= 0.47:
            d = -1
        else:
            continue

        c = close_arr[i]
        a = atr_arr[i]
        sl_pips = (a * sl_atr_mult) + sl_buffer
        tp_pips = a * tp_atr_mult
        sl_price = c - (sl_pips / pip_mult) if d == 1 else c + (sl_pips / pip_mult)
        tp_price = c + (tp_pips / pip_mult) if d == 1 else c - (tp_pips / pip_mult)

        hit = 0
        for step in range(1, horizon_m3 + 1):
            bi = i + step
            hi = high_arr[bi]
            lo = low_arr[bi]
            if d == 1:
                if lo <= sl_price: hit = 0; break
                if hi >= tp_price: hit = 1; break
            else:
                if hi >= sl_price: hit = 0; break
                if lo <= tp_price: hit = 1; break
        else:
            final_c = close_arr[i + horizon_m3]
            pips = (final_c - c) * pip_mult if d == 1 else (c - final_c) * pip_mult
            hit = 1 if pips > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(hit)
        trade_dirs.append(d)

    trade_times = df["time"].iloc[trade_idx].reset_index(drop=True)
    is_mask_trades = (trade_times <= (PURGE_CUTOFF - pd.Timedelta(days=2))).values
    oos_mask_trades = (trade_times >= OOS_START).values

    print(f"Generated {len(trade_idx):,} trade episodes: {is_mask_trades.sum():,} In-Sample, {oos_mask_trades.sum():,} 2026 OOS.")

    print("Building Directional Orthogonal M3 Matrix...")
    df_long = extract_causal_m3_features(df, symbol, p_m1_all, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1_all, direction=-1)
    m3_cols = [c for c in ORTHOGONAL_M3_COLS if c in df_long.columns]

    feat_matrix_m3 = np.zeros((len(trade_idx), len(m3_cols)))
    for idx_pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        if d == 1:
            feat_matrix_m3[idx_pos] = df_long[m3_cols].iloc[t].values
        else:
            feat_matrix_m3[idx_pos] = df_short[m3_cols].iloc[t].values
    m3_all_df = pd.DataFrame(feat_matrix_m3, columns=m3_cols)

    t_is_m3 = trade_times[is_mask_trades]
    days_is_m3 = (PURGE_CUTOFF - t_is_m3).dt.total_seconds() / 86400.0
    w_m3 = np.exp(-np.log(2) * days_is_m3 / 365.0).values
    w_m3_norm = w_m3 / w_m3.mean()

    params_m3 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.025,
        "n_estimators": 180,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 60,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    X_tr_m3 = m3_all_df.loc[is_mask_trades, m3_cols].values
    y_tr_m3 = np.array(trade_lbls)[is_mask_trades]
    X_te_m3 = m3_all_df.loc[oos_mask_trades, m3_cols].values
    y_te_m3 = np.array(trade_lbls)[oos_mask_trades]

    model_m3 = lgb.LGBMClassifier(**params_m3)
    model_m3.fit(X_tr_m3, y_tr_m3, sample_weight=w_m3_norm)

    p_te_m3 = model_m3.predict_proba(X_te_m3)[:, 1]
    auc_oos_m3 = roc_auc_score(y_te_m3, p_te_m3)
    acc_oos_m3 = accuracy_score(y_te_m3, (p_te_m3 >= 0.50).astype(int))
    print(f"  • EURUSD Model 3 Gate -> 2026 OOS AUC: {auc_oos_m3:.4f} | 2026 OOS Acc: {acc_oos_m3*100:.2f}%")

    payload_m3 = {
        "model": model_m3,
        "feature_cols": m3_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay365d_orthogonal_m3",
        "trained_bars": int(is_mask_trades.sum()),
        "oos_auc_2026": float(auc_oos_m3),
        "split_cutoff": str(PURGE_CUTOFF),
        "oos_start": str(OOS_START),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_save_path = PROJECT_ROOT / "models" / "lgbm_model3_eurusd_m15.joblib"
    joblib.dump(payload_m3, m3_save_path)
    joblib.dump(payload_m3, PROJECT_ROOT / "models" / "lgbm_model3_eurusd_research.joblib")
    print(f"✅ Saved clean OOS Model 3 to: {m3_save_path}")

    print("\n🎉 EUR/USD ZERO-LEAKAGE RETRAINING FULLY COMPLETE!")

if __name__ == "__main__":
    retrain_eurusd_zero_leakage()
