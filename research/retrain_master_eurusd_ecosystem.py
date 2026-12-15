"""
Master EUR/USD Multi-Year Retraining Ecosystem with Exponential Decay (365d Half-Life)
Trains both Model 1 (Directional Alpha) and Model 3 (Pure Orthogonal Gate) across all 100,603 bars.
- 100% Causal Pipeline (Zero Lookahead): 1-day lagged macro, +1h shift on H1.
- Exponential Decay Half-Life: 365 days (gives recent 2026 price action dominant weighting).
- Pure Orthogonal Model 3 Gate: ZERO primary_prob / conviction_strength.
Outputs:
- models/lgbm_m1_eurusd_research.joblib
- models/lgbm_model3_eurusd_research.joblib
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters, save_pair_parameters
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

def run_master_retrain():
    print("=" * 80)
    print("🚀 MASTER RETRAINING: EUR/USD ECOSYSTEM WITH 365-DAY EXPONENTIAL DECAY")
    print("=" * 80)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)

    # 1. Load Parquet
    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    n_bars = len(df)
    split_idx = int(n_bars * 0.80)
    print(f"Total Candles: {n_bars:,} bars ({df['time'].iloc[0].strftime('%Y-%m-%d')} to {df['time'].iloc[-1].strftime('%Y-%m-%d')})")
    print(f"Holdout Split (80%): {split_idx:,} bars ({df['time'].iloc[split_idx].strftime('%Y-%m-%d')})")

    # 2. Extract Causal M1 Features
    print("\n[Step 1/4] Extracting Strictly Causal Model 1 Features...")
    feat_m1 = extract_causal_m1_features(df, symbol)
    m1_cols = feat_m1.columns.tolist()
    print(f"Extracted {len(m1_cols)} M1 features.")

    # Target: Forward 10 bars return
    horizon_m1 = 10
    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    open_arr = df["open"].values
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    fwd_ret = (df["close"].shift(-horizon_m1) - df["close"]) * pip_mult
    y_m1 = (fwd_ret > 0).astype(int).values

    # Train/Test masks
    train_mask_m1 = (np.arange(n_bars) >= 200) & ~np.isnan(fwd_ret)
    is_train_80 = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 200) & ~np.isnan(fwd_ret)
    is_test_20 = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < n_bars - horizon_m1) & ~np.isnan(fwd_ret)

    # Exponential Decay Weights (365 Days)
    times_all = df["time"]
    t_max = times_all.max()
    delta_days = (t_max - times_all).dt.total_seconds() / 86400.0
    w_365d = np.exp(-np.log(2) * delta_days / 365.0).values
    w_365d_norm = w_365d / w_365d[train_mask_m1].mean()

    # 3. Train Model 1 (Directional LightGBM)
    print("\n[Step 2/4] Training Model 1 Directional Alpha with 365d Exponential Decay...")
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

    # Evaluate OOS first on the 80/20 split
    m1_eval = lgb.LGBMClassifier(**params_m1)
    m1_eval.fit(feat_m1.loc[is_train_80, m1_cols].values, y_m1[is_train_80], sample_weight=w_365d_norm[is_train_80])
    p_te_m1 = m1_eval.predict_proba(feat_m1.loc[is_test_20, m1_cols].values)[:, 1]
    oos_auc_m1 = roc_auc_score(y_m1[is_test_20], p_te_m1)
    print(f"📊 Model 1 Holdout OOS AUC: {oos_auc_m1:.4f}")

    # Now fit Model 1 across the full dataset with 365d decay weighting
    print("Fitting Model 1 across full multi-year history with 365d decay weighting...")
    model_m1 = lgb.LGBMClassifier(**params_m1)
    model_m1.fit(feat_m1.loc[train_mask_m1, m1_cols].values, y_m1[train_mask_m1], sample_weight=w_365d_norm[train_mask_m1])

    # Compute full M1 probabilities
    p_m1_all = model_m1.predict_proba(feat_m1[m1_cols].values)[:, 1]

    # Save Model 1
    m1_target_path = root_dir / "models" / "lgbm_m1_eurusd_research.joblib"
    payload_m1 = {
        "model": model_m1,
        "feature_cols": m1_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay365d_m1",
        "best_half_life": 365,
        "horizon_bars": horizon_m1,
        "trained_bars": int(n_bars),
        "oos_auc": float(oos_auc_m1),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    joblib.dump(payload_m1, m1_target_path)
    print(f"✅ Saved retrained Model 1 to: {m1_target_path}")

    # 4. Generate Triple-Barrier Episodes for Model 3
    print("\n[Step 3/4] Generating Triple-Barrier Episodes for Orthogonal Model 3 Gate...")
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, n_bars - horizon_m3 - 5):
        p = p_m1_all[i]
        if p >= 0.53:
            d = 1
        elif p <= 0.47:
            d = -1
        else:
            continue

        c_atr = max(atr_arr[i], 3.5) / pip_mult
        entry_p = close_arr[i]
        sl_d = ((sl_atr_mult * c_atr * pip_mult) + sl_buffer) / pip_mult
        tp_d = (tp_atr_mult * c_atr)

        sl_p = entry_p - sl_d if d == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if d == 1 else entry_p - tp_d

        win = 0
        hit = False
        for h in range(1, horizon_m3 + 1):
            bh, bl = high_arr[i + h], low_arr[i + h]
            if d == 1:
                if bl <= sl_p:
                    win = 0
                    hit = True
                    break
                elif bh >= tp_p:
                    win = 1
                    hit = True
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    hit = True
                    break
                elif bl <= tp_p:
                    win = 1
                    hit = True
                    break
        if not hit:
            final_c = close_arr[i + horizon_m3]
            pnl = (final_c - entry_p) * pip_mult if d == 1 else (entry_p - final_c) * pip_mult
            win = 1 if pnl > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(win)
        trade_dirs.append(d)

    trade_idx = np.array(trade_idx)
    trade_lbls = np.array(trade_lbls)
    trade_dirs = np.array(trade_dirs)
    print(f"Generated {len(trade_lbls):,} trade episodes across full history.")

    # 5. Extract Directional Orthogonal M3 Features
    print("\n[Step 4/4] Building Pure Orthogonal M3 Matrix (Zero M1 Echo)...")
    df_long = extract_causal_m3_features(df, symbol, p_m1_all, direction=1)
    df_short = extract_causal_m3_features(df, symbol, p_m1_all, direction=-1)
    m3_cols = [c for c in ORTHOGONAL_M3_COLS if c in df_long.columns]

    feat_matrix_m3 = np.zeros((len(trade_idx), len(m3_cols)))
    for idx_pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        if d == 1:
            feat_matrix_m3[idx_pos] = df_long[m3_cols].iloc[t].values
        else:
            feat_matrix_m3[idx_pos] = df_short[m3_cols].iloc[t].values

    df_m3 = pd.DataFrame(feat_matrix_m3, columns=m3_cols)

    # Weights for M3 episodes
    times_m3 = df["time"].iloc[trade_idx]
    delta_days_m3 = (t_max - times_m3).dt.total_seconds() / 86400.0
    w_m3_365d = np.exp(-np.log(2) * delta_days_m3 / 365.0).values
    w_m3_norm = w_m3_365d / w_m3_365d.mean()

    # Train/Test masks for M3
    is_train_m3_80 = trade_idx < split_idx
    is_test_m3_20 = trade_idx >= split_idx

    params_m3 = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 200,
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

    # Evaluate OOS first on 80/20 split
    m3_eval = lgb.LGBMClassifier(**params_m3)
    m3_eval.fit(df_m3.loc[is_train_m3_80, m3_cols].values, trade_lbls[is_train_m3_80], sample_weight=w_m3_norm[is_train_m3_80])
    p_te_m3 = m3_eval.predict_proba(df_m3.loc[is_test_m3_20, m3_cols].values)[:, 1]
    oos_auc_m3 = roc_auc_score(trade_lbls[is_test_m3_20], p_te_m3)
    print(f"📊 Orthogonal Model 3 Holdout OOS AUC: {oos_auc_m3:.4f}")

    # Fit Model 3 across all episodes with 365d decay weighting
    print("Fitting Pure Orthogonal Model 3 across full history with 365d decay weighting...")
    model_m3 = lgb.LGBMClassifier(**params_m3)
    model_m3.fit(df_m3[m3_cols].values, trade_lbls, sample_weight=w_m3_norm)

    # Save Model 3
    m3_target_path = root_dir / "models" / "lgbm_model3_eurusd_research.joblib"
    payload_m3 = {
        "model": model_m3,
        "feature_cols": m3_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay365d_orthogonal_m3",
        "trained_bars": int(n_bars),
        "trained_episodes": int(len(trade_lbls)),
        "best_half_life": 365,
        "oos_auc": float(oos_auc_m3),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "primary_prob_included": False
    }
    joblib.dump(payload_m3, m3_target_path)
    print(f"✅ Saved retrained Pure Orthogonal Model 3 to: {m3_target_path}")

    # 6. Save Default Parameters to SQLite DB
    print("\nUpdating SQLite Database Parameters for EURUSD...")
    eurusd_params = {
        "timeframe": "M15",
        "sl_pips": 14.3,
        "tp_pips": 14.5,
        "max_hold_bars": 16,
        "target_mode": "Dynamic ATR Multipliers",
        "sl_atr_mult": 2.3,
        "sl_buffer_pips": 1.5,
        "tp_atr_mult": 2.6,
        "max_tp_pips_cap": 24.0,
        "enable_long_macro_wick_armor": True,
        "enable_asian_range_filter": True,
        "enable_london_fix_filter": False,
        "long_slope_filter": "Off",
        "short_slope_filter": "Off",
        "enable_breakeven": False,
        "use_model3": True,
        "model3_threshold": 0.70,
        "long_thresh": 0.55,
        "short_thresh": 0.45,
        "session_window": "🗽 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)",
        "notes": "Calibrated Multi-Year 365d Decay + Orthogonal M3 + TP Cap 24p + Wick Armor"
    }
    save_pair_parameters(symbol, eurusd_params)
    print("✅ Successfully updated SQLite model_parameters for EURUSD.")

    print("\n" + "=" * 80)
    print("🎯 MASTER RETRAINING COMPLETE: BOTH M1 & M3 SERIALIZED AND READY")
    print("=" * 80)

if __name__ == "__main__":
    run_master_retrain()
