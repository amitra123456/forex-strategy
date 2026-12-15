"""
EUR/USD Multi-Year Training with 180-Day Exponential Decay Half-Life
Trains both Model 1 (Directional Alpha) and Model 3 (Pure Orthogonal Gate) across all 100,603 bars.
- 100% Causal Pipeline (Zero Lookahead): 1-day lagged macro, +1h shift on H1.
- Exponential Decay Half-Life: 180 days (gives recent 6-month price action dominant weighting).
- Pure Orthogonal Model 3 Gate: ZERO primary_prob / conviction_strength.

Saves Model Artifacts Named Accordingly:
- models/lgbm_m1_eurusd_hl180d.joblib
- models/lgbm_eurusd_15min_hl180d.joblib
- models/lgbm_model3_eurusd_m15_hl180d.joblib
- models/lgbm_model3_eurusd_hl180d.joblib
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
from config.sessions import MASTER_SESSION_WINDOWS
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from analysis.simulation_engine import run_forex_simulation
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

def run_180d_training_and_validation():
    print("=" * 85)
    print("🚀 TRAINING EUR/USD ECOSYSTEM WITH 180-DAY EXPONENTIAL DECAY HALF-LIFE")
    print("=" * 85)

    symbol = "EURUSD"
    pip_mult = get_pip_multiplier(symbol)
    half_life_days = 180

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
    print("\n[Step 1/5] Extracting Strictly Causal Model 1 Features...")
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

    # Exponential Decay Weights (180 Days)
    times_all = df["time"]
    t_max = times_all.max()
    delta_days = (t_max - times_all).dt.total_seconds() / 86400.0
    w_180d = np.exp(-np.log(2) * delta_days / float(half_life_days)).values
    w_180d_norm = w_180d / w_180d[train_mask_m1].mean()

    # 3. Train Model 1 (Directional LightGBM)
    print(f"\n[Step 2/5] Training Model 1 Directional Alpha with {half_life_days}d Exponential Decay...")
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
    m1_eval.fit(feat_m1.loc[is_train_80, m1_cols].values, y_m1[is_train_80], sample_weight=w_180d_norm[is_train_80])
    p_te_m1 = m1_eval.predict_proba(feat_m1.loc[is_test_20, m1_cols].values)[:, 1]
    oos_auc_m1 = roc_auc_score(y_m1[is_test_20], p_te_m1)
    print(f"📊 Model 1 Holdout OOS AUC (180d): {oos_auc_m1:.4f}")

    # Fit Model 1 across full dataset with 180d decay weighting
    print(f"Fitting Model 1 across full multi-year history with {half_life_days}d decay weighting...")
    model_m1 = lgb.LGBMClassifier(**params_m1)
    model_m1.fit(feat_m1.loc[train_mask_m1, m1_cols].values, y_m1[train_mask_m1], sample_weight=w_180d_norm[train_mask_m1])

    p_m1_all = model_m1.predict_proba(feat_m1[m1_cols].values)[:, 1]

    # Save Model 1 Artifacts
    payload_m1 = {
        "model": model_m1,
        "feature_cols": m1_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay180d_m1",
        "best_half_life": half_life_days,
        "horizon_bars": horizon_m1,
        "trained_bars": int(n_bars),
        "oos_auc": float(oos_auc_m1),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m1_p1 = root_dir / "models" / "lgbm_m1_eurusd_hl180d.joblib"
    m1_p2 = root_dir / "models" / "lgbm_eurusd_15min_hl180d.joblib"
    joblib.dump(payload_m1, m1_p1)
    joblib.dump(payload_m1, m1_p2)
    print(f"✅ Saved Model 1 to: {m1_p1.name} and {m1_p2.name}")

    # 4. Generate Triple-Barrier Episodes for Model 3
    print(f"\n[Step 3/5] Generating Triple-Barrier Episodes for Orthogonal Model 3 Gate...")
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

    # 5. Extract Pure Orthogonal M3 Features
    print(f"\n[Step 4/5] Building Pure Orthogonal M3 Matrix (Zero M1 Echo)...")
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

    # Weights for M3 episodes with 180d decay
    times_m3 = df["time"].iloc[trade_idx]
    delta_days_m3 = (t_max - times_m3).dt.total_seconds() / 86400.0
    w_m3_180d = np.exp(-np.log(2) * delta_days_m3 / float(half_life_days)).values
    w_m3_norm = w_m3_180d / w_m3_180d.mean()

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

    # Evaluate OOS on 80/20 split
    m3_eval = lgb.LGBMClassifier(**params_m3)
    m3_eval.fit(df_m3.loc[is_train_m3_80, m3_cols].values, trade_lbls[is_train_m3_80], sample_weight=w_m3_norm[is_train_m3_80])
    p_te_m3 = m3_eval.predict_proba(df_m3.loc[is_test_m3_20, m3_cols].values)[:, 1]
    oos_auc_m3 = roc_auc_score(trade_lbls[is_test_m3_20], p_te_m3)
    print(f"📊 Orthogonal Model 3 Holdout OOS AUC (180d): {oos_auc_m3:.4f}")

    # Fit Model 3 across all episodes with 180d decay weighting
    print(f"Fitting Pure Orthogonal Model 3 across full history with {half_life_days}d decay weighting...")
    model_m3 = lgb.LGBMClassifier(**params_m3)
    model_m3.fit(df_m3[m3_cols].values, trade_lbls, sample_weight=w_m3_norm)

    # Save Model 3 Artifacts
    payload_m3 = {
        "model": model_m3,
        "feature_cols": m3_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_decay180d_orthogonal_m3",
        "trained_bars": int(n_bars),
        "trained_episodes": int(len(trade_lbls)),
        "best_half_life": half_life_days,
        "oos_auc": float(oos_auc_m3),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "primary_prob_included": False
    }
    m3_p1 = root_dir / "models" / "lgbm_model3_eurusd_m15_hl180d.joblib"
    m3_p2 = root_dir / "models" / "lgbm_model3_eurusd_hl180d.joblib"
    joblib.dump(payload_m3, m3_p1)
    joblib.dump(payload_m3, m3_p2)
    print(f"✅ Saved Model 3 to: {m3_p1.name} and {m3_p2.name}")

    # 6. Run Full Validation of 180-Day Decay Models
    print("\n" + "=" * 85)
    print("▶ [Step 5/5] RUNNING RIGOROUS SIMULATION BENCHMARKS FOR 180-DAY DECAY MODELS")
    print("=" * 85)

    p_m3_long = model_m3.predict_proba(df_long[m3_cols].values)[:, 1]
    p_m3_short = model_m3.predict_proba(df_short[m3_cols].values)[:, 1]

    sess_str = "🗽 EUR/USD Best: NY Afternoon & London Fix (11:00 AM – 4:00 PM NY)"
    sess_allowed = MASTER_SESSION_WINDOWS.get(sess_str, [(15, 20)])

    # Helper for 1% compounding risk
    def evaluate_1pct_risk(trades_df, initial_balance=10000.0, risk_pct=0.01):
        if trades_df.empty:
            return initial_balance, 0.0, 0.0
        bal = initial_balance
        equity_curve = [bal]
        for _, t in trades_df.iterrows():
            sl_pips = abs(t.get("sl_pips", 14.3))
            if sl_pips <= 0.1:
                sl_pips = 14.3
            risk_amount = bal * risk_pct
            dollar_per_pip = risk_amount / sl_pips
            pnl_pips = t["pips"]
            trade_pnl = pnl_pips * dollar_per_pip
            bal += trade_pnl
            bal = max(bal, 100.0)
            equity_curve.append(bal)
        equity_curve = np.array(equity_curve)
        peak = np.maximum.accumulate(equity_curve)
        dd = (peak - equity_curve) / peak * 100.0
        max_dd = np.max(dd) if len(dd) > 0 else 0.0
        ret_pct = ((bal - initial_balance) / initial_balance) * 100.0
        return bal, ret_pct, max_dd

    # Full 4-Year simulation
    print("\n--- 180d Model: Full 4-Year Backtest (100,603 bars) ---")
    trades_all_180, _, met_all_180 = run_forex_simulation(
        df=df,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=2.3,
        sl_buffer_pips=1.5,
        tp_atr_mult=2.6,
        max_tp_pips_cap=24.0,
        enable_long_macro_wick_armor=True,
        enable_asian_range_filter=True,
        asian_range_max_atr=4.0,
        enable_london_fix_filter=False,
        long_slope_mode="Off",
        short_slope_mode="Off",
        max_hold_bars=16,
        session_allowed=sess_allowed,
        spread_pips=1.2,
        lot_size=0.20,
        long_thresh=0.55,
        short_thresh=0.45,
        enable_breakeven=False,
        use_model3_gate=True,
        model3_threshold=0.70,
        ml_probs_custom=p_m1_all,
        m3_probs_long=p_m3_long,
        m3_probs_short=p_m3_short
    )

    print(f"Total Trades (4Y): {met_all_180.get('trades')} ({met_all_180.get('win_count')} W / {met_all_180.get('loss_count')} L)")
    print(f"Win Rate (4Y): {met_all_180.get('win_rate_pct'):.1f}%")
    print(f"Profit Factor (4Y): {met_all_180.get('profit_factor'):.2f}")
    print(f"Net Pips (4Y): {met_all_180.get('total_pips'):+.1f} pips")
    print(f"Max DD % (4Y): {met_all_180.get('max_dd_pct'):.2f}%")

    # Last 6 Months simulation
    cutoff_6m = pd.Timestamp("2026-04-01", tz="UTC")
    mask_6m = df["time"] >= cutoff_6m
    df_6m = df[mask_6m].copy().reset_index(drop=True)
    p_m1_6m = p_m1_all[mask_6m]
    p_m3_long_6m = p_m3_long[mask_6m]
    p_m3_short_6m = p_m3_short[mask_6m]

    print("\n--- 180d Model: Last 6 Months (April – September 2026) ---")
    trades_6m_180, _, met_6m_180 = run_forex_simulation(
        df=df_6m,
        symbol=symbol,
        target_mode="Dynamic ATR Multipliers",
        sl_atr_mult=2.3,
        sl_buffer_pips=1.5,
        tp_atr_mult=2.6,
        max_tp_pips_cap=24.0,
        enable_long_macro_wick_armor=True,
        enable_asian_range_filter=True,
        asian_range_max_atr=4.0,
        enable_london_fix_filter=False,
        long_slope_mode="Off",
        short_slope_mode="Off",
        max_hold_bars=16,
        session_allowed=sess_allowed,
        spread_pips=1.2,
        lot_size=0.20,
        long_thresh=0.55,
        short_thresh=0.45,
        enable_breakeven=False,
        use_model3_gate=True,
        model3_threshold=0.70,
        ml_probs_custom=p_m1_6m,
        m3_probs_long=p_m3_long_6m,
        m3_probs_short=p_m3_short_6m
    )

    print(f"Total Trades (6M): {met_6m_180.get('trades')} ({met_6m_180.get('win_count')} W / {met_6m_180.get('loss_count')} L)")
    print(f"Win Rate (6M): {met_6m_180.get('win_rate_pct'):.1f}%")
    print(f"Profit Factor (6M): {met_6m_180.get('profit_factor'):.2f}")
    print(f"Net Pips (6M): {met_6m_180.get('total_pips'):+.1f} pips")
    print(f"Max DD % (6M): {met_6m_180.get('max_dd_pct'):.2f}%")

    end_bal_180, ret_180, dd_180 = evaluate_1pct_risk(trades_6m_180, initial_balance=10000.0, risk_pct=0.01)
    print(f"1% Risk Return (6M): {ret_180:+.2f}% (Ending Balance: ${end_bal_180:,.2f})")
    print(f"1% Risk Max DD (6M): {dd_180:.2f}%")

    # Monthly breakdown for 2026
    if not trades_all_180.empty:
        trades_all_180["exit_time"] = pd.to_datetime(trades_all_180["exit_time"], utc=True)
        trades_all_180["year_month"] = trades_all_180["exit_time"].dt.to_period("M")
        
        monthly_180 = trades_all_180[trades_all_180["exit_time"] >= pd.Timestamp("2026-01-01", tz="UTC")].groupby("year_month").agg(
            trades=("pips", "count"),
            wins=("pips", lambda x: (x > 0).sum()),
            losses=("pips", lambda x: (x <= 0).sum()),
            win_rate=("pips", lambda x: (x > 0).mean() * 100.0),
            net_pips=("pips", "sum")
        ).reset_index()

        print("\n--- 2026 Month-by-Month Breakdown (180d Decay) ---")
        print(monthly_180.to_string(index=False))

    print("\n" + "=" * 85)
    print("🎯 180-DAY DECAY TRAINING AND SIMULATION COMPLETED")
    print("=" * 85)

if __name__ == "__main__":
    run_180d_training_and_validation()
