"""
Clean Causal Streamlined Training Pipeline for EUR/USD (ANT_FOREX Research)
Retrains Streamlined Model 1 (25 continuous features) and Model 3 (25 orthogonal features)
with 100% strict causality:
- Strict 1-Day Lag on Daily Macro (.shift(1)) so intraday bars only see yesterday's confirmed close.
- Out-of-Sample Holdout: Evaluated strictly on the last 20,121 bars (~1 full calendar year: Dec 2025 - Sep 2026).
- Zero Breakeven, realistic spread (0.8 pips), and rolling alpha conviction exits.
- Saves clean artifacts to models/ and research/models/ as lgbm_m1_eurusd_research.joblib & lgbm_model3_eurusd_research.joblib.
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from datetime import datetime, timezone
from sklearn.metrics import roc_auc_score, accuracy_score, log_loss

from config.pairs import get_pip_multiplier
from data.db_manager import get_pair_parameters
from data.macro_data_loader import align_macro_features
from data.triangular_features import build_triangular_features
from data.data_loader import compute_atr
from models.train_pair_ecosystem import compute_sample_weights
from research.session_feature_study.benchmark_m1_m3 import (
    build_research_m1_features, build_research_m3_features,
    M1_STREAMLINED_COLS, M3_STREAMLINED_COLS
)
from analysis.simulation_engine import run_forex_simulation

RESEARCH_DIR = root_dir / "research"
RESEARCH_MODELS_DIR = RESEARCH_DIR / "models"
MODELS_DIR = root_dir / "models"
RESEARCH_MODELS_DIR.mkdir(parents=True, exist_ok=True)


def train_and_evaluate():
    print("=" * 85)
    print("🚀 TRAINING CLEAN CAUSAL STREAMLINED EUR/USD RESEARCH MODELS")
    print("=" * 85)

    # 1. Load Data
    parquet_path = root_dir / "data" / "historical" / "EURUSD_M15.parquet"
    raw_df = pd.read_parquet(parquet_path)
    raw_df["time"] = pd.to_datetime(raw_df["time"], utc=True)
    raw_df.sort_values("time", inplace=True)
    raw_df.reset_index(drop=True, inplace=True)
    n_bars = len(raw_df)
    split_idx = int(n_bars * 0.80)

    print(f"Loaded {n_bars:,} bars ({raw_df['time'].min().strftime('%Y-%m-%d')} to {raw_df['time'].max().strftime('%Y-%m-%d')})")
    print(f"Train Set: {split_idx:,} bars | Strict Out-of-Sample Test Set: {n_bars - split_idx:,} bars (~1 full year)")

    # 2. Align Causal Macro (1-Day Lag: lag_days=1)
    print("\nAligning strictly causal macro features (1-day lag to eliminate lookahead)...")
    m_df = align_macro_features(raw_df, "EURUSD", lag_days=1)
    tri_df, _ = build_triangular_features(m_df, symbol="EURUSD", timeframe="M15")

    # 3. Build Model 1 Features
    print("Building M1 Streamlined Feature Matrix (25 continuous features)...")
    X_m1_all = build_research_m1_features(m_df)
    fwd_ret = m_df["close"].shift(-8) - m_df["close"]
    y_m1_all = (fwd_ret > 0).astype(int).values

    # Train / Test Masks
    train_mask = (np.arange(n_bars) < split_idx) & (np.arange(n_bars) >= 100) & ~np.isnan(fwd_ret)
    test_mask = (np.arange(n_bars) >= split_idx) & (np.arange(n_bars) < (n_bars - 8)) & ~np.isnan(fwd_ret)

    # Sample weights: 540-day exponential half-life
    w_all = compute_sample_weights(m_df["time"], 540.0)
    w_train = w_all[train_mask]

    X_m1_tr = X_m1_all[M1_STREAMLINED_COLS].iloc[train_mask]
    y_m1_tr = y_m1_all[train_mask]
    X_m1_te = X_m1_all[M1_STREAMLINED_COLS].iloc[test_mask]
    y_m1_te = y_m1_all[test_mask]

    # Train Model 1
    dtrain_m1 = lgb.Dataset(X_m1_tr, label=y_m1_tr, weight=w_train)
    params_m1 = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 31,
        "max_depth": 5,
        "feature_fraction": 0.80,
        "bagging_fraction": 0.80,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m1 = lgb.train(params_m1, dtrain_m1, num_boost_round=180)

    # Evaluate Model 1 OOS
    p_m1_test = booster_m1.predict(X_m1_te)
    m1_auc = roc_auc_score(y_m1_te, p_m1_test)
    hc_mask = (p_m1_test >= 0.55) | (p_m1_test <= 0.45)
    hc_acc = accuracy_score(y_m1_te[hc_mask], (p_m1_test[hc_mask] >= 0.50).astype(int)) if np.sum(hc_mask) > 0 else 0.5
    print(f"\n📊 Model 1 Out-of-Sample Performance (Zero Lookahead):")
    print(f"   AUC: {m1_auc:.4f} | High-Conv Acc: {hc_acc*100:.2f}% (Coverage: {np.mean(hc_mask)*100:.1f}%)")

    # Generate Model 1 probabilities across the whole dataset
    p_m1_all = booster_m1.predict(X_m1_all[M1_STREAMLINED_COLS])

    # 4. Generate Triple-Barrier Episodes for Model 3
    print("\nGenerating Triple-Barrier Episodes for Model 3...")
    db_p = get_pair_parameters("EURUSD")
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon = int(db_p.get("max_hold_bars", 16))
    pip_mult = 10000.0

    close_arr = raw_df["close"].values
    high_arr = raw_df["high"].values
    low_arr = raw_df["low"].values
    atr_arr = compute_atr(raw_df, pip_mult, 14).values

    trade_idx, trade_lbls, trade_dirs = [], [], []
    # Generate episodes only from training set for training M3
    for i in range(100, split_idx - horizon - 5):
        p = p_m1_all[i]
        if p >= 0.54: d = 1
        elif p <= 0.46: d = -1
        else: continue

        c_atr = max(atr_arr[i], 3.5)
        entry_p = close_arr[i]
        sl_d = (sl_atr_mult * c_atr + sl_buffer) / pip_mult
        tp_d = (tp_atr_mult * c_atr) / pip_mult

        sl_p = entry_p - sl_d if d == 1 else entry_p + sl_d
        tp_p = entry_p + tp_d if d == 1 else entry_p - tp_d

        win = 0
        hit = False
        for h in range(1, horizon + 1):
            bh, bl = high_arr[i + h], low_arr[i + h]
            if d == 1:
                if bl <= sl_p: win = 0; hit = True; break
                elif bh >= tp_p: win = 1; hit = True; break
            else:
                if bh >= sl_p: win = 0; hit = True; break
                elif bl <= tp_p: win = 1; hit = True; break
        if not hit:
            final_c = close_arr[i + horizon]
            pnl = (final_c - entry_p) * pip_mult if d == 1 else (entry_p - final_c) * pip_mult
            win = 1 if pnl > 0 else 0

        trade_idx.append(i)
        trade_lbls.append(win)
        trade_dirs.append(d)

    print(f"Generated {len(trade_lbls):,} historical trade episodes (Base Win Rate: {np.mean(trade_lbls)*100:.1f}%)")

    # 5. Build Model 3 Features
    print("Building M3 Streamlined Orthogonal Features (25 features)...")
    X_m3_full = build_research_m3_features(m_df, p_m1_all, tri_df)
    X_m3_tr = X_m3_full.iloc[trade_idx][M3_STREAMLINED_COLS]
    y_m3_tr = np.array(trade_lbls)

    dtrain_m3 = lgb.Dataset(X_m3_tr, label=y_m3_tr)
    params_m3 = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.035,
        "num_leaves": 24,
        "max_depth": 5,
        "feature_fraction": 0.85,
        "bagging_fraction": 0.85,
        "bagging_freq": 5,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1
    }
    booster_m3 = lgb.train(params_m3, dtrain_m3, num_boost_round=180)

    # 6. Save Research Models
    m1_payload = {
        "model": booster_m1,
        "feature_cols": M1_STREAMLINED_COLS,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "timeframe_tag": "15min",
        "best_half_life": 540,
        "best_half_life_str": "540d",
        "half_life_tag": "hl540d",
        "architecture_version": "v2_streamlined_continuous_25",
        "trained_bars": int(np.sum(train_mask)),
        "high_conviction_acc": hc_acc * 100.0,
        "trained_at": datetime.now(timezone.utc).isoformat()
    }
    m3_payload = {
        "model": booster_m3,
        "feature_cols": M3_STREAMLINED_COLS,
        "symbol": "EURUSD",
        "timeframe": "M15",
        "architecture_version": "v2_streamlined_orthogonal_25",
        "trained_bars": len(trade_lbls),
        "trained_at": datetime.now(timezone.utc).isoformat()
    }

    joblib.dump(m1_payload, MODELS_DIR / "lgbm_m1_eurusd_research.joblib")
    joblib.dump(m3_payload, MODELS_DIR / "lgbm_model3_eurusd_research.joblib")
    joblib.dump(m1_payload, RESEARCH_MODELS_DIR / "lgbm_m1_eurusd_research.joblib")
    joblib.dump(m3_payload, RESEARCH_MODELS_DIR / "lgbm_model3_eurusd_research.joblib")
    print("\n✅ Successfully deployed research models:")
    print("   - models/lgbm_m1_eurusd_research.joblib")
    print("   - models/lgbm_model3_eurusd_research.joblib")

    # 7. End-to-End Simulation on Strict Out-of-Sample Test Set
    print("\n" + "=" * 85)
    print("📈 EXECUTING END-TO-END STRICT OUT-OF-SAMPLE BACKTEST (1 FULL CALENDAR YEAR)")
    print("=" * 85)

    df_test_candles = raw_df.iloc[split_idx:].copy().reset_index(drop=True)
    from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities

    p_m1_sim = compute_research_m1_probabilities(df_test_candles, "EURUSD", "lgbm_m1_eurusd_research.joblib", timeframe="M15")
    p_m3_l = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=1, timeframe="M15")
    p_m3_s = compute_research_m3_probabilities(df_test_candles, "EURUSD", "lgbm_model3_eurusd_research.joblib", p_m1_sim, direction=-1, timeframe="M15")

    threshold_sweep = [0.65, 0.68, 0.70, 0.72]
    for th in threshold_sweep:
        trades, equity, metrics = run_forex_simulation(
            df=df_test_candles,
            symbol="EURUSD",
            target_mode="Dynamic ATR Multipliers",
            sl_atr_mult=sl_atr_mult,
            sl_buffer_pips=sl_buffer,
            tp_atr_mult=tp_atr_mult,
            sl_pips=14.3,
            tp_pips=14.5,
            max_hold_bars=horizon,
            enable_breakeven=False,  # STRICT PROHIBITION IN GEMINI.md
            enable_trailing=False,
            trail_dist_pips=14.3,
            spread_pips=0.8,
            engine_mode="LightGBM ML Conviction",
            long_thresh=0.55,
            short_thresh=0.45,
            session_allowed=None,
            ml_probs_custom=p_m1_sim,
            m3_probs_long=p_m3_l,
            m3_probs_short=p_m3_s,
            model3_threshold=th,
            use_model3_gate=True,
            enable_rolling_alpha_exit=True,
            enable_rolling_grace_10m=True,
            capital=10000.0,
            lot_size=0.20
        )
        n_tr = metrics.get('trades', 0)
        wr = metrics.get('win_rate_pct', 0.0)
        pf = metrics.get('profit_factor', 0.0)
        pips = metrics.get('total_pips', 0.0)
        dd = metrics.get('max_dd_pct', 0.0)
        print(f"M3 Cutoff >= {th:.2f}: Trades={n_tr:3d} | Win Rate={wr:5.2f}% | PF={pf:4.2f} | Net Pips={pips:+7.1f}p | Max DD={dd:5.2f}%")


if __name__ == "__main__":
    train_and_evaluate()
