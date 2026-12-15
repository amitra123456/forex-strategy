"""
Train Purely Orthogonal EUR/USD Research Model 3 Gate
Excludes M1 probability echo (primary_prob, conviction_strength).
Focuses 100% on:
- Directional anti-chase extensions (EMA20, EMA50, EMA200)
- Candle rejection wicks (supportive vs opposing)
- Asian range & liquidity sweep traps
- Structural headroom to Asian High/Low and Previous Day High/Low
- Transatlantic sovereign yield spreads (Bund vs US10Y) & equity sentiment
- Volume expansion and exhaustion
Outputs:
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
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score

from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr
from data.db_manager import get_pair_parameters
from analysis.research_engine import compute_research_m1_probabilities
from research.causal_feature_pipeline import (
    extract_causal_m1_features,
    extract_causal_m3_features,
    ORTHOGONAL_M3_COLS
)

def train_orthogonal_m3():
    print("=" * 70)
    print("🚀 TRAINING PURE ORTHOGONAL EUR/USD MODEL 3 CONFLUENCE GATE")
    print("=" * 70)

    # 1. Load Data
    symbol = "EURUSD"
    df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet")
    if "time" not in df.columns:
        df["time"] = df.index
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    n_bars = len(df)
    split_idx = int(n_bars * 0.80)
    pip_mult = get_pip_multiplier(symbol)

    print(f"Total Bars: {n_bars:,} | Train Split (80%): {split_idx:,} | Test: {n_bars - split_idx:,}")
    print(f"Train End Date: {df['time'].iloc[split_idx]} | Test End Date: {df['time'].iloc[-1]}")

    # 2. Extract M1 Probabilities (using existing Research M1)
    m1_path = root_dir / "models" / "lgbm_m1_eurusd_research.joblib"
    print(f"\nComputing M1 directional probabilities using {m1_path.name}...")
    m1_probs = compute_research_m1_probabilities(df, symbol, m1_path.name, timeframe="M15")

    # 3. Generate Triple Barrier Trade Episodes
    print("\nGenerating Triple-Barrier Episodes for Model 3 Gate...")
    db_p = get_pair_parameters(symbol)
    sl_atr_mult = float(db_p.get("sl_atr_mult", 2.3))
    sl_buffer = float(db_p.get("sl_buffer_pips", 1.5))
    tp_atr_mult = float(db_p.get("tp_atr_mult", 2.6))
    horizon_m3 = int(db_p.get("max_hold_bars", 16))

    close_arr = df["close"].values
    high_arr = df["high"].values
    low_arr = df["low"].values
    atr_arr = compute_atr(df, pip_mult, 14).fillna(15.0).values

    trade_idx, trade_lbls, trade_dirs = [], [], []
    for i in range(100, n_bars - horizon_m3 - 5):
        p = m1_probs[i]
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

    is_train = trade_idx < split_idx
    is_test = trade_idx >= split_idx

    print(f"Generated {len(trade_lbls):,} episodes across full history.")
    print(f"Train Set: {is_train.sum():,} episodes (Base Win Rate: {np.mean(trade_lbls[is_train])*100:.1f}%)")
    print(f"Holdout Test Set: {is_test.sum():,} episodes (Base Win Rate: {np.mean(trade_lbls[is_test])*100:.1f}%)")

    # 4. Extract Causal M3 Features (Directional Matrices)
    print("\nExtracting Directional Orthogonal Features...")
    df_long = extract_causal_m3_features(df, symbol, m1_probs, direction=1)
    df_short = extract_causal_m3_features(df, symbol, m1_probs, direction=-1)

    feature_cols = [c for c in ORTHOGONAL_M3_COLS if c in df_long.columns]
    print(f"Orthogonal M3 Feature Columns ({len(feature_cols)}):")
    for idx_c, col in enumerate(feature_cols, 1):
        print(f"  {idx_c:2d}. {col}")

    # Build Episode Matrix
    feat_matrix = np.zeros((len(trade_idx), len(feature_cols)))
    for idx_pos, (t, d) in enumerate(zip(trade_idx, trade_dirs)):
        if d == 1:
            feat_matrix[idx_pos] = df_long[feature_cols].iloc[t].values
        else:
            feat_matrix[idx_pos] = df_short[feature_cols].iloc[t].values

    df_episodes = pd.DataFrame(feat_matrix, columns=feature_cols)

    X_train = df_episodes.loc[is_train].values
    y_train = trade_lbls[is_train]
    X_test = df_episodes.loc[is_test].values
    y_test = trade_lbls[is_test]

    # 5. Train LightGBM Orthogonal Classifier
    print("\nTraining LightGBM Orthogonal Model 3 Classifier...")
    params = {
        "objective": "binary",
        "boosting_type": "gbdt",
        "learning_rate": 0.03,
        "n_estimators": 200,
        "max_depth": 4,
        "num_leaves": 15,
        "min_child_samples": 50,
        "subsample": 0.80,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.5,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbose": -1,
        "n_jobs": -1
    }

    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)

    # 6. Evaluate on Test Set
    p_test = model.predict_proba(X_test)[:, 1]
    oos_auc = roc_auc_score(y_test, p_test)
    print(f"\n📊 Model 3 Out-of-Sample AUC: {oos_auc:.4f}")

    for gate_t in [0.65, 0.70, 0.72, 0.75]:
        passed = p_test >= gate_t
        if np.sum(passed) > 0:
            pass_wr = np.mean(y_test[passed]) * 100
            print(f"   Gate >= {gate_t:.2f}: Passed = {np.sum(passed):5,d} ({np.mean(passed)*100:4.1f}%) | Realized OOS Win Rate = {pass_wr:5.1f}% (Base: {np.mean(y_test)*100:4.1f}%)")

    # 7. Feature Importance Analysis
    imp_gain = pd.Series(model.booster_.feature_importance(importance_type="gain"), index=feature_cols).sort_values(ascending=False)
    imp_splits = pd.Series(model.booster_.feature_importance(importance_type="split"), index=feature_cols).sort_values(ascending=False)

    print("\n" + "=" * 70)
    print("🏆 ORTHOGONAL MODEL 3 FEATURE IMPORTANCE (GAIN)")
    print("=" * 70)
    for rank, (feat, g) in enumerate(imp_gain.items(), 1):
        sp = imp_splits[feat]
        pct = (g / imp_gain.sum()) * 100
        print(f"  {rank:2d}. {feat:<28} Gain: {g:10.1f} ({pct:4.1f}%) | Splits: {sp:4d}")

    # 8. Save Artifacts
    target_path = root_dir / "models" / "lgbm_model3_eurusd_research.joblib"
    backup_path = root_dir / "models" / "lgbm_model3_eurusd_orthogonal.joblib"

    payload = {
        "model": model,
        "feature_cols": feature_cols,
        "symbol": symbol,
        "timeframe": "M15",
        "architecture_version": "v6_institutional_pure_orthogonal_m3",
        "trained_bars": int(n_bars),
        "trained_episodes": int(len(trade_lbls)),
        "train_episodes": int(is_train.sum()),
        "oos_auc": float(oos_auc),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "primary_prob_included": False
    }

    joblib.dump(payload, target_path)
    joblib.dump(payload, backup_path)
    print(f"\n✅ Successfully serialized Orthogonal Model 3 to:")
    print(f"   -> {target_path}")
    print(f"   -> {backup_path}")

if __name__ == "__main__":
    train_orthogonal_m3()
