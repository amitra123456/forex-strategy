"""
Train Upgraded Purely Orthogonal EUR/USD Structural Gate Model (ANT_FOREX Research v7)
- Converts raw overlapping boundary and slope features into purely orthogonal Directional Headroom and Tailwinds
- Evaluates Out-of-Sample ROC-AUC via Purged Walk-Forward Cross Validation
- Replaces raw overlapping gate with the orthogonal gate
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
from sklearn.metrics import roc_auc_score, log_loss
import lightgbm as lgb

from research.eurusd_structural_feature_engine import (
    extract_structural_features,
    extract_orthogonal_gate_features,
    STRUCTURAL_GATE_ORTHOGONAL_COLS
)
from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr

MODEL_DIR = PROJECT_ROOT / "models"


def compute_sample_weights(timestamps: pd.Series, half_life_days=None) -> np.ndarray:
    if half_life_days is None:
        return np.ones(len(timestamps), dtype=float)
    ts = pd.to_datetime(timestamps, utc=True)
    max_t = ts.max()
    age_days = (max_t - ts).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2.0) * age_days / half_life_days).values


def run_orthogonal_gate_training():
    print("=" * 95)
    print("🛡️ TRAINING UPGRADED PURELY ORTHOGONAL STRUCTURAL GATE (MODEL 3)")
    print("   Eliminating Double-Counting & Split Entanglement with Directional Headroom & Tailwinds")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    n_load = 45000
    df = pd.read_parquet(data_path).tail(n_load).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Dataset Loaded: {len(df):,} bars | From {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

    # 1. Extract base features
    print("\n[Step 1/3] Extracting Features...")
    X_m1, X_gate_base = extract_structural_features(df, "EURUSD")

    # Load master M1 research model
    m1_path = MODEL_DIR / "research_m1_eurusd_structural_v7.joblib"
    m1_pkg = joblib.load(m1_path)
    best_hl_val = m1_pkg.get("half_life_days", None)

    probs_all = m1_pkg["model"].predict_proba(X_m1[m1_pkg["feature_cols"]])
    p_up_all = probs_all[:, 2]
    p_down_all = probs_all[:, 0]

    # Valid mask
    valid_mask = (np.arange(len(df)) >= 480) & (np.arange(len(df)) < (len(df) - 32))
    pip_mult = 10000.0
    c_vals = df["close"].values
    h_vals = df["high"].values
    l_vals = df["low"].values
    atr_vals = compute_atr(df, pip_mult, 14).values / pip_mult
    times = df["time"]

    print("\n[Step 2/3] Generating Triple-Barrier Target Signals...")
    # Candidate signals
    gate_samples = []
    indices = np.where(valid_mask)[0]

    for i in indices:
        if i >= len(df) - 20:
            continue

        p_u = p_up_all[i]
        p_d = p_down_all[i]
        sig = 0
        alpha_prob = 0.0

        if p_u >= 0.38 and p_u > p_d:
            sig = 1
            alpha_prob = p_u
        elif p_d >= 0.38 and p_d > p_u:
            sig = -1
            alpha_prob = p_d

        if sig == 0:
            continue

        c0 = c_vals[i]
        cur_atr = max(atr_vals[i], 0.0005)
        cur_atr_pips = cur_atr * pip_mult
        tp_dist_pips = min(2.6 * cur_atr_pips, 24.0)
        sl_dist_pips = 2.3 * cur_atr_pips + 1.5

        tp_price = c0 + (tp_dist_pips / pip_mult) if sig == 1 else c0 - (tp_dist_pips / pip_mult)
        sl_price = c0 - (sl_dist_pips / pip_mult) if sig == 1 else c0 + (sl_dist_pips / pip_mult)

        outcome = 0
        for b in range(i + 1, min(i + 17, len(df))):
            hb = h_vals[b]
            lb = l_vals[b]
            if sig == 1:
                if lb <= sl_price:
                    outcome = 0
                    break
                elif hb >= tp_price:
                    outcome = 1
                    break
            else:
                if hb >= sl_price:
                    outcome = 0
                    break
                elif lb <= tp_price:
                    outcome = 1
                    break

        # Compute Orthogonal Features row
        # 1. Symmetric Volatility / Regime
        vr = X_gate_base['vr_15m_5d'].iloc[i]
        rv = X_gate_base['rv4_over_rv32'].iloc[i]
        atr_z = X_gate_base['atr15_hour_z'].iloc[i]
        rnd_dist = X_gate_base['round_number_dist'].iloc[i]

        # 2. Directional Headroom
        pdh_dist = X_m1['dist_prev_day_hi'].iloc[i]
        pdl_dist = X_m1['dist_prev_day_lo'].iloc[i]
        headroom_pdh = -pdh_dist if sig == 1 else pdl_dist

        ash_dist = X_m1['dist_asian_hi'].iloc[i]
        asl_dist = X_m1['dist_asian_lo'].iloc[i]
        headroom_ash = -ash_dist if sig == 1 else asl_dist

        # 3. Directional Tailwinds
        dir_slope = sig * X_m1['slope_1h'].iloc[i]
        dir_flow = sig * X_m1['dollar_vs_euro_driver'].iloc[i]
        dir_yield_1d = sig * X_gate_base['bund_vs_us10y_1d'].iloc[i]
        dir_yield_5d = sig * X_gate_base['bund_vs_us10y_5d'].iloc[i]
        dir_equity = sig * X_gate_base['stoxx_vs_spy_1d'].iloc[i]

        # 4. Volatility / Sentiment
        vix = X_gate_base['vix_level'].iloc[i]
        sentiment = X_gate_base['risk_sentiment'].iloc[i]

        # 5. Directional Wicks
        supp_wick = X_m1['lower_wick_ratio'].iloc[i] if sig == 1 else X_m1['upper_wick_ratio'].iloc[i]
        opp_wick = X_m1['upper_wick_ratio'].iloc[i] if sig == 1 else X_m1['lower_wick_ratio'].iloc[i]

        gate_samples.append({
            'bar_idx': i,
            'time': times.iloc[i],
            'alpha_prob': alpha_prob,
            'vr_15m_5d': vr,
            'rv4_over_rv32': rv,
            'atr15_hour_z': atr_z,
            'round_number_dist': rnd_dist,
            'headroom_pdh_pdl': headroom_pdh,
            'headroom_asian': headroom_ash,
            'directional_slope_1h': dir_slope,
            'directional_flow': dir_flow,
            'directional_yield_1d': dir_yield_1d,
            'directional_yield_5d': dir_yield_5d,
            'directional_equity': dir_equity,
            'vix_level': vix,
            'risk_sentiment': sentiment,
            'supportive_wick': supp_wick,
            'opposing_wick': opp_wick,
            'target': outcome
        })

    gate_df = pd.DataFrame(gate_samples).dropna()
    print(f"Total candidate signals: {len(gate_df):,} | Target Win Rate (TP before SL): {gate_df['target'].mean():.1%}")

    # 4-Fold Purged Walk-Forward Cross Validation
    print("\n[Step 3/3] Out-of-Sample Purged Walk-Forward Cross Validation...")
    n_samples = len(gate_df)
    test_size = 2000
    n_splits = 4
    purge = 16

    fold_aucs = []
    X_ortho = gate_df[STRUCTURAL_GATE_ORTHOGONAL_COLS]
    y_target = gate_df['target'].values
    times_gate = gate_df['time']

    for fold in range(n_splits):
        test_start = n_samples - ((n_splits - fold) * test_size)
        test_end = test_start + test_size
        train_end = test_start - purge

        if train_end < 3000:
            continue

        X_tr = X_ortho.iloc[:train_end]
        y_tr = y_target[:train_end]
        X_te = X_ortho.iloc[test_start:test_end]
        y_te = y_target[test_start:test_end]

        w_tr = compute_sample_weights(times_gate.iloc[:train_end], best_hl_val)

        clf = lgb.LGBMClassifier(
            n_estimators=150,
            learning_rate=0.03,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        clf.fit(X_tr, y_tr, sample_weight=w_tr)
        preds = clf.predict_proba(X_te)[:, 1]
        auc = roc_auc_score(y_te, preds)
        fold_aucs.append(auc)
        print(f"  Fold {fold+1}: Out-of-Sample ROC-AUC = {auc:.4f}")

    mean_oos_auc = np.mean(fold_aucs)
    print(f"\n🏆 Mean Out-of-Sample ROC-AUC: {mean_oos_auc:.4f} (vs 0.6601 with raw overlapping features)")

    # Train Final Upgraded Gate Model on all candidate signals
    final_weights = compute_sample_weights(times_gate, best_hl_val)
    final_gate_clf = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    final_gate_clf.fit(X_ortho, y_target, sample_weight=final_weights)

    # Feature Importance Breakdown
    imp_df = pd.DataFrame({
        'feature': STRUCTURAL_GATE_ORTHOGONAL_COLS,
        'importance_splits': final_gate_clf.feature_importances_,
        'importance_gain': final_gate_clf.booster_.feature_importance(importance_type='gain')
    }).sort_values('importance_gain', ascending=False)

    print("\n--- TOP ORTHOGONAL GATE FEATURES (By Information Gain) ---")
    print(imp_df.to_string(index=False))

    # Save to research model path
    save_path = MODEL_DIR / "research_gate_m3_eurusd_structural_v7.joblib"
    payload = {
        "model": final_gate_clf,
        "feature_cols": STRUCTURAL_GATE_ORTHOGONAL_COLS,
        "architecture_version": "v7_purely_orthogonal_structural_gate",
        "symbol": "EURUSD",
        "timeframe": "M15",
        "oos_roc_auc": mean_oos_auc,
        "model_filename": save_path.name
    }
    joblib.dump(payload, save_path)
    print(f"\n💾 Saved Upgraded Purely Orthogonal Gate Model to: {save_path.name}")
    print("=" * 95)


if __name__ == "__main__":
    run_orthogonal_gate_training()
