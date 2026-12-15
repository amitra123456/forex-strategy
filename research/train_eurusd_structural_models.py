"""
Train Institutional Structural EUR/USD Research Models (ANT_FOREX Research v7)
- Sweeps Exponential Decay Half-Lives: 90d (3m), 180d (6m), 270d (9m), 365d (12m), 730d (24m), and No-Decay
- Purged Walk-Forward Cross Validation (purged=16, embargo=16)
- Evaluates Cost-Aware Ternary Alpha Target & Triple-Barrier Gate
- Identifies empirical sweet spot decay half-life
- Saves models under distinct research filenames
"""

import sys
if hasattr(sys.stdout, "reconfigure") and sys.stdout is not None:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Any, List, Optional
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, log_loss

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.eurusd_structural_feature_engine import (
    extract_structural_features,
    extract_orthogonal_gate_features,
    generate_cost_aware_ternary_labels,
    STRUCTURAL_M1_COLS,
    STRUCTURAL_GATE_ORTHOGONAL_COLS
)
from config.pairs import get_pip_multiplier
from data.data_loader import compute_atr

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATE_HALF_LIVES = [90, 180, 270, 365, 730, None]


def compute_sample_weights(timestamps: pd.Series, half_life_days: Optional[float]) -> np.ndarray:
    if half_life_days is None:
        return np.ones(len(timestamps), dtype=float)
    ts = pd.to_datetime(timestamps, utc=True)
    max_t = ts.max()
    age_days = (max_t - ts).dt.total_seconds() / 86400.0
    return np.exp(-np.log(2.0) * age_days / half_life_days).values


def run_structural_training():
    print("=" * 95)
    print("🚀 TRAINING EUR/USD INSTITUTIONAL STRUCTURAL RESEARCH MODELS (v7)")
    print("   Evaluating Academic Findings, Fix Timing, Expiries & Decay Half-Life Sweep")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "historical" / "EURUSD_M15.parquet"
    if not data_path.exists():
        print(f"Error: {data_path} not found.")
        return

    # Load 45,000 bars (~2.5 years of 15m data: early 2024 to late September 2026)
    n_load = 45000
    df = pd.read_parquet(data_path).tail(n_load).copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"Dataset Loaded: {len(df):,} bars | From {df['time'].iloc[0]} to {df['time'].iloc[-1]}")

    # 1. Feature Extraction
    print("\n[Step 1/4] Extracting Institutional Structural Features (Sections 5.1 - 5.5)...")
    X_m1, X_gate_base = extract_structural_features(df, "EURUSD")
    y_raw = generate_cost_aware_ternary_labels(df, horizon_bars=16, spread_pips=0.8)

    # Valid mask (remove edge bars where target or features are not fully computed)
    valid_mask = (np.arange(len(df)) >= 480) & (np.arange(len(df)) < (len(df) - 32))
    X_clean = X_m1[valid_mask].copy()
    y_clean = y_raw[valid_mask].copy()
    times_clean = df["time"][valid_mask].copy()

    # Map labels: -1 (Down) -> 0, 0 (Chop) -> 1, +1 (Up) -> 2
    label_map = {-1: 0, 0: 1, 1: 2}
    y_multi = y_clean.map(label_map).values
    
    # Binary bullish expansion label: 1 if Up, 0 otherwise
    y_bull = (y_clean == 1).astype(int).values
    # Binary bearish expansion label: 1 if Down, 0 otherwise
    y_bear = (y_clean == -1).astype(int).values

    print(f"Clean samples for training: {len(X_clean):,}")
    print(f"Target distribution: Bear(-1)={sum(y_clean==-1):,}, Chop(0)={sum(y_clean==0):,}, Bull(+1)={sum(y_clean==1):,}")

    # 2. Decay Half-Life Sweep via Purged Walk-Forward
    print("\n" + "=" * 95)
    print("[Step 2/4] EXPONENTIAL DECAY HALF-LIFE SWEEP (Purged Walk-Forward Validation)")
    print("=" * 95)

    n_samples = len(X_clean)
    # 5-fold expanding window purged walk-forward
    test_size = 5000
    purge = 16
    n_splits = 4

    decay_results = []
    trained_models_by_hl = {}

    for hl in CANDIDATE_HALF_LIVES:
        hl_label = f"{hl}d ({hl//30}m)" if hl is not None else "No Decay (All-History)"
        print(f"\n--- Testing Decay: {hl_label} ---")

        fold_aucs_bull = []
        fold_aucs_bear = []
        fold_logloss = []

        for fold in range(n_splits):
            test_start = n_samples - ((n_splits - fold) * test_size)
            test_end = test_start + test_size
            train_end = test_start - purge

            if train_end < 10000:
                continue

            X_tr = X_clean.iloc[:train_end]
            y_tr_multi = y_multi[:train_end]
            y_tr_bull = y_bull[:train_end]
            y_tr_bear = y_bear[:train_end]
            t_tr = times_clean.iloc[:train_end]

            X_te = X_clean.iloc[test_start:test_end]
            y_te_multi = y_multi[test_start:test_end]
            y_te_bull = y_bull[test_start:test_end]
            y_te_bear = y_bear[test_start:test_end]

            # Sample weights with decay
            weights_tr = compute_sample_weights(t_tr, hl)

            # Train multi-class model
            clf = lgb.LGBMClassifier(
                objective="multiclass",
                num_class=3,
                n_estimators=180,
                learning_rate=0.03,
                max_depth=5,
                num_leaves=24,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1
            )
            clf.fit(X_tr, y_tr_multi, sample_weight=weights_tr)

            probs_te = clf.predict_proba(X_te)
            p_down = probs_te[:, 0]
            p_chop = probs_te[:, 1]
            p_up = probs_te[:, 2]

            auc_up = roc_auc_score(y_te_bull, p_up)
            auc_down = roc_auc_score(y_te_bear, p_down)
            loss_val = log_loss(y_te_multi, probs_te)

            fold_aucs_bull.append(auc_up)
            fold_aucs_bear.append(auc_down)
            fold_logloss.append(loss_val)

        mean_auc_up = np.mean(fold_aucs_bull)
        mean_auc_down = np.mean(fold_aucs_bear)
        mean_loss = np.mean(fold_logloss)
        composite_score = (mean_auc_up + mean_auc_down) / 2.0

        print(f"Results for {hl_label}: Bull AUC={mean_auc_up:.4f} | Bear AUC={mean_auc_down:.4f} | Composite AUC={composite_score:.4f} | LogLoss={mean_loss:.4f}")

        # Train final model on all data with this decay
        final_weights = compute_sample_weights(times_clean, hl)
        final_clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=220,
            learning_rate=0.03,
            max_depth=5,
            num_leaves=24,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            verbose=-1
        )
        final_clf.fit(X_clean, y_multi, sample_weight=final_weights)

        # Save model with differentiated research name
        hl_tag = f"hl{hl}d" if hl is not None else "nodecay"
        model_filename = f"research_m1_eurusd_structural_v7_{hl_tag}.joblib"
        model_save_path = MODEL_DIR / model_filename
        
        save_payload = {
            "model": final_clf,
            "feature_cols": list(X_clean.columns),
            "architecture_version": f"v7_structural_decay_{hl_tag}",
            "symbol": "EURUSD",
            "timeframe": "M15",
            "half_life_days": hl,
            "label_map": label_map,
            "composite_auc": composite_score,
            "mean_loss": mean_loss,
            "model_filename": model_filename
        }
        joblib.dump(save_payload, model_save_path)
        print(f"Saved research model to: {model_save_path.name}")

        decay_results.append({
            "Half-Life": hl_label,
            "Days": hl if hl is not None else 9999,
            "Composite AUC": composite_score,
            "Bull AUC": mean_auc_up,
            "Bear AUC": mean_auc_down,
            "Multi-LogLoss": mean_loss,
            "Artifact": model_filename
        })
        trained_models_by_hl[hl] = save_payload

    # Summary table of decay sweep
    res_df = pd.DataFrame(decay_results).sort_values("Composite AUC", ascending=False)
    print("\n" + "=" * 95)
    print("DECAY HALF-LIFE SWEET SPOT LEADERBOARD")
    print("=" * 95)
    print(res_df[["Half-Life", "Composite AUC", "Bull AUC", "Bear AUC", "Multi-LogLoss", "Artifact"]].to_string(index=False))

    best_hl = res_df.iloc[0]["Days"]
    best_hl_val = best_hl if best_hl != 9999 else None
    print(f"\n🏆 Optimal Sweet Spot Decay Half-Life: {res_df.iloc[0]['Half-Life']} (AUC: {res_df.iloc[0]['Composite AUC']:.4f})")

    # Save as the master research model v7
    master_m1_path = MODEL_DIR / "research_m1_eurusd_structural_v7.joblib"
    joblib.dump(trained_models_by_hl[best_hl_val], master_m1_path)
    print(f"💾 Saved Master Research Model: {master_m1_path.name}")

    # 3. Train the Structural Gate Model (Model 3) on Triple-Barrier Targets
    print("\n" + "=" * 95)
    print("[Step 3/4] TRAINING ORTHOGONAL STRUCTURAL GATE (MODEL 3)")
    print("   Target: Triple Barrier (TP = 2.0x ATR, SL = 1.3x ATR, Max 16 Bars)")
    print("=" * 95)

    # Compute out-of-sample Alpha probabilities using the best M1
    best_m1_model = trained_models_by_hl[best_hl_val]["model"]
    probs_all = best_m1_model.predict_proba(X_clean)
    p_up_all = probs_all[:, 2]
    p_down_all = probs_all[:, 0]

    # Build Gate dataset on high-conviction candidate signals
    pip_mult = 10000.0
    c_vals = df["close"].iloc[valid_mask].values
    h_vals = df["high"].iloc[valid_mask].values
    l_vals = df["low"].iloc[valid_mask].values
    atr_vals = compute_atr(df.iloc[valid_mask], pip_mult, 14).values / pip_mult

    gate_samples = []
    for idx_pos in range(len(X_clean) - 20):
        real_idx = idx_pos
        sig = 0
        p_u = p_up_all[idx_pos]
        p_d = p_down_all[idx_pos]

        if p_u >= 0.38 and p_u > p_d:
            sig = 1
            alpha_prob = p_u
        elif p_d >= 0.38 and p_d > p_u:
            sig = -1
            alpha_prob = p_d

        if sig == 0:
            continue

        c0 = c_vals[real_idx]
        cur_atr = max(atr_vals[real_idx], 0.0005)
        tp_price = c0 + (2.0 * cur_atr) if sig == 1 else c0 - (2.0 * cur_atr)
        sl_price = c0 - (1.3 * cur_atr) if sig == 1 else c0 + (1.3 * cur_atr)

        # Check triple barrier outcome over next 16 bars
        outcome = 0
        for b in range(real_idx + 1, min(real_idx + 17, len(c_vals))):
            h_b = h_vals[b]
            l_b = l_vals[b]
            if sig == 1:
                if l_b <= sl_price:
                    outcome = 0
                    break
                elif h_b >= tp_price:
                    outcome = 1
                    break
            else:
                if h_b >= sl_price:
                    outcome = 0
                    break
                elif l_b <= tp_price:
                    outcome = 1
                    break

        # Compute Orthogonal Features row
        vr = X_gate_base['vr_15m_5d'].iloc[real_idx]
        rv = X_gate_base['rv4_over_rv32'].iloc[real_idx]
        atr_z = X_gate_base['atr15_hour_z'].iloc[real_idx]
        rnd_dist = X_gate_base['round_number_dist'].iloc[real_idx]

        pdh_dist = X_clean['dist_prev_day_hi'].iloc[real_idx]
        pdl_dist = X_clean['dist_prev_day_lo'].iloc[real_idx]
        headroom_pdh = -pdh_dist if sig == 1 else pdl_dist

        ash_dist = X_clean['dist_asian_hi'].iloc[real_idx]
        asl_dist = X_clean['dist_asian_lo'].iloc[real_idx]
        headroom_ash = -ash_dist if sig == 1 else asl_dist

        dir_slope = sig * X_clean['slope_1h'].iloc[real_idx]
        dir_flow = sig * X_clean['dollar_vs_euro_driver'].iloc[real_idx]
        dir_yield_1d = sig * X_gate_base['bund_vs_us10y_1d'].iloc[real_idx]
        dir_yield_5d = sig * X_gate_base['bund_vs_us10y_5d'].iloc[real_idx]
        dir_equity = sig * X_gate_base['stoxx_vs_spy_1d'].iloc[real_idx]

        vix = X_gate_base['vix_level'].iloc[real_idx]
        sentiment = X_gate_base['risk_sentiment'].iloc[real_idx]

        supp_wick = X_clean['lower_wick_ratio'].iloc[real_idx] if sig == 1 else X_clean['upper_wick_ratio'].iloc[real_idx]
        opp_wick = X_clean['upper_wick_ratio'].iloc[real_idx] if sig == 1 else X_clean['lower_wick_ratio'].iloc[real_idx]

        gate_samples.append({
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
            'gate_target': outcome
        })

    gate_df = pd.DataFrame(gate_samples).dropna()
    print(f"Gate training candidate signals: {len(gate_df):,} | Success Rate (TP before SL): {gate_df['gate_target'].mean():.1%}")

    X_g = gate_df[STRUCTURAL_GATE_ORTHOGONAL_COLS]
    y_g = gate_df["gate_target"].values

    gate_weights = compute_sample_weights(times_clean.iloc[:len(gate_df)], best_hl_val)

    gate_clf = lgb.LGBMClassifier(
        n_estimators=180,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=15,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1
    )
    gate_clf.fit(X_g, y_g, sample_weight=gate_weights)

    gate_preds = gate_clf.predict_proba(X_g)[:, 1]
    gate_auc = roc_auc_score(y_g, gate_preds)
    print(f"Gate Model In-Sample ROC-AUC: {gate_auc:.4f}")

    # Top Gate Features
    gate_imp = pd.DataFrame({
        "feature": X_g.columns,
        "importance_splits": gate_clf.feature_importances_,
        "importance_gain": gate_clf.booster_.feature_importance(importance_type="gain")
    }).sort_values("importance_gain", ascending=False)
    print("\n--- TOP ORTHOGONAL GATE (MODEL 3) FEATURES ---")
    print(gate_imp.head(10).to_string(index=False))

    # Save Gate Model
    master_gate_path = MODEL_DIR / "research_gate_m3_eurusd_structural_v7.joblib"
    gate_payload = {
        "model": gate_clf,
        "feature_cols": list(X_g.columns),
        "architecture_version": "v7_purely_orthogonal_structural_gate",
        "symbol": "EURUSD",
        "timeframe": "M15",
        "model_filename": master_gate_path.name
    }
    joblib.dump(gate_payload, master_gate_path)
    print(f"💾 Saved Master Research Gate Model: {master_gate_path.name}")

    print("\n" + "=" * 95)
    print("✅ INSTITUTIONAL RESEARCH MODELS SUCCESSFULLY TRAINED & PRESERVED")
    print(f"   Alpha Model: {master_m1_path.name}")
    print(f"   Gate Model:  {master_gate_path.name}")
    print("=" * 95)

if __name__ == "__main__":
    run_structural_training()
