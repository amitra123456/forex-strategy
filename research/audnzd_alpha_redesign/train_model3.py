"""
Orthogonal Model 3 Confluence & Attainability Gate Trainer for AUD/NZD (ANT_FOREX Research)
Trained strictly on trades approved by Model 1 using realistic AUD/NZD targets,
filtering out low-probability false breakouts and chop using cross-asset confluence.
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Ensure UTF-8 console output
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from research.audnzd_alpha_redesign.features import load_audnzd_m15, build_audnzd_features
from research.audnzd_alpha_redesign.model_trainer import compute_sample_weights

MODEL_DIR = PROJECT_ROOT / "models"


def train_audnzd_model3(
    m1_payload_path: Optional[Path] = None,
    tp_atr_mult: float = 1.8,
    sl_atr_mult: float = 1.8,
    max_hold_bars: int = 12,
    long_thresh: float = 0.53,
    short_thresh: float = 0.47
) -> Dict[str, Any]:
    print("=" * 80)
    print("🌐 TRAINING ORTHOGONAL MODEL 3 CONFLUENCE GATE FOR AUD/NZD (M15)")
    print("=" * 80)

    # 1. Load Model 1
    if m1_payload_path is None:
        m1_payload_path = MODEL_DIR / "lgbm_audnzd.joblib"
    if not m1_payload_path.exists():
        raise FileNotFoundError(f"Model 1 not found: {m1_payload_path}")

    m1_payload = joblib.load(m1_payload_path)
    m1_model = m1_payload["model"]
    m1_features = m1_payload["feature_cols"]
    print(f"Loaded Model 1 ({len(m1_features)} features) from: {m1_payload_path.name}")

    # 2. Build Features
    df_raw = load_audnzd_m15()
    df_feat, all_cols = build_audnzd_features(df_raw)
    n = len(df_feat)
    print(f"Engineered features for {n:,} bars.")

    # 3. Compute Model 1 Probabilities
    m1_avail_cols = [c for c in m1_features if c in df_feat.columns]
    m1_probs = m1_model.predict_proba(df_feat[m1_avail_cols])[:, 1]

    close = df_feat["close"].values
    high = df_feat["high"].values
    low = df_feat["low"].values
    open_p = df_feat["open"].values

    prev_c = np.roll(close, 1)
    prev_c[0] = open_p[0]
    tr = np.maximum(high - low, np.maximum(np.abs(high - prev_c), np.abs(low - prev_c)))
    atr = pd.Series(tr).ewm(span=14, adjust=False).mean().values

    # 4. Extract Candidate Trades Approved by Model 1
    approved_indices = []
    trade_labels = []
    trade_dirs = []

    for i in range(50, n - max_hold_bars - 2):
        p = m1_probs[i]
        direction = 1 if p >= long_thresh else (-1 if p <= short_thresh else 0)
        if direction == 0:
            continue

        c_atr = max(atr[i], 0.0004)
        ep = close[i]
        tp_dist = tp_atr_mult * c_atr
        sl_dist = sl_atr_mult * c_atr

        tp_p = ep + tp_dist if direction == 1 else ep - tp_dist
        sl_p = ep - sl_dist if direction == 1 else ep + sl_dist

        win = 0
        for h in range(1, max_hold_bars + 1):
            bh, bl = high[i + h], low[i + h]
            if direction == 1:
                if bl <= sl_p:
                    win = 0
                    break
                elif bh >= tp_p:
                    win = 1
                    break
            else:
                if bh >= sl_p:
                    win = 0
                    break
                elif bl <= tp_p:
                    win = 1
                    break

        approved_indices.append(i)
        trade_labels.append(win)
        trade_dirs.append(direction)

    approved_indices = np.array(approved_indices)
    trade_labels = np.array(trade_labels)
    trade_dirs = np.array(trade_dirs)

    base_wr = np.mean(trade_labels) * 100.0 if len(trade_labels) > 0 else 50.0
    print(f"Extracted {len(trade_labels):,} trades approved by Model 1. Baseline Attainment WR: {base_wr:.2f}%")

    # 5. Build Orthogonal Model 3 Features
    m3_cols_candidate = [
        "tri_diff_1", "tri_diff_3", "tri_diff_6", "tri_diff_12", "tri_accel",
        "tri_cross_divergence", "aud_nzd_concordance",
        "squeeze_ratio", "is_squeeze", "dist_ema20_atr",
        "is_pacific", "is_sydney_open", "is_london",
        "dist_pac_high_atr", "dist_pac_low_atr", "pac_sweep_long", "pac_sweep_short",
        "h1_trend_slope", "h1_dist_ema20_atr", "h1_dist_ema50_atr",
        "h1_structure_state", "h1_headroom_long", "h1_headroom_short"
    ]
    m3_feat_cols = [c for c in m3_cols_candidate if c in df_feat.columns]

    X_m3 = df_feat.iloc[approved_indices][m3_feat_cols].copy()
    X_m3["trade_direction"] = trade_dirs
    X_m3["m1_prob"] = m1_probs[approved_indices]

    # Interaction terms: directional tailwind
    if "h1_trend_slope" in X_m3.columns:
        X_m3["h1_slope_tailwind"] = X_m3["trade_direction"] * X_m3["h1_trend_slope"]
    if "tri_accel" in X_m3.columns:
        X_m3["tri_accel_tailwind"] = X_m3["trade_direction"] * X_m3["tri_accel"]

    final_m3_cols = list(X_m3.columns)
    print(f"Model 3 Orthogonal Feature Count: {len(final_m3_cols)}")

    # 6. Train LightGBM Confluence Gate
    dates = df_feat["time"].iloc[approved_indices]
    weights = compute_sample_weights(dates, half_life_days=365.0)

    clf_m3 = lgb.LGBMClassifier(
        n_estimators=220,
        learning_rate=0.03,
        max_depth=4,
        num_leaves=16,
        min_child_samples=40,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_alpha=0.5,
        reg_lambda=3.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1
    )
    clf_m3.fit(X_m3, trade_labels, sample_weight=weights)

    # 7. Evaluate Gating Impact
    m3_probs = clf_m3.predict_proba(X_m3)[:, 1]
    for th in [0.40, 0.45, 0.50, 0.55]:
        mask_th = m3_probs >= th
        cnt = np.sum(mask_th)
        wr = np.mean(trade_labels[mask_th]) * 100.0 if cnt > 0 else 0.0
        print(f"  Gate Threshold >= {th:.2f}: {cnt:,} trades passed ({cnt/len(trade_labels)*100.0:.1f}%), Attainment Win Rate: {wr:.2f}% (vs base {base_wr:.2f}%)")

    payload_m3 = {
        "model": clf_m3,
        "feature_cols": final_m3_cols,
        "symbol": "AUDNZD",
        "timeframe": "M15",
        "half_life": 365,
        "baseline_wr": float(base_wr),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat()
    }

    out_p1 = MODEL_DIR / "lgbm_model3_audnzd_m15.joblib"
    out_p2 = MODEL_DIR / "lgbm_model3_audnzd_m15_365d.joblib"
    joblib.dump(payload_m3, out_p1)
    joblib.dump(payload_m3, out_p2)
    print(f"✅ Saved Model 3 to: {out_p1.name} and {out_p2.name}")

    return payload_m3


if __name__ == "__main__":
    train_audnzd_model3()
