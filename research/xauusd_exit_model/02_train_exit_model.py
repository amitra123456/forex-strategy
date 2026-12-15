"""
Phase 2: Train LightGBM Dynamic Exit Model for XAU/USD
Trained strictly on In-Sample (80%) trade trajectories.
Evaluated strictly on Out-of-Sample (20%) trade trajectories.
"""
import sys
import os
from pathlib import Path
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pandas as pd
import numpy as np
import lightgbm as lgb
import joblib
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score

PROJECT_ROOT = Path("c:/Users/amitr/OneDrive/Documents/ANT_FOREX")
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(str(PROJECT_ROOT))

print("="*80)
print("TRAINING XAU/USD DYNAMIC EXIT MODEL (LIGHTGBM)")
print("="*80)

data_path = Path("research/xauusd_exit_model/xauusd_trajectories.parquet")
df = pd.read_parquet(data_path)

FEATURE_COLS = [
    "bar_offset",
    "cur_gain_pips",
    "cur_r_multiple",
    "pct_of_tp",
    "mfe_so_far",
    "profit_bleed",
    "bleed_ratio",
    "m1_prob",
    "m1_delta",
    "m3_score",
    "m3_delta",
    "vol_ratio",
    "candle_body_ratio",
    "reversal_wick_ratio",
    "atr_current",
    "atr_ratio"
]

TARGET_COL = "is_optimal_exit"

train_df = df[df["is_in_sample"] == 1].copy()
test_df = df[df["is_in_sample"] == 0].copy()

X_train = train_df[FEATURE_COLS]
y_train = train_df[TARGET_COL]

X_test = test_df[FEATURE_COLS]
y_test = test_df[TARGET_COL]

print(f"Train samples (IS): {len(X_train):,} | Positive exit triggers: {y_train.sum():,} ({y_train.mean()*100:.1f}%)")
print(f"Test samples (OOS): {len(X_test):,} | Positive exit triggers: {y_test.sum():,} ({y_test.mean()*100:.1f}%)")

# Hyperparameters tuned for clean generalization (anti-overfitting)
params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 15,
    "max_depth": 5,
    "min_child_samples": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_estimators": 250,
    "verbose": -1
}

model = lgb.LGBMClassifier(**params)
model.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    eval_names=["Train", "OOS_Test"]
)

# Predictions
train_preds_prob = model.predict_proba(X_train)[:, 1]
test_preds_prob = model.predict_proba(X_test)[:, 1]

train_auc = roc_auc_score(y_train, train_preds_prob)
test_auc = roc_auc_score(y_test, test_preds_prob)

cutoff = 0.50
test_preds = (test_preds_prob >= cutoff).astype(int)

acc = accuracy_score(y_test, test_preds)
prec = precision_score(y_test, test_preds)
rec = recall_score(y_test, test_preds)
f1 = f1_score(y_test, test_preds)

print("\n" + "="*80)
print("OUT-OF-SAMPLE TEST PERFORMANCE")
print("="*80)
print(f"Train ROC-AUC:      {train_auc:.4f}")
print(f"OOS Test ROC-AUC:   {test_auc:.4f}")
print(f"OOS Accuracy:       {acc*100:.1f}%")
print(f"OOS Precision:      {prec*100:.1f}%")
print(f"OOS Recall:         {rec*100:.1f}%")
print(f"OOS F1-Score:       {f1:.4f}")

# Feature Importance
importance = pd.DataFrame({
    "Feature": FEATURE_COLS,
    "Importance_Gain": model.booster_.feature_importance(importance_type="gain"),
    "Importance_Split": model.booster_.feature_importance(importance_type="split")
}).sort_values("Importance_Gain", ascending=False).reset_index(drop=True)

print("\n" + "="*80)
print("FEATURE IMPORTANCE RANKING (BY TOTAL GAIN)")
print("="*80)
for idx, row in importance.iterrows():
    print(f"{idx+1:2d}. {row['Feature']:20s} | Gain: {row['Importance_Gain']:10.1f} | Splits: {int(row['Importance_Split']):4d}")

# Save Model Artifact
model_save_path = Path("models/lgbm_xauusd_exit_model.joblib")
joblib.dump({
    "model": model,
    "features": FEATURE_COLS,
    "target": TARGET_COL,
    "train_auc": train_auc,
    "oos_auc": test_auc,
    "symbol": "XAUUSD",
    "timeframe": "M15"
}, model_save_path)

print(f"\nModel successfully saved to: {model_save_path}")
