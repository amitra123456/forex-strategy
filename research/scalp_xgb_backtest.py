import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import os

df = pd.read_csv('data/scalp_ml_dataset.csv').dropna()

# 1. FIX DATA LEAKAGE: Chronological Split (No random shuffling)
split_idx = int(len(df) * 0.7)
train_df = df.iloc[:split_idx]
test_df = df.iloc[split_idx:]

X_train = train_df.drop(columns=['target'])
y_train = train_df['target']

X_test = test_df.drop(columns=['target'])
y_test = test_df['target']

# 2. Train Model
model = xgb.XGBClassifier(
    n_estimators=100, 
    max_depth=4, 
    learning_rate=0.05, 
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# Save model for the research script
os.makedirs('models/research', exist_ok=True)
joblib.dump(model, 'models/research/scalper_xgb.pkl')

# 3. Evaluate on OOS (Out-Of-Sample) Test Set
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Base performance without ML filter on the test period
base_win_rate = y_test.mean()
# Assuming 3.0 pip TP and 15.0 pip SL
base_pnl = np.where(y_test == 1, 3.0, -15.0).sum()

print("=== OUT-OF-SAMPLE (OOS) BACKTEST RESULTS ===")
print(f"Test Set Size: {len(y_test)} trades")
print(f"Base Strategy Win Rate: {base_win_rate:.1%}")
print(f"Base Strategy PnL: {base_pnl:.1f} pips\n")

# Performance WITH ML Filter (Threshold 0.60)
threshold = 0.60
accepted = (y_pred_proba >= threshold)

if accepted.sum() > 0:
    filtered_y = y_test[accepted]
    filtered_win_rate = filtered_y.mean()
    filtered_pnl = np.where(filtered_y == 1, 3.0, -15.0).sum()
    
    # Calculate Max Drawdown for filtered trades
    pnl_curve = np.where(filtered_y == 1, 3.0, -15.0).cumsum()
    running_max = np.maximum.accumulate(pnl_curve)
    drawdown = running_max - pnl_curve
    max_dd = drawdown.max()
    
    print(f"--- WITH XGBOOST FILTER (Threshold {threshold}) ---")
    print(f"Trades Taken: {accepted.sum()} (skipped {len(y_test) - accepted.sum()} bad setups)")
    print(f"New Win Rate: {filtered_win_rate:.1%}")
    print(f"New Net PnL: {filtered_pnl:.1f} pips")
    print(f"Max Drawdown: {max_dd:.1f} pips")
else:
    print("No trades accepted by the model at this threshold.")
