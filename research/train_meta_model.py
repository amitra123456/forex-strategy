import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, classification_report
import xgboost as xgb
from sklearn.mixture import GaussianMixture
import joblib

df = pd.read_csv('data/scalp_ml_dataset.csv')
df = df.dropna()

# --- 1. GMM Regime Filter (HMM Proxy) ---
# We train GMM on volatility (atr) and bb_width to find 2 regimes
print("--- Training GMM Regime Filter ---")
gmm_features = df[['atr', 'bb_width']]
gmm = GaussianMixture(n_components=2, random_state=42)
df['regime'] = gmm.fit_predict(gmm_features)

# Determine which regime is safer (has higher win rate naturally)
win_rate_0 = df[df['regime'] == 0]['target'].mean()
win_rate_1 = df[df['regime'] == 1]['target'].mean()
safe_regime = 0 if win_rate_0 > win_rate_1 else 1

print(f"Regime 0 Win Rate: {win_rate_0:.1%}")
print(f"Regime 1 Win Rate: {win_rate_1:.1%}")
print(f"Chosen Safe Regime: {safe_regime}")

# Filter out the bad regime
df_filtered = df[df['regime'] == safe_regime]
print(f"Trades remaining after GMM filter: {len(df_filtered)} (from {len(df)})")

# --- 2. XGBoost Meta-Model ---
print("\n--- Training XGBoost Meta-Model ---")
X = df_filtered.drop(columns=['target', 'regime'])
y = df_filtered['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

model = xgb.XGBClassifier(
    n_estimators=100, 
    max_depth=4, 
    learning_rate=0.05, 
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

# Predict probabilities
y_pred_proba = model.predict_proba(X_test)[:, 1]

# Apply a threshold (only take trades with > 65% predicted probability of success)
threshold = 0.65
y_pred_custom = (y_pred_proba >= threshold).astype(int)

# Evaluate on the trades the model ACCEPTED
accepted_indices = (y_pred_custom == 1)
if accepted_indices.sum() > 0:
    accepted_win_rate = y_test[accepted_indices].mean()
    print(f"Original Test Set Win Rate: {y_test.mean():.1%}")
    print(f"XGBoost Accepted Trades: {accepted_indices.sum()} / {len(y_test)}")
    print(f"XGBoost New Win Rate: {accepted_win_rate:.1%}")
else:
    print("XGBoost rejected all trades at this threshold.")

# Feature Importance
print("\nTop 3 Important Features:")
importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_})
importance = importance.sort_values(by='Importance', ascending=False)
for i, row in importance.head(3).iterrows():
    print(f"- {row['Feature']}: {row['Importance']:.4f}")

