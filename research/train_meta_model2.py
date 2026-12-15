import pandas as pd
from sklearn.model_selection import train_test_split
import xgboost as xgb

df = pd.read_csv('data/scalp_ml_dataset.csv').dropna()

print("\n--- Training XGBoost Meta-Model on FULL DATA ---")
X = df.drop(columns=['target'])
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

model = xgb.XGBClassifier(
    n_estimators=150, 
    max_depth=5, 
    learning_rate=0.03, 
    eval_metric='logloss',
    random_state=42
)
model.fit(X_train, y_train)

y_pred_proba = model.predict_proba(X_test)[:, 1]

print(f"Original Test Set Win Rate: {y_test.mean():.1%}")

for threshold in [0.55, 0.60, 0.65, 0.70]:
    accepted = (y_pred_proba >= threshold)
    if accepted.sum() > 0:
        new_wr = y_test[accepted].mean()
        print(f"Threshold {threshold:.2f} -> Accepted: {accepted.sum():>3} / {len(y_test)} | New Win Rate: {new_wr:.1%}")

print("\nFeature Importance:")
importance = pd.DataFrame({'Feature': X.columns, 'Importance': model.feature_importances_}).sort_values(by='Importance', ascending=False)
for i, row in importance.head(4).iterrows():
    print(f"- {row['Feature']}: {row['Importance']:.4f}")
