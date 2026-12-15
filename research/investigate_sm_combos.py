import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import joblib
from research.train_and_prune_sm_models import compute_clean_sm_features, generate_sm_labels

df = pd.read_parquet('data/processed/eurusd_mtf_features.parquet')
df['time'] = pd.to_datetime(df['time'], utc=True)
df = compute_clean_sm_features(df)
df = generate_sm_labels(df)

sweeps = (df['is_long_sweep'] == 1) | (df['is_short_sweep'] == 1)
print(f'Total bars: {len(df)}')
print(f'Total sweeps: {sweeps.sum()} ({sweeps.mean()*100:.2f}%)')
print(f"Long sweeps: {(df['is_long_sweep'] == 1).sum()}")
print(f"Short sweeps: {(df['is_short_sweep'] == 1).sum()}")

is_sweeps = sweeps & (df.index < 70000)
oos_sweeps = sweeps & (df.index >= 70500)
print(f'IS sweeps: {is_sweeps.sum()}')
print(f'OOS sweeps: {oos_sweeps.sum()}')

print('\nSM1 Target on IS sweeps (value counts):')
print(df.loc[is_sweeps, 'sm1_target'].value_counts())
print(df.loc[is_sweeps, 'sm1_target'].value_counts(normalize=True))

print('\nSM3 Target on IS sweeps (value counts):')
print(df.loc[is_sweeps, 'sm3_target'].value_counts())
print(df.loc[is_sweeps, 'sm3_target'].value_counts(normalize=True))

# Load the trained bundle
bundle = joblib.load('research/models/EURUSD_SM_models_research.joblib')
clf_sm1 = bundle['sm1_model']
clf_sm3 = bundle['sm3_model']
sm1_cols = bundle['sm1_features']
sm3_cols = bundle['sm3_features']

# Predict probabilities on all sweeps
p_sm1 = clf_sm1.predict_proba(df[sm1_cols])
p_sm3 = clf_sm3.predict_proba(df[sm3_cols])[:, 1]

df['p_sm1_neutral'] = p_sm1[:, 0]
df['p_sm1_long'] = p_sm1[:, 1]
df['p_sm1_short'] = p_sm1[:, 2]
df['p_sm3'] = p_sm3

print('\nSummary stats of P(SM1 Long) on long sweeps:')
print(df.loc[df['is_long_sweep'] == 1, 'p_sm1_long'].describe())

print('\nSummary stats of P(SM1 Short) on short sweeps:')
print(df.loc[df['is_short_sweep'] == 1, 'p_sm1_short'].describe())

print('\nSummary stats of P(SM3) on all sweeps:')
print(df.loc[sweeps, 'p_sm3'].describe())
