import pandas as pd
import numpy as np
import lightgbm as lgb
import os

# --- Configuration ---
FEATURES_FILE = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_features.csv'
OOS_OUTPUT = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_alpha_oos.csv'

# Alpha Features (strictly separate from Gate features)
ALPHA_FEATURES = [
    'ret_1d', 'ret_5d', 'ret_20d', 'ret_60d', 'tsmom_60_volscaled',
    'dist_sma50', 'dist_sma200', 'atr14_pct', 'rv5_over_rv20',
    'usd_broad_ret_1d', 'usd_broad_ret_5d', 'eur_idio_5d'
]

# --- Core Logic ---
def purged_walk_forward(n, first_train=750, test_size=63, purge=5, embargo=5):
    """
    Purged walk-forward CV.
    purge: number of days to drop before test block (handles overlapping labels)
    embargo: number of days to wait after test block before training resumes
    """
    start = first_train
    while start + test_size <= n:
        train_idx = np.arange(0, start - purge)
        test_idx = np.arange(start, start + test_size)
        yield train_idx, test_idx
        start += test_size + embargo
        
    # Handle remainder if any
    if start < n:
        train_idx = np.arange(0, start - purge)
        test_idx = np.arange(start, n)
        yield train_idx, test_idx

def decay_weights(n, half_life=500, floor=0.2):
    age = np.arange(n)[::-1]
    return floor + (1 - floor) * 0.5 ** (age / half_life)

def uniqueness_weights(n, h=5):
    conc = np.zeros(n)
    for i in range(n):
        conc[i:min(i + h, n)] += 1
    return np.array([np.mean(1 / conc[i:min(i + h, n)]) for i in range(n)])

def combine_weights(n):
    w_d = decay_weights(n)
    w_u = uniqueness_weights(n)
    w = w_d * w_u
    return w / w.mean()

def train_alpha_oos():
    print("Loading features matrix...")
    df = pd.read_csv(FEATURES_FILE, index_col='time', parse_dates=True)
    
    # Drop rows with NaNs in required features or targets (mostly due to lags/forward returns)
    df_clean = df.dropna(subset=['alpha_label'] + ALPHA_FEATURES).copy()
    print(f"Data available for training: {len(df_clean)} rows.")
    
    X = df_clean[ALPHA_FEATURES]
    y = df_clean['alpha_label']
    
    # Map Dead-Zone labels (-1, 0, 1) -> (0, 1, 2) for LightGBM Multiclass
    ymap = y.map({-1: 0, 0: 1, 1: 2}).astype(int)
    
    oos = pd.DataFrame(index=df_clean.index, columns=["p_short", "p_flat", "p_long"], dtype=float)
    
    # Model Hyperparameters
    PARAMS = dict(
        objective="multiclass", num_class=3, num_leaves=15,
        min_data_in_leaf=50, learning_rate=0.03, feature_fraction=0.7,
        bagging_fraction=0.8, bagging_freq=1, verbose=-1, random_state=42
    )
    
    print("Starting Purged Walk-Forward Training...")
    n_splits = 0
    for tr, te in purged_walk_forward(len(X)):
        n_splits += 1
        
        # Validation block is the last 126 days of the training set (approx 6 months)
        val_idx = tr[-126:]
        fit_idx = tr[:-126]
        
        w = combine_weights(len(fit_idx))
        
        dtr = lgb.Dataset(X.iloc[fit_idx], ymap.iloc[fit_idx], weight=w)
        dva = lgb.Dataset(X.iloc[val_idx], ymap.iloc[val_idx])
        
        m = lgb.train(
            PARAMS, dtr, num_boost_round=2000, 
            valid_sets=[dva],
            callbacks=[lgb.early_stopping(stopping_rounds=100, verbose=False)]
        )
        
        # Predict purely Out-Of-Sample
        oos.iloc[te] = m.predict(X.iloc[te])
    
    print(f"Completed {n_splits} Walk-Forward splits.")
    
    # Convert predictions back to our tactical signals
    # Target threshold from the doc: 0.55
    oos['alpha_side'] = np.nan
    oos.loc[oos['p_long'] >= 0.55, 'alpha_side'] = 1
    oos.loc[oos['p_short'] >= 0.55, 'alpha_side'] = -1
    oos['alpha_confidence'] = oos[['p_short', 'p_long']].max(axis=1)
    
    print("\nOOS Alpha Signals Generated (0.55 Conviction Threshold):")
    print(oos['alpha_side'].value_counts(dropna=False))
    
    # Save the Out-Of-Sample probabilities and signals
    oos.to_csv(OOS_OUTPUT)
    print(f"\nAlpha OOS Predictions strictly saved to: {OOS_OUTPUT}")

if __name__ == "__main__":
    train_alpha_oos()
