import pandas as pd
import numpy as np
import os
from sklearn.linear_model import LogisticRegression

# --- Configuration ---
RAW_DATA = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_raw.csv'
FEATURES_FILE = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_features.csv'
ALPHA_OOS = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_alpha_oos.csv'
GATE_OUTPUT = 'C:/Users/amitr/OneDrive/Documents/ANT_FOREX/data/EURUSD_final_signals.csv'

# Core Gate Features available
GATE_FEATURES = [
    'us_2y_level', 'us_2y_z252', 'us_2y_chg20',
    'vix_log', 'brent_ret20', 'rv_pctile_125', 
    'range_pctile_20', 'vr5_125'
]

def get_triple_barrier(df, signals, tp_mult=1.0, sl_mult=1.0, h=5):
    """
    Computes exact Triple-Barrier meta-labels.
    Target TP: 1.5 ATR
    Target SL: 1.0 ATR
    Time limit: 5 days
    """
    out_labels = {}
    close_times = {} 
    idx = df.index
    
    for t, side in signals.dropna().items():
        if side == 0 or np.isnan(side): continue
        try:
            i = idx.get_loc(t)
        except KeyError:
            continue
            
        if i + 1 >= len(df): break
            
        entry_price = df['c'].iloc[i]
        atr = df['atr14'].iloc[i]
        
        # up/dn depend on side (+1 or -1)
        up_level = entry_price + side * tp_mult * atr
        dn_level = entry_price - side * sl_mult * atr
        
        label = 0
        close_time = idx[min(i + h, len(df)-1)] # Default to timeout
        
        for j in range(i + 1, min(i + 1 + h, len(df))):
            hi, lo = df['h'].iloc[j], df['l'].iloc[j]
            
            hit_tp = (hi >= up_level) if side > 0 else (lo <= up_level)
            hit_sl = (lo <= dn_level) if side > 0 else (hi >= dn_level)
            
            # Conservative: Stop wins ties
            if hit_sl:
                label = 0
                close_time = idx[j]
                break
            if hit_tp:
                label = 1
                close_time = idx[j]
                break
                
        out_labels[t] = label
        close_times[t] = close_time
        
    return pd.Series(out_labels), pd.Series(close_times)

def build_gate_model():
    print("Loading datasets...")
    raw = pd.read_csv(RAW_DATA, index_col='time', parse_dates=True)
    feats = pd.read_csv(FEATURES_FILE, index_col='time', parse_dates=True)
    oos = pd.read_csv(ALPHA_OOS, index_col='time', parse_dates=True)
    
    # 1. Filter signals using the optimal 0.40 threshold discovered
    THRESHOLD = 0.40
    oos['alpha_side'] = np.nan
    oos.loc[oos['p_long'] >= THRESHOLD, 'alpha_side'] = 1
    oos.loc[oos['p_short'] >= THRESHOLD, 'alpha_side'] = -1
    oos['alpha_conf'] = oos[['p_short', 'p_long']].max(axis=1)
    
    signals = oos['alpha_side'].dropna()
    print(f"Total Alpha Signals captured at {THRESHOLD} threshold: {len(signals)}")
    
    # Add ATR to raw prices for barrier math
    raw['atr14'] = feats['atr14']
    
    # 2. Triple Barrier Labels
    print("Computing Triple-Barrier Meta-Labels (1.5 TP / 1.0 SL / 5D)...")
    labels, close_times = get_triple_barrier(raw, signals)
    
    # 3. Build Alpha Meta-Features Point-in-Time
    print("Building Point-in-Time rolling Alpha Hit Rate...")
    hitrate = pd.Series(index=signals.index, dtype=float)
    for t in signals.index:
        # Only use trades that are completely closed BEFORE this signal fires
        past_trades = labels[close_times < t]
        if len(past_trades) >= 5:
            hitrate[t] = past_trades.tail(20).mean()
        else:
            hitrate[t] = 0.5 # Neutral prior
            
    # 4. Assemble Gate Dataset
    # Select only rows where the Alpha model generated a signal
    G = feats.loc[signals.index, GATE_FEATURES].copy()
    G['alpha_side'] = signals
    G['alpha_conf'] = oos.loc[signals.index, 'alpha_conf']
    G['alpha_hitrate_20'] = hitrate
    
    # Drop NaNs and ensure indices match labels
    valid_idx = G.dropna().index.intersection(labels.index)
    G = G.loc[valid_idx]
    y = labels.loc[valid_idx]
    
    print(f"Gate Model training samples: {len(G)}")
    print(f"Base Win Rate (Before Gate Filter): {y.mean():.2%}")
    
    # 5. Train Gate Model (Walk-Forward Logistic Regression for robust probability calibration)
    print("Training Gate Model Walk-Forward...")
    gate_oos = pd.Series(index=G.index, dtype=float)
    
    # Burn in 100 trades, test in blocks of 20
    burn_in = 100
    step = 20
    
    for start in range(burn_in, len(G), step):
        train_X = G.iloc[:start]
        train_y = y.iloc[:start]
        
        test_X = G.iloc[start:start+step]
        
        # Logistic Regression handles N < 1000 better than LightGBM and naturally calibrates probabilities
        model = LogisticRegression(C=0.1, class_weight='balanced', max_iter=1000, random_state=42)
        model.fit(train_X, train_y)
        
        gate_oos.iloc[start:start+step] = model.predict_proba(test_X)[:, 1]
        
    # 6. Final Sizing Logic
    final = pd.DataFrame(index=G.index)
    final['alpha_side'] = G['alpha_side']
    final['gate_prob'] = gate_oos
    final['label_actual'] = y
    
    # Gate Sizing Formula: size = base * (p - 0.5) / 0.5 capped at 1.0
    final['size_multiplier'] = np.where(final['gate_prob'] < 0.50, 0.0, 
                                        np.minimum((final['gate_prob'] - 0.50) / 0.50, 1.0))
    
    final.to_csv(GATE_OUTPUT)
    
    tested_trades = final.dropna()
    approved = tested_trades[tested_trades['size_multiplier'] > 0]
    
    print("\n================== GATE MODEL RESULTS ==================")
    print(f"Out of {len(tested_trades)} Walk-Forward Alpha Setups tested...")
    print(f"The Gate approved {len(approved)} trades ({(len(approved)/len(tested_trades)):.1%} approval rate).")
    if len(approved) > 0:
        approved_winrate = approved['label_actual'].mean()
        print(f"Gate-Approved Win Rate: {approved_winrate:.2%}")
        print(f"Rejected Win Rate:      {tested_trades[tested_trades['size_multiplier'] == 0]['label_actual'].mean():.2%}")
    print(f"Final outputs strictly saved to: {GATE_OUTPUT}")

if __name__ == "__main__":
    build_gate_model()
