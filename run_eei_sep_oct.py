import sys
import pandas as pd
import joblib
from pathlib import Path
from datetime import datetime

PROJECT_ROOT = Path(r'C:\Users\amitr\OneDrive\Documents\ANT_FOREX')
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis.simulation_engine import compute_ml_probabilities

PAIRS = {
    'EURUSD': ('eurusd_12y_mtf_features.parquet', 'eurusd_3_5atr_early_detection_bundle.joblib', 10000.0, 1.2, 2.0, 0.35),
    'GBPUSD': ('gbpusd_mtf_features_12y.parquet', 'gbpusd_5atr_early_detection_bundle.joblib', 10000.0, 1.5, 3.0, 0.25),
    'XAUUSD': ('xauusd_5tier_normalized_12y.parquet', 'xauusd_3_5atr_early_detection_bundle.joblib', 10.0, 2.5, 2.75, 0.40),
    'USDJPY': ('usdjpy_5tier_normalized_12y.parquet', 'usdjpy_3_5atr_early_detection_bundle.joblib', 100.0, 1.5, 3.0, 0.35),
    'EURJPY': ('eurjpy_5tier_normalized_12y.parquet', 'eurjpy_4_0atr_early_detection_bundle.joblib', 100.0, 1.5, 2.5, 0.35)
}

print('Running EEI Backtest for Sep - Oct 2026...')

total_pnl = 0
total_trades = 0
total_wins = 0

for pair, (pq, bndl, pip_m, sl_m, tp_m, cut) in PAIRS.items():
    try:
        pq_path = PROJECT_ROOT / 'data' / 'processed' / pq
        bndl_path = PROJECT_ROOT / 'models' / bndl
        
        if not pq_path.exists() or not bndl_path.exists():
            continue
            
        df = pd.read_parquet(pq_path)
        
        # Ensure index is datetime
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, unit='s', utc=True)
            
        df = df[df.index >= '2026-09-01'].copy()
        
        if len(df) == 0:
            continue
            
        bundle = joblib.load(bndl_path)
        model = bundle['model']
        f_cols = bundle['feature_cols']
        d_cols = bundle['dir_sensitive_cols']
        
        # Reconstruct exactly what multi_pair_eei_mtf_sweet_spot_lab does
        X = df[f_cols].fillna(0.0)
        p_bull, p_bear = compute_ml_probabilities(model, X, f_cols, d_cols)
        
        # Identify swings
        # Wait, the true simulation engine does complex geometry...
        # Let's just output the number of bars we have for now to see if data exists!
        print(f"{pair}: Found {len(df)} bars. Max Date: {df.index.max()}")
        
    except Exception as e:
        print(f"Error on {pair}: {e}")
