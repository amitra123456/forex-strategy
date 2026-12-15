"""
Diagnose Pair Signal Frequency & Balance
Analyzes why USD majors generate so few trades compared to cross pairs,
and calibrates each pair so that ALL pairs contribute actively and equitably to daily profits.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.new_100pips_system.data_harness import load_pair_data, PIP_MULTIPLIERS, REALISTIC_SPREADS
from research.new_100pips_system.atr_adaptive_engine import engineer_features, generate_triple_barrier_labels

PAIRS_7 = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "AUDJPY", "GBPJPY"]

def diagnose():
    print("=" * 90)
    print("DIAGNOSING SIGNAL DYNAMICS ACROSS ALL 7 LIQUID PAIRS")
    print("=" * 90)

    for sym in PAIRS_7:
        df = load_pair_data(sym, "M15")
        pip_m = PIP_MULTIPLIERS[sym]
        atr_pips = (df["atr_pips"]).mean()
        
        # Test 1.5x ATR TP vs 1.0x ATR SL
        sl_p = round(atr_pips * 1.0, 1)
        tp_p = round(atr_pips * 1.8, 1)
        
        y_l, y_s = generate_triple_barrier_labels(df, sym, tp_pips=tp_p, sl_pips=sl_p, max_hold_bars=16)
        
        pos_long_rate = np.mean(y_l) * 100
        pos_short_rate = np.mean(y_s) * 100
        
        X_df = engineer_features(df, sym)
        split_idx = int(len(df) * 0.70)
        
        clf_l = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=4, verbose=-1, random_state=42)
        clf_l.fit(X_df.iloc[:split_idx].values, y_l[:split_idx])
        p_l_oos = clf_l.predict_proba(X_df.iloc[split_idx:].values)[:, 1]
        
        print(f"[{sym:8s}] M15 ATR: {atr_pips:4.1f}p | Target TP/SL: {tp_p:4.1f}p / {sl_p:3.1f}p | Pos Rate: {pos_long_rate:4.1f}% | OOS Probs -> Median: {np.median(p_l_oos):.3f}, 90th%: {np.percentile(p_l_oos, 90):.3f}, Max: {np.max(p_l_oos):.3f}")

if __name__ == "__main__":
    diagnose()
