"""
XAUUSD Reverse-Engineering Winners vs Losers (2022-2026 & 2026 Modern Regime)
Instead of guessing indicators, let's:
1. Examine EVERY bar across 2022-2026 and 2025-2026 and ask:
   What are the exact mathematical properties of bars that cleanly hit TP BEFORE SL?
2. What happens when we use `enable_rolling_alpha_exit=True` (the 5-minute/1-bar Rolling Alpha Conviction Exit explicitly required by GEMINI.md)?
   Wait: look at GEMINI.md:
   "All positions trade strictly with their calibrated Dynamic ATR Stop-Loss, Take-Profit targets, and 5-minute Rolling Alpha Conviction exits."
"""

import sys
import numpy as np
import pandas as pd
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.discover_ui_xauusd import load_exact_ui_xauusd
from research.xauusd_fresh_discovery.run_xau_walkforward_ml import build_directional_conditioned_features
from analysis.simulation_engine import run_forex_simulation


def test_rolling_conviction_and_feature_correlations():
    df = load_exact_ui_xauusd()
    feat_df, feat_cols = build_directional_conditioned_features(df)
    n = len(df)

    idx_2025 = int(np.searchsorted(df["time"].values, np.datetime64("2025-01-01T00:00:00")))
    idx_6m = int(np.searchsorted(df["time"].values, np.datetime64("2026-04-01T00:00:00")))

    # 1. First, let's compute the forward return over 1, 2, 4, 8, 12 bars (in ATR units)
    # and find which features have the STRONGEST consistent correlation in BOTH 2022-2024 AND 2025-2026!
    c = df["close"].values
    o = df["open"].values
    h = df["high"].values
    l = df["low"].values
    atr = np.maximum(df["atr14"].values, 0.5)

    for horizon in [1, 2, 4, 8, 12]:
        fwd = np.zeros(n)
        # Entry at i = t + 1 open, exit at i + horizon - 1 close
        fwd[:n-horizon-1] = (c[horizon:n-1] - o[1:n-horizon]) / atr[:n-horizon-1]
        feat_df[f"fwd_{horizon}"] = fwd

    tr_df = feat_df.iloc[500:idx_2025]
    te_df = feat_df.iloc[idx_2025:n-20]
    m6_df = feat_df.iloc[idx_6m:n-20]

    print("--- Feature Correlations with Forward Return (Consistent Sign in 2022-2024, 2025-2026, AND Apr-Oct 2026) ---")
    consistent_feats = []
    for col in feat_cols:
        c_tr_4 = tr_df[col].corr(tr_df["fwd_4"])
        c_te_4 = te_df[col].corr(te_df["fwd_4"])
        c_6m_4 = m6_df[col].corr(m6_df["fwd_4"])

        c_tr_12 = tr_df[col].corr(tr_df["fwd_12"])
        c_te_12 = te_df[col].corr(te_df["fwd_12"])
        c_6m_12 = m6_df[col].corr(m6_df["fwd_12"])

        if np.sign(c_tr_4) == np.sign(c_te_4) == np.sign(c_6m_4) and abs(c_tr_4) > 0.008 and abs(c_6m_4) > 0.008:
            consistent_feats.append((col, "H=4 (1h)", c_tr_4, c_te_4, c_6m_4))
        if np.sign(c_tr_12) == np.sign(c_te_12) == np.sign(c_6m_12) and abs(c_tr_12) > 0.008 and abs(c_6m_12) > 0.008:
            consistent_feats.append((col, "H=12 (3h)", c_tr_12, c_te_12, c_6m_12))

    consistent_feats.sort(key=lambda x: abs(x[2]) + abs(x[3]) + abs(x[4]), reverse=True)
    for cf in consistent_feats[:30]:
        print(f"  {cf[0]:26s} | {cf[1]:9s} | Corr(22-24): {cf[2]:+.4f} | Corr(25-26): {cf[3]:+.4f} | Corr(6M_26): {cf[4]:+.4f}")


if __name__ == "__main__":
    test_rolling_conviction_and_feature_correlations()
