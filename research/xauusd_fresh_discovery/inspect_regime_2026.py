"""
XAUUSD Deep Regime & Multi-Session Alpha Mining (2022-2026 + 2025-2026 High-Vol Regime)
Why did Apr-Oct 2026 only have 6 trades in `base_bull_setup`?
Let's check what happened to Gold in 2025-2026 and design a regime-adaptive strategy
that delivers high trade frequency (e.g. 15-30 trades/month), >=70% Win Rate, and >=1.75 Profit Factor
across ALL periods (Full 2022-2026, OOS 2024-2026, 1-Year 2025-2026, 6-Month Apr-Oct 2026, 3-Month Jul-Oct 2026)!
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.xauusd_feature_miner import (
    build_comprehensive_xau_dataset, engineer_all_features
)
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)


def inspect_recent_6m_and_train_purged_ensemble():
    df = build_comprehensive_xau_dataset(start_year=2020)
    df = engineer_all_features(df)
    df_ui = df[df["time"] >= "2022-06-17"].copy().reset_index(drop=True)
    n = len(df_ui)

    idx_2024 = int(np.searchsorted(df_ui["time"].values, np.datetime64("2024-01-01T00:00:00")))
    idx_1y = int(np.searchsorted(df_ui["time"].values, np.datetime64("2025-10-01T00:00:00")))
    idx_6m = int(np.searchsorted(df_ui["time"].values, np.datetime64("2026-04-01T00:00:00")))
    idx_3m = int(np.searchsorted(df_ui["time"].values, np.datetime64("2026-07-01T00:00:00")))

    print("Checking EMA200 vs EMA800 in 2025-2026:")
    sub_6m = df_ui.iloc[idx_6m:]
    print("  % of bars where ema_200 >= ema_800 in Apr-Oct 2026:", (sub_6m["ema_200"] >= sub_6m["ema_800"]).mean() * 100)
    print("  Price min/max in Apr-Oct 2026:", sub_6m["close"].min(), "->", sub_6m["close"].max())
    print("  vol_rel_20 > 1.0 in hours [1,4,6,20]:", (sub_6m[sub_6m["hour_utc"].isin([1,4,6,20])]["vol_rel_20"] > 1.0).mean() * 100)

    # Aha! Let's check why vol_rel_20 or other features behaved differently in Apr-Oct 2026
    for col in ["vol_rel_20", "rsi_2", "fvg_bull_atr", "bos_bull_48", "sweep_low_20", "lower_wick_ratio"]:
        print(f"  2024 vs 2026_6m mean of {col}: {df_ui.iloc[idx_2024:idx_1y][col].mean():.3f} vs {sub_6m[col].mean():.3f}")


if __name__ == "__main__":
    inspect_recent_6m_and_train_purged_ensemble()
