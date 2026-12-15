import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np

df = pd.read_parquet("research/new_100pips_system/cap50_trades_ds12_mc2.parquet")
cum = df["pips"].cumsum()
peak = cum.cummax()
dd = peak - cum

print(f"Max DD: {dd.max():.2f} pips")
worst_dd_idx = dd.idxmax()
# find peak index before worst dd
peak_idx = cum.iloc[:worst_dd_idx].idxmax()
print(f"Drawdown Episode: From Trade {peak_idx} ({df.iloc[peak_idx]['exit_time']}) to Trade {worst_dd_idx} ({df.iloc[worst_dd_idx]['exit_time']})")
print("\nTrades during worst drawdown episode:")
sub = df.iloc[peak_idx:worst_dd_idx+1]
print(sub[["symbol", "direction", "entry_time", "exit_time", "pips", "reason"]].to_string())
