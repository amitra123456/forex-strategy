import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from research.new_100pips_system.metrics import compute_portfolio_metrics

df = pd.read_parquet("research/new_100pips_system/centurion_sync_master.parquet")
print("=" * 80)
print("PAIR BREAKDOWN IN CENTURION SYNCHRONOUS RUN")
print("=" * 80)
for sym, grp in df.groupby("symbol"):
    m = compute_portfolio_metrics(grp)
    print(f"[{sym:8s}] Trades: {m['total_trades']:4d} | WR: {m['win_rate']:5.1f}% | PF: {m['profit_factor']:4.2f} | Pips: {m['total_pips']:7.1f} | Max DD: {m['max_drawdown_pips']:5.1f}")
