import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

import numpy as np
import pandas as pd
from analysis.simulation_engine import run_forex_simulation
from analysis.research_engine import compute_research_m1_probabilities, compute_research_m3_probabilities

df = pd.read_parquet(root_dir / "data" / "historical" / "EURUSD_M15.parquet").tail(20000).copy().reset_index(drop=True)
p1 = compute_research_m1_probabilities(df, "EURUSD", "lgbm_m1_eurusd_research.joblib")
p3_l = compute_research_m3_probabilities(df, "EURUSD", "lgbm_model3_eurusd_research.joblib", p1, direction=1)
p3_s = compute_research_m3_probabilities(df, "EURUSD", "lgbm_model3_eurusd_research.joblib", p1, direction=-1)

# Check capping by modifying simulation loop locally
import analysis.simulation_engine as sim

# Let's inspect the effect on the 95 losers
df_losers = pd.read_csv("research/current_setting_losing_trades_detail.csv")
print("Total current losers:", len(df_losers))
for cap in [16.0, 18.0, 20.0, 22.0, 24.0]:
    saved = (df_losers["mfe_pips"] >= cap).sum()
    print(f"Losers with MFE >= {cap:4.1f}p: {saved:2d} ({saved/len(df_losers)*100:4.1f}%)")
