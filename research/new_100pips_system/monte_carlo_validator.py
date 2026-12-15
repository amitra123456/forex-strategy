"""
Monte Carlo Permutation and Stress-Testing Validator for CFM-100
Evaluates sequence risk, drawdown distribution, and statistical robustness across 2,500 random iterations.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_monte_carlo(trades_path: str = "research/new_100pips_system/cfm100_trades_master.parquet", n_sims: int = 2500):
    p = Path(trades_path)
    if not p.exists():
        print(f"File {trades_path} not found.")
        return

    df = pd.read_parquet(p)
    print("=" * 80)
    print(f"MONTE CARLO STRESS TEST: {len(df)} Trades | {n_sims} Permutations")
    print("=" * 80)

    pips = df["pips"].values
    n = len(pips)
    
    max_dds = []
    consec_losses = []
    
    # 1. Historical Sequence Metrics
    cum = np.cumsum(pips)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    actual_max_dd = np.max(dd) if len(dd) > 0 else 0.0
    
    # Calculate consecutive losses in actual sequence
    curr_l = 0
    max_l = 0
    for p_val in pips:
        if p_val < 0:
            curr_l += 1
            if curr_l > max_l:
                max_l = curr_l
        else:
            curr_l = 0
    actual_consec_l = max_l
    
    # 2. Permutation Simulation
    rng = np.random.default_rng(42)
    for _ in range(n_sims):
        shuffled = rng.permutation(pips)
        shuff_cum = np.cumsum(shuffled)
        shuff_peak = np.maximum.accumulate(shuff_cum)
        shuff_dd = shuff_peak - shuff_cum
        max_dds.append(np.max(shuff_dd))
        
        # Max consecutive loss
        sim_curr_l = 0
        sim_max_l = 0
        for val in shuffled:
            if val < 0:
                sim_curr_l += 1
                if sim_curr_l > sim_max_l:
                    sim_max_l = sim_curr_l
            else:
                sim_curr_l = 0
        consec_losses.append(sim_max_l)
        
    max_dds = np.array(max_dds)
    consec_losses = np.array(consec_losses)
    
    dd_50 = np.percentile(max_dds, 50)
    dd_90 = np.percentile(max_dds, 90)
    dd_95 = np.percentile(max_dds, 95)
    dd_99 = np.percentile(max_dds, 99)
    p_exceed_50p = np.mean(max_dds > 50.0) * 100.0
    
    # Daily aggregation for Sharpe & distribution
    df["date"] = pd.to_datetime(df["exit_time"]).dt.date
    daily = df.groupby("date")["pips"].sum()
    mean_daily = daily.mean()
    std_daily = daily.std()
    sharpe_daily = (mean_daily / (std_daily + 1e-9)) * np.sqrt(252)
    
    # Downside std for Sortino
    neg_daily = daily[daily < 0]
    downside_std = np.sqrt(np.mean(neg_daily**2)) if len(neg_daily) > 0 else 1e-9
    sortino = (mean_daily / downside_std) * np.sqrt(252)
    
    print(f"\n[ACTUAL HISTORICAL SEQUENCE]")
    print(f"Total Net Pips:               +{np.sum(pips):,.1f} pips")
    print(f"Actual Max Drawdown:           {actual_max_dd:.1f} pips")
    print(f"Actual Max Consecutive Losses: {actual_consec_l}")
    print(f"Daily Mean Pips:              +{mean_daily:.2f} pips/day")
    print(f"Daily Win Rate:                {(daily > 0).mean() * 100:.1f}%")
    print(f"Annualized Sharpe Ratio:       {sharpe_daily:.2f}")
    print(f"Annualized Sortino Ratio:      {sortino:.2f}")
    
    print(f"\n[MONTE CARLO RESHUFFLING (2,500 RUNS)]")
    print(f"Median Expected Max DD (50th%): {dd_50:.1f} pips")
    print(f"90th Percentile Max DD:        {dd_90:.1f} pips")
    print(f"95th Percentile Max DD:        {dd_95:.1f} pips")
    print(f"99th Percentile Max DD:        {dd_99:.1f} pips")
    print(f"Probability of DD > 50.0 pips: {p_exceed_50p:.2f}%")
    print(f"Avg Max Consecutive Loss:      {consec_losses.mean():.1f} trades")
    print(f"99th% Max Consecutive Loss:    {np.percentile(consec_losses, 99):.0f} trades")
    print("=" * 80)

if __name__ == "__main__":
    run_monte_carlo()
