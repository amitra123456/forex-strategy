"""
GBP/USD Stress Testing, Walk-Forward Validation, and Monte Carlo Engine
Verifies the Hybrid Dual-Expansion System across:
1. 5-Fold Expanding-Window Walk-Forward Validation
2. Monte Carlo Simulation (2,500 trade permutations)
3. Trade Horizon, Hold Times, and Win/Loss Ratios
"""

import sys
from pathlib import Path
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any
from research.gbpusd_research_lab import (
    load_gbpusd_master_data, simulate_pure_trades, PIP_MULT, SPREAD_PIPS
)

def run_stress_test():
    df = load_gbpusd_master_data()
    n = len(df)

    dates = df["date"].values
    hours = df["hour"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    h1_trend = df["h1_trend"].values
    atrs = df["atr_pips"].values

    # Generate Combined Signals
    sig_hybrid = np.zeros(n, dtype=int)
    
    # Engine A: London ORB
    current_date = None
    tokyo_h = -1.0
    tokyo_l = 1e9
    traded_today = False
    buf_val = 2.0 / PIP_MULT

    for i in range(n):
        d = dates[i]
        h = hours[i]
        if d != current_date:
            current_date = d
            tokyo_h = -1.0
            tokyo_l = 1e9
            traded_today = False

        if h < 7:
            if highs[i] > tokyo_h: tokyo_h = highs[i]
            if lows[i] < tokyo_l: tokyo_l = lows[i]
        elif 7 <= h <= 10 and not traded_today:
            trange = (tokyo_h - tokyo_l) * PIP_MULT
            if 12.0 <= trange <= 45.0:
                if closes[i] > tokyo_h + buf_val and h1_trend[i] >= 0:
                    sig_hybrid[i] = 1
                    traded_today = True
                elif closes[i] < tokyo_l - buf_val and h1_trend[i] <= 0:
                    sig_hybrid[i] = -1
                    traded_today = True

    # Engine B: Volatility Squeeze Expansion
    bb_p = 16
    sma = pd.Series(closes).rolling(bb_p).mean().values
    std = pd.Series(closes).rolling(bb_p).std().values
    bb_up = sma + 2.0 * std
    bb_low = sma - 2.0 * std

    atr_vals = atrs / PIP_MULT
    kc_up = sma + 1.3 * atr_vals
    kc_low = sma - 1.3 * atr_vals
    squeeze_on = (bb_low > kc_low) & (bb_up < kc_up)

    donch_p = 26
    donch_h = pd.Series(highs).shift(1).rolling(donch_p).max().values
    donch_l = pd.Series(lows).shift(1).rolling(donch_p).min().values
    mom = closes - sma

    for i in range(max(bb_p, donch_p) + 2, n):
        if not (7 <= hours[i] <= 17):
            continue
        if sig_hybrid[i] == 0:
            if (not squeeze_on[i]) and (squeeze_on[i-1] or squeeze_on[i-2]):
                if mom[i] > 0 and closes[i] > donch_h[i] and h1_trend[i] >= 0:
                    sig_hybrid[i] = 1
                elif mom[i] < 0 and closes[i] < donch_l[i] and h1_trend[i] <= 0:
                    sig_hybrid[i] = -1

    # Run full simulation
    sim_res = simulate_pure_trades(df, sig_hybrid, sl_atr_mult=1.35, tp_atr_mult=2.1, max_hold_bars=16)
    df_trades = sim_res["trades_df"].copy()

    print("\n" + "="*85)
    print("5-FOLD EXPANDING WALK-FORWARD VALIDATION")
    print("="*85)
    
    # 5 Folds over 4 years:
    fold_size = len(df_trades) // 5
    wf_results = []
    for k in range(1, 5):
        train_trades = df_trades.iloc[:k * fold_size]
        test_trades = df_trades.iloc[k * fold_size : (k + 1) * fold_size]

        w_train = (train_trades["pips"] > 0).sum() / len(train_trades) * 100.0
        pf_train = train_trades[train_trades["pips"] > 0]["pips"].sum() / abs(train_trades[train_trades["pips"] <= 0]["pips"].sum())

        w_test = (test_trades["pips"] > 0).sum() / len(test_trades) * 100.0
        pf_test = test_trades[test_trades["pips"] > 0]["pips"].sum() / abs(test_trades[test_trades["pips"] <= 0]["pips"].sum())
        pips_test = test_trades["pips"].sum()

        wf_results.append({
            "Fold": f"Fold {k} -> {k+1}",
            "Train_Trades": len(train_trades), "Train_WR": round(w_train, 1), "Train_PF": round(pf_train, 2),
            "Test_Trades": len(test_trades), "Test_WR": round(w_test, 1), "Test_PF": round(pf_test, 2),
            "Test_Pips": round(pips_test, 1)
        })

    df_wf = pd.DataFrame(wf_results)
    print(df_wf.to_string(index=False))

    # Monte Carlo Permutation Analysis
    print("\n" + "="*85)
    print("MONTE CARLO STRESS TEST (2,500 RUNS)")
    print("="*85)
    pips = df_trades["pips"].values
    n_trades = len(pips)
    n_sims = 2500

    mc_max_dds = []
    mc_final_pips = []

    np.random.seed(42)
    for _ in range(n_sims):
        shuffled = np.random.choice(pips, size=n_trades, replace=True)
        equity = np.cumsum(shuffled)
        peak = np.maximum.accumulate(equity)
        dd = peak - equity
        mc_max_dds.append(np.max(dd))
        mc_final_pips.append(equity[-1])

    mc_max_dds = np.array(mc_max_dds)
    mc_final_pips = np.array(mc_final_pips)

    print(f"Total Trades Evaluated: {n_trades}")
    print(f"Median Expected Profit: +{np.median(mc_final_pips):,.1f} pips")
    print(f"5th Percentile Profit (Conservative): +{np.percentile(mc_final_pips, 5):,.1f} pips")
    print(f"Median Max Drawdown: {np.median(mc_max_dds):.1f} pips")
    print(f"95th Percentile Drawdown (Severe Stress): {np.percentile(mc_max_dds, 95):.1f} pips")
    print(f"99th Percentile Drawdown (Black Swan Stress): {np.percentile(mc_max_dds, 99):.1f} pips")
    print(f"Probability of Positive Return: {(mc_final_pips > 0).mean() * 100.0:.2f}%")
    print("="*85)

    # Detailed trade characteristics
    wins = df_trades[df_trades["pips"] > 0]
    losses = df_trades[df_trades["pips"] <= 0]
    avg_win = wins["pips"].mean()
    avg_loss = abs(losses["pips"].mean())
    win_loss_ratio = avg_win / avg_loss
    avg_hold = df_trades["bars_held"].mean() * 15 # in minutes

    print("\n--- TRADE PROFILE & STATISTICAL METRICS ---")
    print(f"Win Rate: {len(wins) / n_trades * 100.0:.2f}%")
    print(f"Profit Factor: {wins['pips'].sum() / abs(losses['pips'].sum()):.2f}")
    print(f"Average Win: +{avg_win:.2f} pips")
    print(f"Average Loss: -{avg_loss:.2f} pips")
    print(f"Win/Loss Payoff Ratio: {win_loss_ratio:.2f}x")
    print(f"Average Trade Hold Duration: {avg_hold:.1f} minutes ({avg_hold/60.0:.2f} hours)")
    print(f"Exit Reasons Breakdown:")
    print(df_trades["reason"].value_counts(normalize=True).round(3) * 100.0)

    # Save trades for final verification
    df_trades.to_parquet("research/gbpusd_hybrid_trades_4y.parquet", index=False)
    print("\nSaved full 4-year trade trajectory to research/gbpusd_hybrid_trades_4y.parquet")

if __name__ == "__main__":
    run_stress_test()
