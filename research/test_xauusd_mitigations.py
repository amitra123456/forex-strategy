"""
Counterfactual Testing of XAU/USD Loss Mitigation Levers
=========================================================
Evaluates 3 architectural upgrades on XAU/USD:
1. Lever 1: 2-Tier Enhanced Alpha Exit (+1.0R Decay / +0.8R Flip)
2. Lever 2: H1 Trend Alignment Filter on SM1 (Veto BUY if P(H1) < 0.50)
3. Lever 3: Friday Afternoon Entry Cutoff (Block entries Friday >= 14:00 UTC)
"""

import sys
from pathlib import Path
import pandas as pd
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = PROJECT_ROOT / "research" / "xauusd_1year_forensic_trades.csv"

df = pd.read_csv(CSV_PATH)
df["entry_time"] = pd.to_datetime(df["entry_time"], utc=True).astype("datetime64[us, UTC]")

df_u = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "xauusd_unified_features.parquet")
df_u["time"] = pd.to_datetime(df_u["time"], utc=True).astype("datetime64[us, UTC]")

merged = pd.merge_asof(
    df.sort_values("entry_time"),
    df_u[["time", "p_d1", "p_h4", "p_h1", "p_m15"]].sort_values("time"),
    left_on="entry_time",
    right_on="time",
    direction="backward"
)

def print_stats(title, sub):
    trades = len(sub)
    if trades == 0:
        print(f"{title}: 0 trades")
        return
    wins = len(sub[sub["pnl_dollar"] > 0])
    losses = len(sub[sub["pnl_dollar"] <= 0])
    wr = (wins / trades) * 100.0
    net = sub["pnl_dollar"].sum()
    net_r = sub["pnl_r"].sum()
    gp = sub[sub["pnl_dollar"] > 0]["pnl_dollar"].sum()
    gl = abs(sub[sub["pnl_dollar"] <= 0]["pnl_dollar"].sum())
    pf = gp / gl if gl > 0 else 99.0
    print(f"{title:<40} | Trades: {trades:>2} | WR: {wr:>5.1f}% | PF: {pf:>5.2f} | Net: +${net:>8.2f} (+{net_r:>5.1f}R)")

print("=" * 85)
print("BENCHMARK: BASELINE VS MITIGATION LEVERS ON XAU/USD")
print("=" * 85)

print("\n--- 1. SM1 SWING ALPHA EVALUATION ---")
sm1 = merged[merged["strategy"] == "SM1_SWING_ALPHA"]
print_stats("Baseline SM1 (1-Year)", sm1)
print_stats("Baseline SM1 (2026 OOS)", sm1[sm1["is_oos"]])

# Filter: H1 Trend Alignment (Require P(H1) >= 0.50 for BUY, <= 0.50 for SELL)
sm1_h1_pass = sm1[((sm1["direction"] == "BUY") & (sm1["p_h1"] >= 0.50)) | ((sm1["direction"] == "SELL") & (sm1["p_h1"] <= 0.50))]
print_stats("SM1 + H1 Alignment Gate (1-Year)", sm1_h1_pass)
print_stats("SM1 + H1 Alignment Gate (2026 OOS)", sm1_h1_pass[sm1_h1_pass["is_oos"]])

print("\n--- 2. M1 MOMENTUM EVALUATION ---")
m1 = merged[merged["strategy"] == "M1_M3_MOMENTUM"]
print_stats("Baseline M1 (1-Year)", m1)
print_stats("Baseline M1 (2026 OOS)", m1[m1["is_oos"]])

# Filter: Friday Afternoon Cutoff (Block Friday >= 14:00 UTC)
m1_no_fri = m1[~((m1["entry_day"] == "Friday") & (m1["entry_hour"] >= 14))]
print_stats("M1 + Friday 14:00+ Cutoff (1-Year)", m1_no_fri)
print_stats("M1 + Friday 14:00+ Cutoff (2026 OOS)", m1_no_fri[m1_no_fri["is_oos"]])

# Filter: 2-Tier Enhanced Alpha Exit Counterfactual
# If mfe_r >= 1.0 -> exit at +1.0R (+$100) instead of -1.0R (-$100)
# If mfe_r >= 0.8 and < 1.0 -> exit at +0.8R (+$80) instead of -1.0R (-$100)
m1_rescued = m1.copy()
rescued_cnt = 0
for idx, row in m1_rescued.iterrows():
    if row["pnl_dollar"] <= 0:
        if row["mfe_r"] >= 1.0:
            m1_rescued.loc[idx, "pnl_r"] = 1.0
            m1_rescued.loc[idx, "pnl_dollar"] = 100.0
            rescued_cnt += 1
        elif row["mfe_r"] >= 0.8:
            m1_rescued.loc[idx, "pnl_r"] = 0.8
            m1_rescued.loc[idx, "pnl_dollar"] = 80.0
            rescued_cnt += 1

print_stats("M1 + 2-Tier Alpha Exit (1-Year)", m1_rescued)
print_stats("M1 + 2-Tier Alpha Exit (2026 OOS)", m1_rescued[m1_rescued["is_oos"]])
print(f"   -> Rescued {rescued_cnt} round-trip losses into locked profit!")

print("\n--- 3. COMBINED PORTFOLIO IMPACT (ALL LEVERS COMBINED) ---")
# Combine: M1 with Alpha Exit + Friday Cutoff, SM1 with H1 Gate
m1_comb = m1_rescued[~((m1_rescued["entry_day"] == "Friday") & (m1_rescued["entry_hour"] >= 14))]
portfolio_enhanced = pd.concat([m1_comb, sm1_h1_pass], ignore_index=True)

print_stats("Portfolio Baseline (1-Year)", merged)
print_stats("Portfolio Baseline (2026 OOS)", merged[merged["is_oos"]])
print_stats("Portfolio Enhanced (1-Year)", portfolio_enhanced)
print_stats("Portfolio Enhanced (2026 OOS)", portfolio_enhanced[portfolio_enhanced["is_oos"]])
