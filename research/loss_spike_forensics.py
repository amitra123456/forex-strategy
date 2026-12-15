import sys
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.eurjpy_pipeline import (
    build_eurjpy_dataset,
    extract_eurjpy_features,
    train_m1_model,
    train_m3_gate_model,
    simulate_m1_m3,
    IS_SPLIT_DATE
)

def run_loss_spike_forensics():
    df = build_eurjpy_dataset()
    df, feat_cols = extract_eurjpy_features(df)
    m1_model, p_m1 = train_m1_model(df, feat_cols)
    m3_model, m3_feat_cols, p_m3_bull, p_m3_bear = train_m3_gate_model(df, p_m1)

    cfg = {
        "M1_BULL_THR": 0.60,
        "M1_BEAR_THR": 0.40,
        "M3_THR": 0.50,
        "SL_ATR_MULT": 1.8,
        "TP_ATR_MULT": 2.5,
        "MAX_HOLD_BARS": 16,
        "SPREAD_PIPS": 1.2
    }
    veto_hours = [1, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13]

    full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, hour_veto_list=veto_hours)
    tdf = full_res["trades_df"].copy()
    tdf["entry_time"] = pd.to_datetime(tdf["entry_time"])
    tdf["dow"] = tdf["entry_time"].dt.day_name()
    tdf["month_year"] = tdf["entry_time"].dt.to_period("M")
    
    # 1. Day of Week Breakdown
    print("--- 1. DAY OF WEEK FORENSICS ---")
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    for d in days:
        sub = tdf[tdf["dow"] == d]
        if len(sub) == 0: continue
        wr = (sub["win"]).mean() * 100
        net = sub["net_pips"].sum()
        gw = sub[sub["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub[sub["net_pips"] < 0]["net_pips"].sum())
        pf = gw / (gl + 1e-9)
        print(f"{d:9s}: Trades={len(sub):4d} | WR={wr:5.1f}% | Net={net:+8.1f}p | PF={pf:5.2f}")

    # 2. Monthly Performance Across Full 4 Years (Find any losing months)
    print("\n--- 2. MONTHLY PERFORMANCE & DRAWDOWN FORENSICS ---")
    m_groups = tdf.groupby("month_year")
    losing_months = []
    for m, sub in m_groups:
        wr = (sub["win"]).mean() * 100
        net = sub["net_pips"].sum()
        gw = sub[sub["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub[sub["net_pips"] < 0]["net_pips"].sum())
        pf = gw / (gl + 1e-9)
        status = "LOSS SPIKE" if net < -50 else ("NEGATIVE" if net < 0 else "PROFITABLE")
        if net < 0:
            losing_months.append((str(m), len(sub), wr, net, pf))
        print(f"{str(m)}: Trades={len(sub):3d} | WR={wr:5.1f}% | Net={net:+7.1f}p | PF={pf:5.2f} | {status}")

    print(f"\nTotal Months: {len(m_groups)} | Losing Months: {len(losing_months)} ({len(losing_months)/len(m_groups)*100:.1f}%)")
    for lm in losing_months:
        print(f"  Losing Month {lm[0]}: {lm[1]} trades, WR={lm[2]:.1f}%, Net={lm[3]:+.1f}p, PF={lm[4]:.2f}")

    # 3. Maximum Consecutive Losses and Drawdown Clusters
    tdf["loss"] = (~tdf["win"]).astype(int)
    # Consecutive loss streaks
    streak = 0
    max_loss_streak = 0
    streaks = []
    for l_val in tdf["loss"]:
        if l_val == 1:
            streak += 1
            max_loss_streak = max(max_loss_streak, streak)
        else:
            if streak > 0: streaks.append(streak)
            streak = 0
    if streak > 0: streaks.append(streak)
    print(f"\n--- 3. CONSECUTIVE LOSS FORENSICS ---")
    print(f"Max Consecutive Losses: {max_loss_streak} trades")
    print(f"Average Loss Streak:    {np.mean(streaks):.2f} trades")
    print(f"Loss Streaks >= 4:      {sum(1 for s in streaks if s >= 4)} occurrences across 1,761 trades")
    print(f"Loss Streaks >= 6:      {sum(1 for s in streaks if s >= 6)} occurrences across 1,761 trades")

    # 4. Critical Historic Stress Windows:
    # A) July 2024 JPY Intervention & Crash (EUR/JPY plunged from 175.40 down to 155.00)
    # B) August 5, 2024 "Black Monday" Nikkei Crash & Global Carry Unwind
    print("\n--- 4. HISTORIC STRESS EVENT FORENSICS ---")
    jul_aug_24 = tdf[(tdf["entry_time"] >= "2024-07-01") & (tdf["entry_time"] <= "2024-08-31")]
    wr_ja = (jul_aug_24["win"]).mean() * 100
    net_ja = jul_aug_24["net_pips"].sum()
    gw_ja = jul_aug_24[jul_aug_24["net_pips"] > 0]["net_pips"].sum()
    gl_ja = abs(jul_aug_24[jul_aug_24["net_pips"] < 0]["net_pips"].sum())
    print(f"July-August 2024 Mega-Unwind (175 -> 155): Trades={len(jul_aug_24)} | WR={wr_ja:.1f}% | Net={net_ja:+.1f}p | PF={gw_ja/(gl_ja+1e-9):.2f}")

    # C) MoF Intervention Window test: trades entered when USDJPY >= 158.0
    df_with_uj = df.set_index("time")
    tdf["uj_price"] = [df_with_uj.loc[t, "usdjpy_close"] if t in df_with_uj.index else 0.0 for t in tdf["entry_time"]]
    interv_trades = tdf[tdf["uj_price"] >= 158.0]
    wr_int = (interv_trades["win"]).mean() * 100
    net_int = interv_trades["net_pips"].sum()
    gw_int = interv_trades[interv_trades["net_pips"] > 0]["net_pips"].sum()
    gl_int = abs(interv_trades[interv_trades["net_pips"] < 0]["net_pips"].sum())
    print(f"Intervention Danger Zone (USDJPY >= 158.00): Trades={len(interv_trades)} | WR={wr_int:.1f}% | Net={net_int:+.1f}p | PF={gw_int/(gl_int+1e-9):.2f}")

if __name__ == "__main__":
    run_loss_spike_forensics()
