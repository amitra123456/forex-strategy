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

def verify_unfiltered():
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

    # NO HOUR VETO - FULL 24/7 TRADING
    print("Simulating M1=60/40, M3=0.50 with NO HOUR FILTERS (All 24 Hours)...")
    is_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, end_date=IS_SPLIT_DATE, hour_veto_list=[])
    oos_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, start_date=IS_SPLIT_DATE, hour_veto_list=[])
    full_res = simulate_m1_m3(df, p_m1, p_m3_bull, p_m3_bear, cfg, hour_veto_list=[])

    def print_metrics(res, label):
        tdf = res["trades_df"]
        n = len(tdf)
        if n == 0: return
        wr = res["win_rate"]
        net = res["net_pips"]
        tot_r = res["total_r"]
        pf = res["profit_factor"]
        
        cum = tdf["net_pips"].cumsum()
        max_dd = (cum.cummax() - cum).max()
        cum_r = tdf["r_mult"].cumsum()
        max_dd_r = (cum_r.cummax() - cum_r).max()

        exits = tdf["exit_reason"].value_counts(normalize=True) * 100
        tp_pct = exits.get("TAKE_PROFIT", 0.0)
        sl_pct = exits.get("STOP_LOSS", 0.0)
        exp_pct = exits.get("EXPIRY", 0.0)

        longs = tdf[tdf["side"] == "BUY"]
        shorts = tdf[tdf["side"] == "SELL"]
        l_wr = (longs["win"]).mean() * 100 if len(longs) > 0 else 0
        s_wr = (shorts["win"]).mean() * 100 if len(shorts) > 0 else 0
        l_net = longs["net_pips"].sum()
        s_net = shorts["net_pips"].sum()
        l_pf = longs[longs["net_pips"] > 0]["net_pips"].sum() / (abs(longs[longs["net_pips"] < 0]["net_pips"].sum()) + 1e-9)
        s_pf = shorts[shorts["net_pips"] > 0]["net_pips"].sum() / (abs(shorts[shorts["net_pips"] < 0]["net_pips"].sum()) + 1e-9)

        print(f"\n=== {label} ===")
        print(f"Trades: {n} | WR: {wr}% | Net Pips: {net:+.1f}p | Total R: {tot_r:+.1f}R | PF: {pf}")
        print(f"Max DD: {max_dd:.1f}p ({max_dd_r:.2f}R) | Ret/DD: {net/max_dd:.1f}x")
        print(f"Exits:  TP={tp_pct:.1f}% | SL={sl_pct:.1f}% | Expiry={exp_pct:.1f}%")
        print(f"Longs:  {len(longs)} trades | WR: {l_wr:.1f}% | Net: {l_net:+.1f}p | PF: {l_pf:.2f}")
        print(f"Shorts: {len(shorts)} trades | WR: {s_wr:.1f}% | Net: {s_net:+.1f}p | PF: {s_pf:.2f}")

    print_metrics(is_res, "IN-SAMPLE (Sep 2022 - May 2025) [24/7 - NO FILTER]")
    print_metrics(oos_res, "OUT-OF-SAMPLE (Jun 2025 - Oct 2026) [24/7 - NO FILTER]")
    print_metrics(full_res, "FULL 4-YEAR (Sep 2022 - Oct 2026) [24/7 - NO FILTER]")

    tdf = full_res["trades_df"].copy()
    tdf["entry_time"] = pd.to_datetime(tdf["entry_time"])
    tdf["year"] = tdf["entry_time"].dt.year
    print("\n--- YEARLY BREAKDOWN (NO FILTER) ---")
    for y in sorted(tdf["year"].unique()):
        sub_y = tdf[tdf["year"] == y]
        wr = (sub_y["win"]).mean() * 100
        net = sub_y["net_pips"].sum()
        gw = sub_y[sub_y["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub_y[sub_y["net_pips"] < 0]["net_pips"].sum())
        pf = gw / (gl + 1e-9)
        tot_r = sub_y["r_mult"].sum()
        print(f"{y}: Trades={len(sub_y):4d} | WR={wr:5.1f}% | Net={net:+8.1f}p | Total R={tot_r:+6.1f}R | PF={pf:5.2f}")

if __name__ == "__main__":
    verify_unfiltered()
