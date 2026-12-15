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

def compute_detailed_stats():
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
    tdf["year"] = tdf["entry_time"].dt.year

    def print_metrics(sub, label):
        n = len(sub)
        if n == 0:
            return
        wr = (sub["win"]).mean() * 100
        net_pips = sub["net_pips"].sum()
        gw = sub[sub["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub[sub["net_pips"] < 0]["net_pips"].sum())
        pf = gw / (gl + 1e-9)
        avg_win = sub[sub["win"]]["net_pips"].mean() if wr > 0 else 0
        avg_loss = abs(sub[~sub["win"]]["net_pips"].mean()) if wr < 100 else 0
        payoff = avg_win / (avg_loss + 1e-9)
        cum = sub["net_pips"].cumsum()
        max_dd = (cum.cummax() - cum).max()
        tot_r = sub["r_mult"].sum()
        cum_r = sub["r_mult"].cumsum()
        max_dd_r = (cum_r.cummax() - cum_r).max()
        
        exits = sub["exit_reason"].value_counts(normalize=True) * 100
        tp_pct = exits.get("TAKE_PROFIT", 0.0)
        sl_pct = exits.get("STOP_LOSS", 0.0)
        exp_pct = exits.get("EXPIRY", 0.0)
        
        longs = sub[sub["side"] == "BUY"]
        shorts = sub[sub["side"] == "SELL"]
        l_wr = (longs["win"]).mean() * 100 if len(longs) > 0 else 0
        s_wr = (shorts["win"]).mean() * 100 if len(shorts) > 0 else 0
        l_net = longs["net_pips"].sum()
        s_net = shorts["net_pips"].sum()
        l_gw = longs[longs["net_pips"] > 0]["net_pips"].sum()
        l_gl = abs(longs[longs["net_pips"] < 0]["net_pips"].sum())
        l_pf = l_gw / (l_gl + 1e-9)
        s_gw = shorts[shorts["net_pips"] > 0]["net_pips"].sum()
        s_gl = abs(shorts[shorts["net_pips"] < 0]["net_pips"].sum())
        s_pf = s_gw / (s_gl + 1e-9)
        avg_hold = sub["bars_held"].mean() * 15 # in minutes
        
        print(f"=== {label} ===")
        print(f"Trades: {n} | WR: {wr:.1f}% | Net Pips: {net_pips:+.1f}p | Total R: {tot_r:+.1f}R | PF: {pf:.3f}")
        print(f"Avg Win: +{avg_win:.1f}p | Avg Loss: -{avg_loss:.1f}p | Payoff Ratio: {payoff:.2f} | Expectancy: {net_pips/n:+.2f}p ({tot_r/n:+.2f}R)")
        print(f"Max DD: {max_dd:.1f}p ({max_dd_r:.2f}R) | Ret/DD: {net_pips/max_dd:.1f}x | Avg Duration: {avg_hold:.1f} mins ({avg_hold/60:.1f} hrs)")
        print(f"Exit Breakdown: TP={tp_pct:.1f}% | SL={sl_pct:.1f}% | Expiry={exp_pct:.1f}%")
        print(f"Long Trades:  {len(longs)} tr | WR: {l_wr:.1f}% | Net: {l_net:+.1f}p | PF: {l_pf:.2f}")
        print(f"Short Trades: {len(shorts)} tr | WR: {s_wr:.1f}% | Net: {s_net:+.1f}p | PF: {s_pf:.2f}\n")

    print_metrics(tdf[tdf["entry_time"] < IS_SPLIT_DATE], "IN-SAMPLE (Sep 2022 - May 2025)")
    print_metrics(tdf[tdf["entry_time"] >= IS_SPLIT_DATE], "OUT-OF-SAMPLE (Jun 2025 - Oct 2026)")
    print_metrics(tdf, "FULL 4-YEAR (Sep 2022 - Oct 2026)")

    print("--- YEARLY PERFORMANCE BREAKDOWN ---")
    for y in sorted(tdf["year"].unique()):
        sub_y = tdf[tdf["year"] == y]
        wr = (sub_y["win"]).mean() * 100
        net = sub_y["net_pips"].sum()
        gw = sub_y[sub_y["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub_y[sub_y["net_pips"] < 0]["net_pips"].sum())
        pf = gw / (gl + 1e-9)
        tot_r = sub_y["r_mult"].sum()
        print(f"{y}: Trades={len(sub_y):4d} | WR={wr:5.1f}% | Net={net:+8.1f}p | Total R={tot_r:+6.1f}R | PF={pf:5.2f}")

    print("\n--- HOURLY DISTRIBUTION OF TRADES ---")
    hour_counts = tdf["entry_hour"].value_counts().sort_index()
    for h, cnt in hour_counts.items():
        sub_h = tdf[tdf["entry_hour"] == h]
        wr_h = (sub_h["win"]).mean() * 100
        net_h = sub_h["net_pips"].sum()
        gw_h = sub_h[sub_h["net_pips"] > 0]["net_pips"].sum()
        gl_h = abs(sub_h[sub_h["net_pips"] < 0]["net_pips"].sum())
        pf_h = gw_h / (gl_h + 1e-9)
        print(f"Hour {h:02d} UTC: Trades={cnt:4d} | WR={wr_h:5.1f}% | Net={net_h:+7.1f}p | PF={pf_h:5.2f}")

if __name__ == "__main__":
    compute_detailed_stats()
