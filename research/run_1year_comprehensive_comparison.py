"""
EUR/USD: 1-Year Comprehensive Comparison: Production vs. Research
================================================================
Evaluation Window: October 01, 2025 to October 01, 2026 (Last 1 Year)

Audits:
A. Production System (from live models and eurusd_1year_forensic_trades.csv):
   1. Prod Engine 1: M1_M3_MOMENTUM (SL 1.5x / TP 2.5x, 16 bars, Alpha Exit)
   2. Prod Engine 2: M15_SNIPER_PULLBACK (Option 4 Split Mkt/Lmt, SL 2.5x / TP 7.5x, 80 bars)
   3. Prod Combined Portfolio

B. Research Systems (from newly trained zero-leakage, pruned models):
   1. Research System 1: Combo 2 MTF Sniper Champion (SL 2.5x / TP 2.5x, 32 bars)
   2. Research System 2: Dual-Gated M1/M3 Alpha Champion (SL 1.8x / TP 2.5x, 32 bars)
   3. Research System 3: SM Dual-Engine Portfolio Champion (SL 2.2x / TP 3.2x, 40 bars)
   4. Research Combined Triad Portfolio
"""

import sys
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.analyze_4atr_moves_and_sniper_combos import load_data_and_features
from research.train_and_prune_sm_models import compute_clean_sm_features
from research.run_requested_atr_geometries_test import simulate_trades

PIP_MULT = 10000.0

def calc_stats(df_trades, name):
    if df_trades.empty:
        return {
            "system": name, "trades": 0, "win_rate": 0.0, "pf": 0.0,
            "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "sharpe": 0.0,
            "avg_trade_r": 0.0, "avg_bars": 0.0
        }
    
    net_r_col = "net_r" if "net_r" in df_trades.columns else "pnl_r"
    pips_col = "pips" if "pips" in df_trades.columns else "pnl_pips"
    
    r = df_trades[net_r_col].values
    pips = df_trades[pips_col].values
    wins = r > 0
    
    w_sum = r[wins].sum()
    l_sum = abs(r[~wins].sum())
    pf = round(w_sum / l_sum, 2) if l_sum > 0 else (99.0 if w_sum > 0 else 0.0)
    wr = round(wins.mean() * 100, 1)
    net_r = round(r.sum(), 2)
    net_pips = round(pips.sum(), 1)
    
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(cum)
    max_dd = round(float(np.max(peak - cum)), 2)
    sharpe = round(float(np.mean(r) / (np.std(r) + 1e-6) * np.sqrt(252 * 2)), 2)
    avg_r = round(float(np.mean(r)), 3)
    avg_bars = round(float(df_trades["bars_held"].mean()), 1) if "bars_held" in df_trades.columns else 0.0
    
    return {
        "system": name,
        "trades": len(df_trades),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "avg_trade_r": avg_r,
        "avg_bars": avg_bars
    }

def main():
    print("=" * 95)
    print("🔬 1-YEAR PERFORMANCE AUDIT: PRODUCTION VS. RESEARCH (EUR/USD)")
    print("   Window: October 01, 2025 00:00 UTC to October 01, 2026 23:59 UTC")
    print("=" * 95)

    start_date = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    end_date = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")

    # 1. Production Trades
    prod_csv = PROJECT_ROOT / "research" / "eurusd_1year_forensic_trades.csv"
    prod_df = pd.read_csv(prod_csv)
    prod_df["entry_time"] = pd.to_datetime(prod_df["entry_time"], utc=True)
    prod_1y = prod_df[(prod_df["entry_time"] >= start_date) & (prod_df["entry_time"] <= end_date)].copy()

    prod_m1m3 = prod_1y[prod_1y["strategy"] == "M1_M3_MOMENTUM"].copy()
    prod_sniper = prod_1y[prod_1y["strategy"] == "M15_SNIPER_PULLBACK"].copy()

    s_prod_m1m3 = calc_stats(prod_m1m3, "Prod: M1_M3_MOMENTUM (Live)")
    s_prod_sniper = calc_stats(prod_sniper, "Prod: M15_SNIPER_PULLBACK (Live)")
    s_prod_all = calc_stats(prod_1y, "Prod: Combined Live Portfolio")

    # 2. Research Trades
    df = load_data_and_features()
    df = compute_clean_sm_features(df)
    n = len(df)

    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    p_sm1 = sm_bundle["sm1_model"].predict_proba(df[sm_bundle["sm1_features"]])
    p_sm3 = sm_bundle["sm3_model"].predict_proba(df[sm_bundle["sm3_features"]])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values
    hours = df["time"].dt.hour.values
    active = (hours >= 6) & (hours < 18)

    d1_bull = (df["p_d1"].values >= 0.50)
    h4_bull = (df["p_h4"].values >= 0.50)
    h1_bull = (df["p_h1"].values >= 0.50)
    m15_bull = (df["p_m15"].values >= 0.50)

    prev_m15 = np.zeros(n, dtype=bool)
    prev_m15[1:] = m15_bull[:-1]
    turn_l = (~prev_m15) & m15_bull
    turn_s = prev_m15 & (~m15_bull)

    candle_green = closes > opens
    candle_red = closes < opens
    close_loc = df["close_loc"].values

    sweeps_l = (df["is_long_sweep"].values == 1)
    sweeps_s = (df["is_short_sweep"].values == 1)

    # Research System 1: Combo 2 MTF Sniper Champion (SL 2.5x / TP 2.5x)
    r1_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active
    r1_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active
    res_r1 = simulate_trades(opens, highs, lows, closes, atrs, times, r1_l, r1_s, 2.5, 2.5, 32, n)
    tdf_r1 = res_r1["tdf"]
    tdf_r1["entry_time"] = pd.to_datetime(tdf_r1["entry_time"], utc=True)
    tdf_r1_1y = tdf_r1[(tdf_r1["entry_time"] >= start_date) & (tdf_r1["entry_time"] <= end_date)].copy()
    s_res_sniper = calc_stats(tdf_r1_1y, "Research S1: MTF Sniper Champion (2.5x/2.5x)")

    # Research System 2: Dual-Gated M1/M3 Alpha (SL 1.8x / TP 2.5x)
    r2_l = r1_l & (df["p_sm1_l"].values >= 0.40) & (df["p_sm3"].values >= 0.40)
    r2_s = r1_s & (df["p_sm1_s"].values >= 0.40) & (df["p_sm3"].values >= 0.40)
    res_r2 = simulate_trades(opens, highs, lows, closes, atrs, times, r2_l, r2_s, 1.8, 2.5, 32, n)
    tdf_r2 = res_r2["tdf"]
    tdf_r2["entry_time"] = pd.to_datetime(tdf_r2["entry_time"], utc=True)
    tdf_r2_1y = tdf_r2[(tdf_r2["entry_time"] >= start_date) & (tdf_r2["entry_time"] <= end_date)].copy()
    s_res_m1m3 = calc_stats(tdf_r2_1y, "Research S2: Dual-Gated Alpha (1.8x/2.5x)")

    # Research System 3: SM Dual-Engine Portfolio Champion (SL 2.2x / TP 3.2x)
    t3_l = sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active & (df["p_sm1_l"].values >= 0.42) & (df["p_sm3"].values >= 0.41)
    t3_s = sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active & (df["p_sm1_s"].values >= 0.42) & (df["p_sm3"].values >= 0.41)
    t4_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active & (df["p_sm3"].values >= 0.41)
    t4_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active & (df["p_sm3"].values >= 0.41)
    r3_l = t3_l | t4_l
    r3_s = t3_s | t4_s
    res_r3 = simulate_trades(opens, highs, lows, closes, atrs, times, r3_l, r3_s, 2.2, 3.2, 40, n)
    tdf_r3 = res_r3["tdf"]
    tdf_r3["entry_time"] = pd.to_datetime(tdf_r3["entry_time"], utc=True)
    tdf_r3_1y = tdf_r3[(tdf_r3["entry_time"] >= start_date) & (tdf_r3["entry_time"] <= end_date)].copy()
    s_res_sm = calc_stats(tdf_r3_1y, "Research S3: SM Dual-Engine Champion (2.2x/3.2x)")

    # Combined Research Triad Portfolio
    tdf_res_comb = pd.concat([tdf_r1_1y, tdf_r3_1y], ignore_index=True).drop_duplicates(subset=["entry_time"])
    tdf_res_comb.sort_values("entry_time", inplace=True)
    s_res_combined = calc_stats(tdf_res_comb, "Research: Combined Triad Champion")

    # Full table
    all_summary = [
        s_prod_m1m3,
        s_prod_sniper,
        s_prod_all,
        s_res_sniper,
        s_res_m1m3,
        s_res_sm,
        s_res_combined
    ]

    res_df = pd.DataFrame(all_summary)
    cols = ["system", "trades", "win_rate", "pf", "net_r", "net_pips", "max_dd", "sharpe", "avg_trade_r", "avg_bars"]
    print("\n" + "=" * 115)
    print("📊 1-YEAR HEAD-TO-HEAD COMPARISON TABLE (Oct 2025 to Oct 2026)")
    print("=" * 115)
    print(res_df[cols].to_string(index=False))

    # Save to JSON
    json_path = PROJECT_ROOT / "research" / "features" / "eurusd_1year_prod_vs_research_head_to_head.json"
    with open(json_path, "w") as f:
        json.dump(all_summary, f, indent=2)
    print(f"\nSaved 1-year comparison to: {json_path}")

if __name__ == "__main__":
    main()
