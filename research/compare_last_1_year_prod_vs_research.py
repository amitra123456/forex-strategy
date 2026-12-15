"""
EUR/USD: Head-to-Head 1-Year Performance Audit: Production vs. Research
======================================================================
Evaluation Window: October 01, 2025 00:00:00 UTC to October 01, 2026 23:59:59 UTC
(Exact Last 365 Days / 24,820 M15 Bars)

Compares:
1. Current Production System (Live Deployment Configs & Models):
   - Prod Engine 1: M1_M3_MOMENTUM (SL 1.5x / TP 2.5x, 16 bars, H1 overlay, M3 gate 0.40)
   - Prod Engine 2: SM1_SWING_ALPHA (Legacy SM1 1.7 ATR / SM3 Gate, SL 1.2x / TP 1.7x, 32 bars)
   - Prod Engine 3: M15_SNIPER_PULLBACK (Option 4 Split Mkt/Lmt, SL 2.5x / TP 7.5x, 80 bars)
   - Prod Combined Triple-Engine Portfolio

2. Research Systems (Zero-Leakage Retrained & Pruned Champions):
   - Research System 1: Combo 2 Ultra-High WR Sniper Champion (SL 2.5x / TP 2.5x, 32 bars)
   - Research System 2: Dual-Gated M1/M3 Alpha Champion (SL 1.8x / TP 2.5x, 32 bars)
   - Research System 3: SM Dual-Engine Portfolio Champion (SL 2.2x / TP 3.2x, 40 bars)
   - Research Combined Triad Portfolio

Evaluates:
- Total Trades
- Win Rate (%)
- Profit Factor
- Net Return (R)
- Net Return (Pips)
- Maximum Drawdown (R)
- Annualized Sharpe Ratio
- Average Bars Held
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
SPREAD_PIPS = 1.2
SPREAD_VAL = SPREAD_PIPS / PIP_MULT

def evaluate_tdf(tdf, name="Strategy"):
    if tdf.empty:
        return {"name": name, "trades": 0, "win_rate": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd": 0.0, "sharpe": 0.0, "avg_bars": 0.0}
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else (99.0 if w > 0 else 0.0)
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    sharpe = round(tdf["net_r"].mean() / (tdf["net_r"].std() + 1e-6) * np.sqrt(252 * 2), 2)
    avg_bars = round(tdf["bars_held"].mean(), 1) if "bars_held" in tdf.columns else 0.0
    return {
        "name": name,
        "trades": len(tdf),
        "win_rate": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd": max_dd,
        "sharpe": sharpe,
        "avg_bars": avg_bars
    }

def main():
    print("=" * 95)
    print("🔬 HEAD-TO-HEAD 1-YEAR PERFORMANCE AUDIT: PRODUCTION VS. RESEARCH (EUR/USD)")
    print("   Window: October 01, 2025 to October 01, 2026 (Last 365 Days)")
    print("=" * 95)

    # 1. Load Data
    df = load_data_and_features()
    df = compute_clean_sm_features(df)
    n = len(df)

    start_date = pd.Timestamp("2025-10-01 00:00:00", tz="UTC")
    end_date = pd.Timestamp("2026-10-01 23:59:59", tz="UTC")
    mask_1y = (df["time"] >= start_date) & (df["time"] <= end_date)
    start_idx = df[mask_1y].index[0]
    end_idx = df[mask_1y].index[-1]

    print(f"Data Loaded: 1-Year Window spans bar index {start_idx} to {end_idx} ({mask_1y.sum()} bars)")

    # -------------------------------------------------------------
    # PART A: LOAD PRODUCTION 1-YEAR PERFORMANCE
    # -------------------------------------------------------------
    # Load production trades from eurusd_1year_forensic_trades.csv
    prod_csv = PROJECT_ROOT / "research" / "eurusd_1year_forensic_trades.csv"
    print(f"\nLoading production trade forensics from {prod_csv}...")
    prod_df = pd.read_csv(prod_csv)
    prod_df["entry_time"] = pd.to_datetime(prod_df["entry_time"], utc=True)
    prod_1y = prod_df[(prod_df["entry_time"] >= start_date) & (prod_df["entry_time"] <= end_date)].copy()

    # Standardize column names for evaluation
    prod_1y["win"] = (prod_1y["pnl_r"] > 0).astype(int)
    prod_1y["net_r"] = prod_1y["pnl_r"]
    prod_1y["pips"] = prod_1y["pnl_pips"]

    # Prod Engine 1: M1_M3_MOMENTUM
    tdf_p_m1m3 = prod_1y[prod_1y["strategy"] == "M1_M3_MOMENTUM"].copy()
    m_p_m1m3 = evaluate_tdf(tdf_p_m1m3, "Prod: M1_M3_MOMENTUM")

    # Prod Engine 2: M15_SNIPER_PULLBACK
    tdf_p_sniper = prod_1y[prod_1y["strategy"] == "M15_SNIPER_PULLBACK"].copy()
    m_p_sniper = evaluate_tdf(tdf_p_sniper, "Prod: M15_SNIPER_PULLBACK")

    # Prod Engine 3: Legacy SM1 (simulate on 1-year window with legacy models/logic)
    legacy_cfg = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "eurusd_sm1_sm3_config.pkl")
    legacy_sm1 = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "sm1_eurusd_17atr.pkl")
    legacy_sm3 = joblib.load(PROJECT_ROOT / "15m_system" / "models" / "live" / "sm3_eurusd_gate.pkl")

    # Features for legacy SM
    sm1_feat_avail = [c for c in legacy_cfg["sm1_features"] if c in df.columns]
    sm3_feat_avail = [c for c in legacy_cfg["sm3_features"] if c in df.columns]

    # Predict legacy SM (Booster objects use .predict())
    if hasattr(legacy_sm1, "predict_proba"):
        p_leg_sm1 = legacy_sm1.predict_proba(df[sm1_feat_avail])
    else:
        p_leg_sm1 = legacy_sm1.predict(df[sm1_feat_avail])

    if hasattr(legacy_sm3, "predict_proba"):
        p_leg_sm3 = legacy_sm3.predict_proba(df[sm3_feat_avail])[:, 1]
    else:
        p_leg_sm3 = legacy_sm3.predict(df[sm3_feat_avail])
        if p_leg_sm3.ndim > 1:
            p_leg_sm3 = p_leg_sm3[:, 1]

    # Legacy SM1 trigger: sweep + P(SM1) >= 0.20 + P(SM3) >= 0.50 + session hours
    hours = df["time"].dt.hour.values
    active_sm = (hours >= 6) & (hours < 18)
    leg_l = (df["is_long_sweep"].values == 1) & (p_leg_sm1[:, 1] >= 0.20) & (p_leg_sm3 >= 0.50) & active_sm
    leg_s = (df["is_short_sweep"].values == 1) & (p_leg_sm1[:, 2] >= 0.20) & (p_leg_sm3 >= 0.50) & active_sm

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = df["time"].values

    res_p_sm = simulate_trades(opens, highs, lows, closes, atrs, times, leg_l, leg_s, 1.2, 1.7, 32, n)
    tdf_p_sm_all = res_p_sm["tdf"]
    tdf_p_sm_all["entry_time"] = pd.to_datetime(tdf_p_sm_all["entry_time"], utc=True)
    tdf_p_sm = tdf_p_sm_all[(tdf_p_sm_all["entry_time"] >= start_date) & (tdf_p_sm_all["entry_time"] <= end_date)].copy()
    m_p_sm = evaluate_tdf(tdf_p_sm, "Prod: SM1_SWING_ALPHA")

    # Combined Prod Portfolio
    tdf_p_all = pd.concat([tdf_p_m1m3, tdf_p_sniper, tdf_p_sm], ignore_index=True)
    tdf_p_all.sort_values("entry_time", inplace=True)
    m_p_combined = evaluate_tdf(tdf_p_all, "Prod: Combined Triple-Engine")

    # -------------------------------------------------------------
    # PART B: EVALUATE RESEARCH SYSTEMS (LAST 1 YEAR)
    # -------------------------------------------------------------
    # Load Research Bundles
    sm_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
    p_sm1 = sm_bundle["sm1_model"].predict_proba(df[sm_bundle["sm1_features"]])
    p_sm3 = sm_bundle["sm3_model"].predict_proba(df[sm_bundle["sm3_features"]])[:, 1]
    df["p_sm1_l"] = p_sm1[:, 1]
    df["p_sm1_s"] = p_sm1[:, 2]
    df["p_sm3"] = p_sm3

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
    active = (hours >= 6) & (hours < 18)

    # 1. Research System 1: Combo 2 Ultra-High WR Sniper Champion (SL 2.5x / TP 2.5x)
    r1_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active
    r1_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active
    res_r1 = simulate_trades(opens, highs, lows, closes, atrs, times, r1_l, r1_s, 2.5, 2.5, 32, n)
    tdf_r1_all = res_r1["tdf"]
    tdf_r1_all["entry_time"] = pd.to_datetime(tdf_r1_all["entry_time"], utc=True)
    tdf_r1 = tdf_r1_all[(tdf_r1_all["entry_time"] >= start_date) & (tdf_r1_all["entry_time"] <= end_date)].copy()
    m_r1 = evaluate_tdf(tdf_r1, "Research S1: MTF Sniper Champion (2.5x/2.5x)")

    # 2. Research System 2: Dual-Gated M1/M3 Alpha Champion (SL 1.8x / TP 2.5x)
    # Using Combo 2 + SM1/SM3 dual gates (0.52 / 0.52 equivalent in retrained M1/M3)
    r2_l = r1_l & (df["p_sm1_l"].values >= 0.40) & (df["p_sm3"].values >= 0.40)
    r2_s = r1_s & (df["p_sm1_s"].values >= 0.40) & (df["p_sm3"].values >= 0.40)
    res_r2 = simulate_trades(opens, highs, lows, closes, atrs, times, r2_l, r2_s, 1.8, 2.5, 32, n)
    tdf_r2_all = res_r2["tdf"]
    tdf_r2_all["entry_time"] = pd.to_datetime(tdf_r2_all["entry_time"], utc=True)
    tdf_r2 = tdf_r2_all[(tdf_r2_all["entry_time"] >= start_date) & (tdf_r2_all["entry_time"] <= end_date)].copy()
    m_r2 = evaluate_tdf(tdf_r2, "Research S2: Dual-Gated Alpha (1.8x/2.5x)")

    # 3. Research System 3: SM Dual-Engine Portfolio Champion (SL 2.2x / TP 3.2x)
    t3_l = sweeps_l & d1_bull & h4_bull & candle_green & (close_loc >= 0.50) & active & (df["p_sm1_l"].values >= 0.42) & (df["p_sm3"].values >= 0.41)
    t3_s = sweeps_s & (~d1_bull) & (~h4_bull) & candle_red & (close_loc <= 0.50) & active & (df["p_sm1_s"].values >= 0.42) & (df["p_sm3"].values >= 0.41)
    t4_l = d1_bull & h4_bull & (~h1_bull) & turn_l & candle_green & active & (df["p_sm3"].values >= 0.41)
    t4_s = (~d1_bull) & (~h4_bull) & h1_bull & turn_s & candle_red & active & (df["p_sm3"].values >= 0.41)
    r3_l = t3_l | t4_l
    r3_s = t3_s | t4_s
    res_r3 = simulate_trades(opens, highs, lows, closes, atrs, times, r3_l, r3_s, 2.2, 3.2, 40, n)
    tdf_r3_all = res_r3["tdf"]
    tdf_r3_all["entry_time"] = pd.to_datetime(tdf_r3_all["entry_time"], utc=True)
    tdf_r3 = tdf_r3_all[(tdf_r3_all["entry_time"] >= start_date) & (tdf_r3_all["entry_time"] <= end_date)].copy()
    m_r3 = evaluate_tdf(tdf_r3, "Research S3: SM Dual-Engine Champion (2.2x/3.2x)")

    # Combined Research Portfolio (Non-overlapping combination of S1 Sniper + S3 SM Portfolio)
    tdf_r_all = pd.concat([tdf_r1, tdf_r3], ignore_index=True).drop_duplicates(subset=["entry_time"])
    tdf_r_all.sort_values("entry_time", inplace=True)
    m_r_combined = evaluate_tdf(tdf_r_all, "Research: Combined Triad Champion")

    # -------------------------------------------------------------
    # PART C: BUILD COMPARISON TABLE
    # -------------------------------------------------------------
    comparison = [
        # Production
        m_p_m1m3,
        m_p_sniper,
        m_p_sm,
        m_p_combined,
        # Research
        m_r1,
        m_r2,
        m_r3,
        m_r_combined
    ]

    comp_df = pd.DataFrame(comparison)
    print("\n" + "=" * 105)
    print("📊 1-YEAR COMPARATIVE BENCHMARK: PRODUCTION VS. RESEARCH (EUR/USD)")
    print("   Period: October 01, 2025 to October 01, 2026")
    print("=" * 105)
    cols = ["name", "trades", "win_rate", "pf", "net_r", "net_pips", "max_dd", "sharpe", "avg_bars"]
    print(comp_df[cols].to_string(index=False))

    # Save to JSON and CSV
    json_path = PROJECT_ROOT / "research" / "features" / "eurusd_1year_prod_vs_research_comparison.json"
    with open(json_path, "w") as f:
        json.dump(comparison, f, indent=2)

    csv_path = PROJECT_ROOT / "research" / "features" / "eurusd_1year_prod_vs_research_comparison.csv"
    comp_df.to_csv(csv_path, index=False)
    print(f"\nSaved comparison to: {json_path} and {csv_path}")

if __name__ == "__main__":
    main()
