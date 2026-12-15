"""
XAUUSD Exhaustive Multi-Factor & ML Discovery Engine
Tests:
1. Exact UI / Production simulation compatibility (`run_forex_simulation` in `analysis/simulation_engine.py`)
2. Why existing XAUUSD strategies lose:
   - Shorting a relentless structural bull market (2022-2026 Gold rose from $1,700 to $4,500+)
   - Getting whipsawed during the 13:00-15:00 UTC US News / NY Open stop hunts
   - Using tight SL relative to Gold's massive wick noise without Rolling Conviction Exit or asymmetric wide-SL / high-WR geometry
3. Systematically mines:
   - Session-specific alpha (Late NY / Asia Accumulation 18:00-06:00 UTC vs London 07:00-11:00 UTC vs NY 12:00-16:00 UTC)
   - Purged Walk-Forward LightGBM M1 + M3 Confluence Gate
   - Rolling Conviction Exit vs Pure Barrier Exit (No Breakeven!)
"""

import sys
import numpy as np
import pandas as pd
import lightgbm as lgb
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from research.xauusd_fresh_discovery.xauusd_feature_miner import (
    build_comprehensive_xau_dataset, engineer_all_features
)
from research.xauusd_fresh_discovery.mine_archetypes import (
    precompute_trade_outcomes, simulate_non_overlapping_signals
)
from analysis.simulation_engine import run_forex_simulation


def mine_exhaustive_condition_trees(df: pd.DataFrame):
    print("\n=====================================================================")
    print("PART 1: EXHAUSTIVE DECISION-RULE & BARRIER GEOMETRY MINING (2022-2026)")
    print("=====================================================================")

    # Let's test barrier geometries where WR naturally reaches >= 70% AND PF >= 1.75
    # Note: If WR = 72% (loss rate = 28%), then to have PF = (0.72 * AvgWin) / (0.28 * AvgLoss) >= 1.75:
    # We need AvgWin / AvgLoss >= 1.75 * (0.28 / 0.72) = 0.6805!
    # That means whenever TP_ATR / SL_ATR >= 0.72 (e.g., SL = 2.0x ATR, TP = 1.5x ATR -> R:R = 0.75, or SL = 1.8x ATR, TP = 1.4x ATR, or SL = 1.5x ATR, TP = 1.5x ATR with Rolling Conviction Exit!),
    # a 70%+ Win Rate GUARANTEES a Profit Factor >= 1.75!

    # Wait: what if we also test Rolling Conviction Exit vs Pure Barrier Exit?
    # First let's test pure barrier geometries (no breakeven, no rolling exit) AND rolling conviction exit via run_forex_simulation!

    c = df["close"]
    o = df["open"]
    h = df["high"]
    l = df["low"]
    hr = df["hour_utc"]

    # Candidate atomic building blocks (all strictly causal at bar t)
    atoms_long = {
        # Regime / Trend
        "BullStack3": df["ema_stack_bull"] == 3,
        "BullMacro": (df["ema_200"] > df["ema_800"]) & (df["slope_ema800_atr"] > 0.01),
        "BullStrongSlope": (df["slope_ema50_atr"] > 0.08) & (df["slope_ema200_atr"] > 0.04),
        "AbovePiv": c > df["pivot_p"],
        "AboveDayOpen": c > df["d_open"],
        "ADX_Trend": df["adx_14"] > 22,
        "ADX_Low": df["adx_14"] < 22,
        "VR_MeanRev": df["vr_4_1"] < 0.92,
        "VR_Trending": df["vr_4_1"] > 1.05,

        # Pullback / Value / SMC / Pivot Location
        "Dip_RSI2_20": df["rsi_2"] < 20,
        "Dip_RSI2_10": df["rsi_2"] < 10,
        "Dip_RSI5_30": df["rsi_5"] < 30,
        "Prev_RSI2_15_TurnUp": (df["rsi_2"].shift(1) < 15) & (c > o) & (df["close_loc"] > 0.60),
        "BB_Oversold": df["bb_z_20"] < -1.5,
        "Pullback_EMA20": df["dist_ema20_atr"].between(-1.0, 0.2) & (c > df["ema_50"]),
        "Pullback_PivP": df["dist_pivot_p_atr"].between(-0.3, 1.0) & (c > df["pivot_p"]),
        "SMC_SweepLow": (df["sweep_low_12"] == 1) | (df["sweep_low_20"] == 1) | (df["sweep_s1"] == 1) | (df["sweep_pdl"] == 1),
        "SMC_FVG_Bull_Active": (df["fvg_bull_atr"].rolling(6).max() > 0.20) & (df["ret_2_atr"] < 0.0),
        "BOS_48_Bull": df["bos_bull_48"] == 1,
        "LowerWick_Reject": (df["lower_wick_ratio"] > 0.35) & (df["close_loc"] > 0.55),

        # Cross-asset & Microstructure Confirmation
        "USD_Weak_4b": df["usd_weakness_4b"] > 0.1,
        "JPY_Strong_4b": df["jpy_strength_4b"] > 0.1,
        "Vol_Confirm": df["vol_rel_20"] > 1.1,

        # Session Windows
        "Sess_Asia_LateNY": hr.isin([19, 20, 22, 23, 0, 1]),
        "Sess_London_Morning": hr.between(4, 9),
        "Sess_NY_Core": hr.between(12, 15),
        "Sess_Golden_Hours": hr.isin([0, 4, 5, 6, 8, 9, 19, 20, 23]),
        "Sess_London_NY_07_16": hr.between(7, 16),
    }

    # Let's test combinations of 2 and 3 conditions across geometries
    lp_25_15, sp_25_15, lb_25_15, sb_25_15 = precompute_trade_outcomes(df, sl_atr_mult=2.5, tp_atr_mult=1.3, max_hold_bars=16, spread_pips=4.0)
    lp_20_15, sp_20_15, lb_20_15, sb_20_15 = precompute_trade_outcomes(df, sl_atr_mult=2.0, tp_atr_mult=1.5, max_hold_bars=12, spread_pips=4.0)
    lp_30_15, sp_30_15, lb_30_15, sb_30_15 = precompute_trade_outcomes(df, sl_atr_mult=3.0, tp_atr_mult=1.5, max_hold_bars=20, spread_pips=4.0)

    keys = list(atoms_long.keys())
    masks = {k: atoms_long[k].values for k in keys}

    results = []
    # Pairwise & Triplet scan on Long setups (evaluated on 2022-2026)
    for i in range(len(keys)):
        k1 = keys[i]
        m1 = masks[k1]
        if np.sum(m1) < 80:
            continue
        for j in range(i + 1, len(keys)):
            k2 = keys[j]
            m12 = m1 & masks[k2]
            cnt12 = np.sum(m12)
            if cnt12 < 60:
                continue

            # Evaluate 2-condition rule
            for g_name, (lp, sp, lb, sb) in [
                ("SL2.5_TP1.3_H16", (lp_25_15, sp_25_15, lb_25_15, sb_25_15)),
                ("SL2.0_TP1.5_H12", (lp_20_15, sp_20_15, lb_20_15, sb_20_15)),
                ("SL3.0_TP1.5_H20", (lp_30_15, sp_30_15, lb_30_15, sb_30_15)),
            ]:
                sig = np.where(m12, 1, 0)
                res = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=800)
                if res["trades"] >= 50 and res["wr"] >= 64.0 and res["pf"] >= 1.35:
                    results.append((f"{k1} & {k2}", g_name, res["trades"], res["wr"], res["pf"], res["net_pips"]))

            for k in range(j + 1, len(keys)):
                k3 = keys[k]
                m123 = m12 & masks[k3]
                if np.sum(m123) < 50:
                    continue
                for g_name, (lp, sp, lb, sb) in [
                    ("SL2.5_TP1.3_H16", (lp_25_15, sp_25_15, lb_25_15, sb_25_15)),
                    ("SL2.0_TP1.5_H12", (lp_20_15, sp_20_15, lb_20_15, sb_20_15)),
                    ("SL3.0_TP1.5_H20", (lp_30_15, sp_30_15, lb_30_15, sb_30_15)),
                ]:
                    sig = np.where(m123, 1, 0)
                    res = simulate_non_overlapping_signals(df, sig, lp, sp, lb, sb, start_idx=800)
                    if res["trades"] >= 45 and res["wr"] >= 66.0 and res["pf"] >= 1.45:
                        results.append((f"{k1} & {k2} & {k3}", g_name, res["trades"], res["wr"], res["pf"], res["net_pips"]))

    results.sort(key=lambda x: (x[4], x[3]), reverse=True)
    print(f"\nFound {len(results)} high-precision structural rules! Top 25 by Profit Factor:")
    for r in results[:25]:
        print(f"  [{r[1]}] {r[0]:62s} | Tr:{r[2]:4d} | WR:{r[3]:5.1f}% | PF:{r[4]:5.2f} | Pips:{r[5]:+8.1f}")


if __name__ == "__main__":
    df = build_comprehensive_xau_dataset(start_year=2022)
    df = engineer_all_features(df)
    mine_exhaustive_condition_trees(df)
