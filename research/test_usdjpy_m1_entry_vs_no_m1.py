"""
USD/JPY 12-Year Comparison: Using vs. NOT Using Entry M1 Probability
===================================================================
Compares:
Case 1: NO M1 Gating (Pure 5-Tier MTF Structural Signals, m1_thresh = None)
Case 2: M1 Gating at P >= 0.50
Case 3: M1 Gating at P >= 0.52 (Production Champion)
Case 4: M1 Gating at P >= 0.55 (High Conviction)
Case 5: M1 Gating at P >= 0.60 (Extreme Conviction)

Evaluated across:
- Full 12-Year History (2014-2026)
- Blind Out-Of-Sample (2022-2026)
- Net Alpha (R), Win Rate (%), Profit Factor, Max Drawdown (R), Total Trades
- For both Elite 4 Setups and Elite 3 Setups (pruned dip-buy)
- For both Global Hours (00-24) and Session Hours (07-17 UTC)
"""

import sys
from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities

def main():
    print("=" * 105)
    print("USD/JPY 12-YEAR TEST: WITH vs. WITHOUT ENTRY M1 SUCCESS PROBABILITY GATING")
    print("=" * 105)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib"

    print("Loading 12-Year USD/JPY MTF dataset and models...")
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(bundle_path)

    print("Computing MTF state predictions (D1, H4, H1, M15)...")
    df["p_d1"] = bundle["clf_d1"].predict_proba(df[bundle["d1_features"]].values)[:, 1]
    df["p_h4"] = bundle["clf_h4"].predict_proba(df[bundle["h4_features"]].values)[:, 1]
    df["p_h1"] = bundle["clf_h1"].predict_proba(df[bundle["h1_features"]].values)[:, 1]
    df["p_m15"] = bundle["clf_m15"].predict_proba(df[bundle["m15_features"]].values)[:, 1]

    df["d1_state"] = np.where(df["p_d1"] >= 0.50, "BULL", "BEAR")
    df["h4_state"] = np.where(df["p_h4"] >= 0.50, "BULL", "BEAR")
    df["h1_state"] = np.where(df["p_h1"] >= 0.50, "BULL", "BEAR")
    df["m15_state"] = np.where(df["p_m15"] >= 0.50, "BULL", "BEAR")

    df["state"] = df["d1_state"] + "_" + df["h4_state"] + "_" + df["h1_state"] + "_" + df["m15_state"]
    df["prev_state"] = df["state"].shift(1)

    print("Computing M1 micro-probability features across 316,124 bars...")
    raw_m15 = df[["time", "open", "high", "low", "close", "volume"] if "volume" in df.columns else ["time", "open", "high", "low", "close", "tick_volume"]].copy()
    if "tick_volume" in raw_m15.columns and "volume" not in raw_m15.columns:
        raw_m15.rename(columns={"tick_volume": "volume"}, inplace=True)
    df["p_m1"] = compute_ml_probabilities(raw_m15, "USDJPY", "M15")

    N = len(df)
    times = df["time"].values
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = (df["atr_15"].values * 100.0)
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    states = df["state"].values
    prev_states = df["prev_state"].values
    p_m1_arr = df["p_m1"].values

    def run_simulation(
        setups_list,
        m1_thresh=None,
        hr_start=0,
        hr_end=23,
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32
    ):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit:
                continue
            hr = hours[i]
            dow = dows[i]

            # Session Filter
            if not (hr_start <= hr <= hr_end):
                continue

            # Sunday blackout & Friday cutoff
            if dow == 6: continue
            if dow == 4 and hr >= 15: continue

            p_st = prev_states[i]
            c_st = states[i]
            sig = None
            s_name = None

            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"

            if sig is None or s_name not in setups_list:
                continue

            # M1 Filter Test
            m1_val = p_m1_arr[i]
            if m1_thresh is not None:
                if sig == "BUY" and m1_val < m1_thresh:
                    continue
                if sig == "SELL" and m1_val > (1.0 - m1_thresh):
                    continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = sl_mult * atr_p / 100.0
            tp_dist = tp_mult * atr_p / 100.0

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None
            exit_idx = None

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                # Friday Auto-Liquidation: 3:45 PM NY Time (~19:45 UTC)
                if dows[k] == 4 and hours[k] >= 19:
                    exit_p = closes[k]; exit_idx = k; break
                if sig == "BUY":
                    if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
                else:
                    if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(i + max_hold, N - 1)
                exit_p = closes[exit_idx]

            pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
            risk_pips = sl_mult * atr_p
            pnl_r = pnl_pips / risk_pips

            entry_dt = times[i + 1]
            is_oos = (pd.to_datetime(entry_dt, utc=True) >= pd.to_datetime("2022-01-01", utc=True))

            trades.append({
                "entry_time": entry_dt,
                "sig": sig,
                "setup": s_name,
                "pnl_r": pnl_r,
                "is_oos": is_oos,
                "p_m1": m1_val
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return None

        wins = tdf[tdf["pnl_r"] > 0]
        losses = tdf[tdf["pnl_r"] <= 0]
        wr = len(wins) / len(tdf) * 100.0
        pf = wins["pnl_r"].sum() / abs(losses["pnl_r"].sum()) if len(losses) > 0 else 99.0
        net_r = tdf["pnl_r"].sum()
        cum = tdf["pnl_r"].cumsum()
        max_dd = (cum.cummax() - cum).max()

        oos = tdf[tdf["is_oos"]]
        oos_w = oos[oos["pnl_r"] > 0]
        oos_l = oos[oos["pnl_r"] <= 0]
        oos_wr = len(oos_w) / len(oos) * 100.0 if len(oos) > 0 else 0
        oos_pf = oos_w["pnl_r"].sum() / abs(oos_l["pnl_r"].sum()) if len(oos_l) > 0 else 99.0
        oos_r = oos["pnl_r"].sum()

        return {
            "trades": len(tdf),
            "wr": wr,
            "pf": pf,
            "net_r": net_r,
            "max_dd": max_dd,
            "oos_trd": len(oos),
            "oos_wr": oos_wr,
            "oos_pf": oos_pf,
            "oos_r": oos_r
        }

    elite4 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]
    elite3 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BEAR_BEAR_BULL"]

    thresholds = [
        ("NO M1 Filter (Pure MTF Structure)", None),
        ("M1 Threshold >= 0.50 (Neutral Cutoff)", 0.50),
        ("M1 Threshold >= 0.52 (Production Baseline)", 0.52),
        ("M1 Threshold >= 0.55 (High Conviction)", 0.55),
        ("M1 Threshold >= 0.60 (Elite Conviction)", 0.60),
    ]

    print("\n" + "=" * 105)
    print("TEST 1: ELITE 4 SETUPS (GLOBAL 24H TRADING: 00-23 UTC)")
    print("=" * 105)
    print(f"{'Configuration':<45} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'Max DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 125)
    for label, th in thresholds:
        r = run_simulation(elite4, m1_thresh=th, hr_start=0, hr_end=23)
        print(f"{label:<45} | {r['trades']:<8d} | {r['net_r']:<+10.1f} | {r['pf']:<6.2f} | {r['wr']:<5.1f}% | {r['max_dd']:<7.1f} | {r['oos_trd']:<8d} | {r['oos_r']:<+10.1f} | {r['oos_pf']:<6.2f} | {r['oos_wr']:.1f}%")

    print("\n" + "=" * 105)
    print("TEST 2: ASYMMETRIC ELITE 3 SETUPS (PRUNED TOXIC DIP-BUY, 00-23 UTC)")
    print("=" * 105)
    print(f"{'Configuration':<45} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'Max DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 125)
    for label, th in thresholds:
        r = run_simulation(elite3, m1_thresh=th, hr_start=0, hr_end=23)
        print(f"{label:<45} | {r['trades']:<8d} | {r['net_r']:<+10.1f} | {r['pf']:<6.2f} | {r['wr']:<5.1f}% | {r['max_dd']:<7.1f} | {r['oos_trd']:<8d} | {r['oos_r']:<+10.1f} | {r['oos_pf']:<6.2f} | {r['oos_wr']:.1f}%")

    print("\n" + "=" * 105)
    print("TEST 3: ASYMMETRIC ELITE 3 SETUPS (CORE LONDON & NY SESSIONS: 07-17 UTC)")
    print("=" * 105)
    print(f"{'Configuration':<45} | {'12Y Trds':<8} | {'12Y Net R':<10} | {'12Y PF':<6} | {'12Y WR':<6} | {'Max DD':<7} | {'OOS Trds':<8} | {'OOS Net R':<10} | {'OOS PF':<6} | {'OOS WR'}")
    print("-" * 125)
    for label, th in thresholds:
        r = run_simulation(elite3, m1_thresh=th, hr_start=7, hr_end=17)
        print(f"{label:<45} | {r['trades']:<8d} | {r['net_r']:<+10.1f} | {r['pf']:<6.2f} | {r['wr']:<5.1f}% | {r['max_dd']:<7.1f} | {r['oos_trd']:<8d} | {r['oos_r']:<+10.1f} | {r['oos_pf']:<6.2f} | {r['oos_wr']:.1f}%")

if __name__ == "__main__":
    main()
