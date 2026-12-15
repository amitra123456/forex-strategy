"""
USD/JPY 12-YEAR 5-TIER HYBRID: REFINED PARAMETER OPTIMIZATION
============================================================
Investigates:
1. Setup Pruning: Elite 4 vs Elite 3 (Excluding BULL_BULL_BEAR) vs All 8
2. Session Window with M1 Filter (Tokyo, London, NY combinations)
3. Daily 200 EMA Shield effect when M1 is active
4. Fine-grained M1 threshold sweep (0.50, 0.51, 0.52, 0.53, 0.54, 0.55)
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
    print("=" * 95)
    print("USD/JPY 12-YEAR 5-TIER HYBRID: REFINED PARAMETER OPTIMIZATION")
    print("=" * 95)

    data_path = PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet"
    bundle_path = PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib"

    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(bundle_path)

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

    d1_ema200_arr = df["d1_ema200"].values
    dist_d1_ema200_atr_arr = df["dist_d1_ema200_atr"].values

    def run_sim(
        setups_list,
        m1_thresh=0.50,
        use_d1_shield=False,
        shield_buf=1.0,
        hr_start=7,
        hr_end=17,
        skip_hr8=True,
        sl_mult=1.5,
        tp_mult=4.5,
        max_hold=32
    ):
        trades = []
        last_exit = -1

        for i in range(100, N - 1):
            if i <= last_exit: continue
            hr = hours[i]; dow = dows[i]

            if not (hr_start <= hr <= hr_end): continue
            if skip_hr8 and hr == 8: continue

            # Sunday blackout
            if dow == 6: continue
            if dow == 0 and hr < 0: continue
            # Friday auto-liquidation (stop new entries at 15:00 UTC)
            if dow == 4 and hr >= 15: continue

            p_st = prev_states[i]
            c_st = states[i]

            sig = None; s_name = None

            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"
            elif p_st == "BULL_BEAR_BEAR_BEAR" and c_st == "BULL_BEAR_BEAR_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BEAR"
            elif p_st == "BEAR_BULL_BULL_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BULL"
            elif p_st == "BULL_BEAR_BULL_BEAR" and c_st == "BULL_BEAR_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BEAR_BULL"
            elif p_st == "BEAR_BULL_BEAR_BULL" and c_st == "BEAR_BULL_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BULL_BEAR"

            if sig is None or s_name not in setups_list: continue

            if use_d1_shield:
                dist_atr = dist_d1_ema200_atr_arr[i]
                price = closes[i]
                d1_ema = d1_ema200_arr[i]
                if sig == "BUY" and price < d1_ema and dist_atr >= -shield_buf:
                    continue
                elif sig == "SELL" and price > d1_ema and dist_atr <= shield_buf:
                    continue

            # M1 Filter
            m1_val = p_m1_arr[i]
            if m1_thresh is not None:
                if sig == "BUY" and m1_val < m1_thresh: continue
                if sig == "SELL" and m1_val > (1.0 - m1_thresh): continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = sl_mult * atr_p / 100.0
            tp_dist = tp_mult * atr_p / 100.0

            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None; exit_idx = None

            for k in range(i + 1, min(i + 1 + max_hold, N)):
                # Friday Auto-Liquidation: 3:45 PM NY Time
                if dows[k] == 4 and hours[k] >= 19:
                    exit_p = closes[k]; exit_idx = k; break
                if sig == "BUY":
                    if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
                else:
                    if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break

            if exit_p is None:
                exit_idx = min(i + max_hold, N - 1); exit_p = closes[exit_idx]

            pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
            risk_pips = sl_mult * atr_p
            pnl_r = pnl_pips / risk_pips
            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

            trades.append({
                "entry_time": entry_dt,
                "is_oos": is_oos,
                "setup": s_name,
                "side": sig,
                "pnl_r": pnl_r,
                "is_win": 1 if pnl_r > 0 else 0
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        if len(tdf) == 0:
            return {"trades": 0, "wr": 0, "pf": 0, "net_r": 0, "max_dd": 0, "oos_r": 0, "oos_pf": 0, "oos_wr": 0}
        n = len(tdf)
        wins = tdf[tdf["pnl_r"] > 0]
        losses = tdf[tdf["pnl_r"] <= 0]
        wr = len(wins) / n
        pf = (wins["pnl_r"].sum() / abs(losses["pnl_r"].sum())) if len(losses) > 0 else 999.0
        net_r = tdf["pnl_r"].sum()
        cum = tdf["pnl_r"].cumsum()
        max_dd = (cum.cummax() - cum).max()

        oos = tdf[tdf["is_oos"]]
        oos_w = oos[oos["pnl_r"] > 0]
        oos_l = oos[oos["pnl_r"] <= 0]
        oos_wr = len(oos_w) / len(oos) if len(oos) > 0 else 0
        oos_pf = (oos_w["pnl_r"].sum() / abs(oos_l["pnl_r"].sum())) if len(oos_l) > 0 else 999.0
        oos_r = oos["pnl_r"].sum()

        return {
            "trades": n, "wr": wr, "pf": pf, "net_r": net_r, "max_dd": max_dd,
            "oos_trd": len(oos), "oos_wr": oos_wr, "oos_pf": oos_pf, "oos_r": oos_r
        }

    elite4 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BULL_BULL_BEAR", "BEAR_BEAR_BULL"]
    elite3 = ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BEAR_BEAR_BULL"]  # pruned BULL_BULL_BEAR

    print("\n--- TEST 1: SETUP PRUNING (ELITE 4 vs ELITE 3) WITH M1 >= 0.50 ---")
    for name, s_list in [("Symmetric Elite 4", elite4), ("Asymmetric Elite 3 (No BULL_BULL_BEAR)", elite3)]:
        res = run_sim(s_list, m1_thresh=0.50, use_d1_shield=True)
        print(f"{name:<35} | 12Y: {res['trades']} Trd | WR: {res['wr']:.1%} | PF: {res['pf']:.2f} | Net R: {res['net_r']:+.1f} | DD: {res['max_dd']:.1f} R | OOS: {res['oos_r']:+.1f} R (PF {res['oos_pf']:.2f})")

    print("\n--- TEST 2: SESSION WINDOW ANALYSIS UNDER M1 FILTER (ELITE 4) ---")
    sessions = [
        ("London + NY (07-17 UTC, skip 8)", 7, 17, True),
        ("London + NY (07-17 UTC, all hrs)", 7, 17, False),
        ("Global (00-21 UTC)", 0, 21, False),
        ("Tokyo + London + NY (01-18 UTC)", 1, 18, False),
        ("Tokyo Session Only (00-09 UTC)", 0, 9, False),
    ]
    for label, h_s, h_e, sk8 in sessions:
        res = run_sim(elite4, m1_thresh=0.50, use_d1_shield=True, hr_start=h_s, hr_end=h_e, skip_hr8=sk8)
        print(f"{label:<35} | 12Y: {res['trades']} Trd | WR: {res['wr']:.1%} | PF: {res['pf']:.2f} | Net R: {res['net_r']:+.1f} | DD: {res['max_dd']:.1f} R | OOS: {res['oos_r']:+.1f} R (PF {res['oos_pf']:.2f})")

    print("\n--- TEST 3: D1 200 EMA SHIELD ON/OFF WITH M1 FILTER ---")
    for shield_state, b_val in [(False, 0.0), (True, 0.5), (True, 1.0), (True, 1.5)]:
        label = "Shield OFF" if not shield_state else f"Shield ON ({b_val} ATR)"
        res = run_sim(elite4, m1_thresh=0.50, use_d1_shield=shield_state, shield_buf=b_val)
        print(f"{label:<35} | 12Y: {res['trades']} Trd | WR: {res['wr']:.1%} | PF: {res['pf']:.2f} | Net R: {res['net_r']:+.1f} | DD: {res['max_dd']:.1f} R | OOS: {res['oos_r']:+.1f} R (PF {res['oos_pf']:.2f})")

    print("\n--- TEST 4: FINE-GRAINED M1 THRESHOLD SWEEP (ELITE 4) ---")
    for m1_t in [0.45, 0.48, 0.50, 0.51, 0.52, 0.53, 0.54, 0.55]:
        res = run_sim(elite4, m1_thresh=m1_t, use_d1_shield=False)
        print(f"M1 Threshold >= {m1_t:<4.2f}                   | 12Y: {res['trades']} Trd | WR: {res['wr']:.1%} | PF: {res['pf']:.2f} | Net R: {res['net_r']:+.1f} | DD: {res['max_dd']:.1f} R | OOS: {res['oos_r']:+.1f} R (PF {res['oos_pf']:.2f})")

    print("=" * 95)

if __name__ == "__main__":
    main()
