"""
Compare M1 Conviction Bands: Baseline OOS (07-17 UTC) vs Trimmed OOS (07-16 UTC)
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
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdjpy_12y_mtf_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "USDJPY_MTF_5TIER_12Y_models.joblib")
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

    def sim(hr_end):
        trades = []
        last_exit = -1
        for i in range(100, N - 1):
            if i <= last_exit: continue
            hr = hours[i]; dow = dows[i]
            if not (7 <= hr <= hr_end): continue
            if dow == 6: continue
            if dow == 0 and hr < 0: continue
            if dow == 4 and hr >= 15: continue

            p_st = prev_states[i]; c_st = states[i]
            sig = None; s_name = None
            if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL":
                sig = "BUY"; s_name = "BULL_BULL_BULL"
            elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
            elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR":
                sig = "SELL"; s_name = "BEAR_BEAR_BULL"

            if sig is None or s_name not in ["BULL_BULL_BULL", "BEAR_BEAR_BEAR", "BEAR_BEAR_BULL"]: continue
            m1_val = p_m1_arr[i]
            if sig == "BUY" and m1_val < 0.52: continue
            if sig == "SELL" and m1_val > 0.48: continue

            entry_dt = pd.to_datetime(times[i + 1], utc=True)
            if entry_dt < pd.Timestamp("2022-01-01", tz="UTC"): continue

            entry_p = opens[i + 1]
            atr_p = atrs[i] if atrs[i] > 5.0 else 15.0
            sl_dist = 1.5 * atr_p / 100.0
            tp_dist = 4.5 * atr_p / 100.0
            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist

            exit_p = None; exit_idx = None
            for k in range(i + 1, min(i + 1 + 32, N)):
                if dows[k] == 4 and hours[k] >= 19:
                    exit_p = closes[k]; exit_idx = k; break
                if sig == "BUY":
                    if lows[k] <= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif highs[k] >= tp_p: exit_p = tp_p; exit_idx = k; break
                else:
                    if highs[k] >= sl_p: exit_p = sl_p; exit_idx = k; break
                    elif lows[k] <= tp_p: exit_p = tp_p; exit_idx = k; break
            if exit_p is None:
                exit_idx = min(i + 32, N - 1); exit_p = closes[exit_idx]

            pnl_pips = (exit_p - entry_p) * 100.0 if sig == "BUY" else (entry_p - exit_p) * 100.0
            pnl_r = pnl_pips / (1.5 * atr_p)
            conv = m1_val if sig == "BUY" else (1.0 - m1_val)
            trades.append({"pnl_r": pnl_r, "conv": conv, "hour": hr, "is_win": 1 if pnl_r > 0 else 0})
            last_exit = exit_idx
        return pd.DataFrame(trades)

    tdf_17 = sim(17)
    tdf_16 = sim(16)

    def print_bands(tdf, label):
        n_tot = len(tdf)
        tot_r = tdf["pnl_r"].sum()
        gw = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
        gl = abs(tdf[tdf["pnl_r"] <= 0]["pnl_r"].sum())
        tot_pf = gw / gl if gl > 0 else 999.0
        tot_wr = len(tdf[tdf["is_win"] == 1]) / n_tot if n_tot > 0 else 0
        print("=" * 80)
        print(f"{label}")
        print(f"Total Trades: {n_tot} | Win Rate: {tot_wr:.1%} | Net R: {tot_r:+.1f} R | PF: {tot_pf:.2f}")
        print("-" * 80)
        tdf["bin"] = pd.cut(tdf["conv"], bins=[0.519, 0.55, 0.60, 0.70, 1.01], labels=["Marginal (0.52 - 0.55)", "Solid (0.55 - 0.60)", "High (0.60 - 0.70)", "Elite (>0.70)"])
        for b_name, grp in tdf.groupby("bin"):
            n = len(grp)
            w = len(grp[grp["is_win"] == 1])
            wr = w / n if n > 0 else 0
            g_w = grp[grp["pnl_r"] > 0]["pnl_r"].sum()
            g_l = abs(grp[grp["pnl_r"] <= 0]["pnl_r"].sum())
            pf = g_w / g_l if g_l > 0 else 999.0
            net = grp["pnl_r"].sum()
            print(f"{b_name:<25} | {n:<5} Trd | WR: {wr:<6.1%} | Net R: {net:>+7.1f} R | PF: {pf:<5.2f}")

    print_bands(tdf_17, "CONFIG 1: BASELINE OOS (07:00 - 17:00 UTC)")
    print()
    print_bands(tdf_16, "CONFIG 2: OOS TRIMMED (07:00 - 16:30 UTC)")

    print("\n" + "=" * 80)
    print("WHERE DID THE 29 TRADES IN 17:00 UTC COME FROM?")
    print("=" * 80)
    tdf_h17 = tdf_17[tdf_17["hour"] == 17].copy()
    tdf_h17["bin"] = pd.cut(tdf_h17["conv"], bins=[0.519, 0.55, 0.60, 0.70, 1.01], labels=["Marginal (0.52 - 0.55)", "Solid (0.55 - 0.60)", "High (0.60 - 0.70)", "Elite (>0.70)"])
    for b_name, grp in tdf_h17.groupby("bin"):
        n = len(grp)
        w = len(grp[grp["is_win"] == 1])
        l = n - w
        net = grp["pnl_r"].sum()
        print(f"17:00 UTC in {b_name:<24}: {n} trades ({w} wins, {l} losses) | Net R: {net:>+6.1f} R")

if __name__ == "__main__":
    main()
