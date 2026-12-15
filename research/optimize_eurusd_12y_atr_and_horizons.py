"""
EUR/USD 12-YEAR ATR & HORIZON SENSITIVITY MATRIX (2014-2026)
============================================================
Benchmarks ATR multiples and hold horizons for the EUR/USD 5-Tier Hybrid Engine:
- SL 1.5x / TP 4.5x (1:3.0 RR)
- SL 2.0x / TP 6.0x (1:3.0 RR)
- SL 2.5x / TP 7.5x (1:3.0 RR)
- SL 1.5x / TP 3.0x (1:2.0 RR)
- SL 1.85x / TP 3.7x (1:2.0 RR)
- Max hold bars: 32 (8h), 48 (12h), 80 (20h)
"""

import sys
import os
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "15m_system") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "15m_system"))

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import joblib
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from analysis.simulation_engine import compute_ml_probabilities

data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_12y_mtf_features.parquet"
bundle_path = PROJECT_ROOT / "research" / "models" / "EURUSD_MTF_5TIER_12Y_models.joblib"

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
df["p_m1"] = compute_ml_probabilities(raw_m15, "EURUSD", "M15")

N = len(df)
times = df["time"].values
opens = df["open"].values
highs = df["high"].values
lows = df["low"].values
closes = df["close"].values
atrs = (df["atr_15"].values * 10000.0)
hours = df["time"].dt.hour.values
dows = df["time"].dt.dayofweek.values
states = df["state"].values
prev_states = df["prev_state"].values
p_m1_arr = df["p_m1"].values

def eval_config(sl_mult, tp_mult, max_hold, m1_mode="agree"):
    trades = []
    last_exit = -1
    for i in range(100, N - 1):
        if i <= last_exit: continue
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17) or hr == 8: continue
        if dow == 0 and hr < 7: continue
        if dow == 4 and hr >= 15: continue

        p_st = prev_states[i]; c_st = states[i]
        sig = None; s_name = None

        if p_st == "BULL_BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL_BULL": sig = "BUY"; s_name = "BULL_BULL_BULL"
        elif p_st == "BEAR_BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BEAR"
        elif p_st == "BULL_BULL_BEAR_BEAR" and c_st == "BULL_BULL_BEAR_BULL": sig = "BUY"; s_name = "BULL_BULL_BEAR"
        elif p_st == "BEAR_BEAR_BULL_BULL" and c_st == "BEAR_BEAR_BULL_BEAR": sig = "SELL"; s_name = "BEAR_BEAR_BULL"

        if sig is None: continue

        m1_val = p_m1_arr[i]
        if m1_mode == "agree":
            if sig == "BUY" and m1_val < 0.50: continue
            if sig == "SELL" and m1_val > 0.50: continue
        elif m1_mode == "sniper_52":
            if sig == "BUY" and m1_val < 0.52: continue
            if sig == "SELL" and m1_val > 0.48: continue

        entry_p = opens[i + 1]
        atr_p = atrs[i] if atrs[i] > 3.0 else 10.0
        sl_p = entry_p - (sl_mult * atr_p / 10000.0) if sig == "BUY" else entry_p + (sl_mult * atr_p / 10000.0)
        tp_p = entry_p + (tp_mult * atr_p / 10000.0) if sig == "BUY" else entry_p - (tp_mult * atr_p / 10000.0)

        exit_p = None; exit_idx = None
        for k in range(i + 1, min(i + 1 + max_hold, N)):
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

        pnl_pips = (exit_p - entry_p) * 10000.0 if sig == "BUY" else (entry_p - exit_p) * 10000.0
        risk_pips = sl_mult * atr_p
        pnl_r = pnl_pips / risk_pips
        pnl_dollar = pnl_r * 100.0
        entry_dt = pd.to_datetime(times[i + 1], utc=True)
        is_oos = (entry_dt >= pd.Timestamp("2022-01-01", tz="UTC"))

        trades.append({
            "entry_time": entry_dt,
            "year": entry_dt.year,
            "is_oos": is_oos,
            "pnl_r": pnl_r,
            "pnl_dollar": pnl_dollar,
            "is_win": 1 if pnl_r > 0 else 0
        })
        last_exit = exit_idx + 1

    tdf = pd.DataFrame(trades)
    if len(tdf) == 0: return None
    total = len(tdf)
    w = len(tdf[tdf["is_win"] == 1])
    wr = w / total * 100.0
    gw = tdf[tdf["pnl_r"] > 0]["pnl_r"].sum()
    gl = abs(tdf[tdf["pnl_r"] < 0]["pnl_r"].sum())
    pf = gw / gl if gl > 0 else 999.0
    net_r = tdf["pnl_r"].sum()
    net_d = tdf["pnl_dollar"].sum()

    tdf["cum"] = tdf["pnl_dollar"].cumsum()
    tdf["peak"] = (10000.0 + tdf["cum"]).cummax()
    dd_pct = abs(((10000.0 + tdf["cum"] - tdf["peak"]) / tdf["peak"]).min()) * 100.0

    oos = tdf[tdf["is_oos"] == True]
    oos_w = len(oos[oos["is_win"] == 1])
    oos_wr = oos_w / len(oos) * 100.0 if len(oos) > 0 else 0
    oos_gw = oos[oos["pnl_r"] > 0]["pnl_r"].sum()
    oos_gl = abs(oos[oos["pnl_r"] < 0]["pnl_r"].sum())
    oos_pf = oos_gw / oos_gl if oos_gl > 0 else 999.0
    oos_r = oos["pnl_r"].sum()

    return {
        "trades": total, "wr": wr, "pf": pf, "net_r": net_r, "net_d": net_d, "dd_pct": dd_pct,
        "oos_tr": len(oos), "oos_wr": oos_wr, "oos_pf": oos_pf, "oos_r": oos_r
    }

print("=" * 115)
print(f"{'SL x TP Multipliers':<20} | {'Max Hold':<9} | {'M1 Mode':<10} | {'12Y Tr':<7} | {'12Y WR':<7} | {'12Y PF':<7} | {'12Y Net R':<10} | {'OOS WR':<7} | {'OOS PF':<7} | {'OOS Net R':<10} | {'Max DD':<7}")
print("-" * 115)

configs = [
    (2.5, 7.5, 80, "none"),
    (2.5, 7.5, 80, "agree"),
    (2.5, 7.5, 80, "sniper_52"),
    (2.0, 6.0, 64, "agree"),
    (2.0, 6.0, 48, "agree"),
    (1.5, 4.5, 48, "agree"),
    (1.5, 4.5, 32, "agree"),
    (1.85, 3.7, 48, "agree"),
    (1.5, 3.0, 32, "agree"),
]

for sl, tp, mh, m1_m in configs:
    res = eval_config(sl, tp, mh, m1_m)
    if res:
        tag = f"{sl:.2f}x / {tp:.2f}x"
        print(f"{tag:<20} | {mh:<9} | {m1_m:<10} | {res['trades']:<7} | {res['wr']:<5.1f}% | {res['pf']:<5.2f} | {res['net_r']:+8.1f} R | {res['oos_wr']:<5.1f}% | {res['oos_pf']:<5.2f} | {res['oos_r']:+8.1f} R | -{res['dd_pct']:<5.1f}%")
