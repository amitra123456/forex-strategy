"""
EUR/USD: Benchmark SM1 Swing Sweeps with Pro-Trend Overlays & Calibrated Geometry
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from research.train_and_prune_sm_models import compute_clean_sm_features

bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_SM_models_research.joblib")
clf_sm1 = bundle["sm1_model"]
clf_sm3 = bundle["sm3_model"]
sm1_cols = bundle["sm1_features"]
sm3_cols = bundle["sm3_features"]

df_raw = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "eurusd_mtf_features.parquet")
df = compute_clean_sm_features(df_raw)

sniper_bundle = joblib.load(PROJECT_ROOT / "research" / "models" / "EURUSD_Stationary_Sniper_models_research.joblib")
df_raw["brent_ret_1d"] = df_raw["brent"].pct_change(96).fillna(0.0)
df_raw["brent_ret_5d"] = df_raw["brent"].pct_change(480).fillna(0.0)
df_raw["spx_ret_1d"] = df_raw["spx"].pct_change(96).fillna(0.0)
df_raw["spx_ret_5d"] = df_raw["spx"].pct_change(480).fillna(0.0)
df_raw["dxy_ret_1d"] = df_raw["dxy"].pct_change(96).fillna(0.0)
df_raw["dxy_ret_5d"] = df_raw["dxy"].pct_change(480).fillna(0.0)
df_raw["us10y_diff_1d"] = df_raw["ust10y"].diff(96).fillna(0.0)
df_raw["us10y_diff_5d"] = df_raw["ust10y"].diff(480).fillna(0.0)

df["p_h4"] = sniper_bundle["clf_h4"].predict_proba(df_raw[sniper_bundle["h4_features"]])[:, 1]
df["p_h1"] = sniper_bundle["clf_h1"].predict_proba(df_raw[sniper_bundle["h1_features"]])[:, 1]
df["p_d1"] = sniper_bundle["clf_d1"].predict_proba(df_raw[sniper_bundle["d1_features"]])[:, 1]

oos_start = 70500
df_oos = df.iloc[oos_start:].copy().reset_index(drop=True)

p_sm1 = clf_sm1.predict_proba(df_oos[sm1_cols])
p_sm3 = clf_sm3.predict_proba(df_oos[sm3_cols])[:, 1]
p_h4 = df_oos["p_h4"].values
p_h1 = df_oos["p_h1"].values
p_d1 = df_oos["p_d1"].values

hours_oos = df_oos["time"].dt.hour.values
active_oos = (hours_oos >= 6) & (hours_oos < 18)

opens = df_oos["open"].values
highs = df_oos["high"].values
lows = df_oos["low"].values
closes = df_oos["close"].values
atrs = df_oos["atr_15"].values
n_oos = len(df_oos)
pip_mult = 10000.0
spread_val = 1.2 / pip_mult

def run_sim(sig_arr, sl_m=1.8, tp_m=2.5, hold=32):
    trades = []
    i = 0
    while i < n_oos - hold - 2:
        sig = sig_arr[i]
        if sig == 0:
            i += 1
            continue
        side = sig
        e_bar = i + 1
        p_open = opens[e_bar]
        cur_atr = atrs[i] if (atrs[i] > 0.0001 and not np.isnan(atrs[i])) else 0.00067
        sl_dist = sl_m * cur_atr
        tp_dist = tp_m * cur_atr
        mkt_entry = p_open + spread_val if side == 1 else p_open
        mkt_sl = mkt_entry - sl_dist if side == 1 else mkt_entry + sl_dist + spread_val
        mkt_tp = mkt_entry + tp_dist if side == 1 else mkt_entry - tp_dist + spread_val
        mkt_r = 0.0
        exit_bar = e_bar + hold
        for b in range(e_bar, min(e_bar + hold, n_oos)):
            cur_h = highs[b]; cur_l = lows[b]
            if side == 1:
                if cur_l <= mkt_sl: mkt_r = -1.0; exit_bar = b; break
                elif cur_h >= mkt_tp: mkt_r = tp_m / sl_m; exit_bar = b; break
            else:
                if (cur_h + spread_val) >= mkt_sl: mkt_r = -1.0; exit_bar = b; break
                elif (cur_l + spread_val) <= mkt_tp: mkt_r = tp_m / sl_m; exit_bar = b; break
        else:
            final_c = closes[exit_bar - 1]
            diff = (final_c - mkt_entry) if side == 1 else (mkt_entry - (final_c + spread_val))
            mkt_r = diff / sl_dist
        trades.append({"net_r": mkt_r, "win": 1 if mkt_r > 0 else 0})
        i = exit_bar + 1
    if not trades: return {"trades": 0, "wr": 0, "pf": 0, "net_r": 0, "max_dd": 0}
    tdf = pd.DataFrame(trades)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    return {"trades": len(tdf), "wr": wr, "pf": pf, "net_r": net_r, "max_dd": max_dd}

print("=" * 115)
print("EUR/USD: PRUNED SM1 SWINGS WITH PRO-TREND D1/H4 OVERLAYS & GEOMETRY")
print("=" * 115)

for t1 in [0.20, 0.25, 0.30]:
    for sl_m, tp_m in [(1.2, 1.7), (1.8, 2.5), (2.0, 2.5), (2.5, 2.5)]:
        l_sig = (df_oos["is_long_sweep"] == 1) & (p_sm1[:, 1] >= t1) & (p_d1 >= 0.50) & (p_h4 >= 0.50) & active_oos
        s_sig = (df_oos["is_short_sweep"] == 1) & (p_sm1[:, 2] >= t1) & (p_d1 < 0.50) & (p_h4 < 0.50) & active_oos
        sig = np.zeros(n_oos, dtype=int)
        sig[l_sig] = 1; sig[s_sig] = -1
        res = run_sim(sig, sl_m=sl_m, tp_m=tp_m)
        t_cnt = res["trades"]
        wr_val = res["wr"]
        pf_val = res["pf"]
        nr_val = res["net_r"]
        dd_val = res["max_dd"]
        print(f"T_SM1={t1:.2f} | SL={sl_m:.1f}x TP={tp_m:.1f}x | Trades: {t_cnt:>4} | WR: {wr_val:>5.1f}% | PF: {pf_val:>5.2f} | Net R: {nr_val:>+6.2f}R | DD: {dd_val:>5.2f}R")
