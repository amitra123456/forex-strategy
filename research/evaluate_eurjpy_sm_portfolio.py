"""
EUR/JPY SM PORTFOLIO PERFORMANCE AUDIT
======================================
Evaluates the combined performance of the 3 SM champion engines:
  1. C4 Pullback Swing (8h Hold / 32 bars)
  2. C5 Expansion Swing (6h Hold / 24 bars)
  3. P3 Dual M1+SM1 Core Swing (4h Hold / 16 bars)
"""
import sys
from pathlib import Path
PROJECT_ROOT = Path(r"c:\Users\amitr\OneDrive\Documents\ANT_FOREX")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import pickle
import joblib

from research.retrain_all_eurjpy_zero_leakage import build_airtight_mtf_dataset, IS_SPLIT_DATE

MODELS_DIR = PROJECT_ROOT / "models" / "live"
RESEARCH_DIR = PROJECT_ROOT / "research" / "eurjpy"

def main():
    df, _ = build_airtight_mtf_dataset()
    mtf = joblib.load(MODELS_DIR / "EURJPY_MTF_models.joblib")
    df["p_d1"] = mtf["clf_d1"].predict_proba(df[mtf["d1_features"]].fillna(0.0).values)[:, 1]
    df["p_h4"] = mtf["clf_h4"].predict_proba(df[mtf["h4_features"]].fillna(0.0).values)[:, 1]
    df["p_h1"] = mtf["clf_h1"].predict_proba(df[mtf["h1_features"]].fillna(0.0).values)[:, 1]
    df["p_m15"] = mtf["clf_m15"].predict_proba(df[mtf["m15_features"]].fillna(0.0).values)[:, 1]

    m1_bundle = joblib.load(MODELS_DIR / "EURJPY_M1.joblib")
    df["p_m1"] = m1_bundle["model"].predict(df[m1_bundle["feature_cols"]].fillna(0.0).values)
    df["conviction_strength"] = abs(df["p_m1"] - 0.50)

    # Asian session metrics
    df["date"] = df["time"].dt.date
    tokyo_bars = df[df["time"].dt.hour < 7]
    tokyo_ranges = tokyo_bars.groupby("date").agg(tokyo_high=("high", "max"), tokyo_low=("low", "min"))
    tokyo_ranges["tokyo_range_pips"] = (tokyo_ranges["tokyo_high"] - tokyo_ranges["tokyo_low"]) * 100.0
    df = df.merge(tokyo_ranges, on="date", how="left")
    df["tokyo_high"] = df["tokyo_high"].ffill().bfill()
    df["tokyo_low"] = df["tokyo_low"].ffill().bfill()
    df["tokyo_range_pips"] = df["tokyo_range_pips"].ffill().bfill()
    df["asian_compressed"] = np.where((df["tokyo_range_pips"] >= 20.0) & (df["tokyo_range_pips"] <= 75.0), 1, 0)

    rolling_high_20 = df["high"].rolling(20).max().shift(1)
    rolling_low_20 = df["low"].rolling(20).min().shift(1)
    df["sweep_high_reject"] = ((df["high"] > rolling_high_20) & (df["close"] < rolling_high_20) & (df["upper_wick_ratio"] >= 0.20)).astype(int)
    df["sweep_low_reject"] = ((df["low"] < rolling_low_20) & (df["close"] > rolling_low_20) & (df["lower_wick_ratio"] >= 0.20)).astype(int)

    clf_l = pickle.load(open(MODELS_DIR / "EURJPY_SM1_LONG.pkl", "rb"))
    clf_s = pickle.load(open(MODELS_DIR / "EURJPY_SM1_SHORT.pkl", "rb"))
    cfg = pickle.load(open(MODELS_DIR / "EURJPY_SM1_config.pkl", "rb"))
    sm3_b = joblib.load(MODELS_DIR / "EURJPY_SM3.joblib")
    feats = cfg["sm1_features"]

    df["p_sm1_l"] = clf_l.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm1_s"] = clf_s.predict_proba(df[feats].fillna(0.0).values)[:, 1]
    df["p_sm3"] = sm3_b["model"].predict_proba(df[feats].fillna(0.0).values)[:, 1]

    hours = df["time"].dt.hour
    smask = hours.isin([0, 2, 3])
    m15_turn_l = (df["p_m15"].shift(1) < 0.50) & (df["p_m15"] >= 0.50)
    m15_turn_s = (df["p_m15"].shift(1) >= 0.50) & (df["p_m15"] < 0.50)

    # 1. C4 Tokyo Pullback Swing (8h Hold)
    c4_l = smask & (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.45) & (df["p_sm3"] >= 0.50)
    c4_s = smask & (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.45) & (df["p_sm3"] >= 0.50)

    # 2. C5 Tokyo Expansion Swing (6h Hold)
    c5_l = smask & (df["p_d1"] < 0.50) & (df["p_h4"] >= 0.50) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.52) & (df["p_sm3"] >= 0.45)
    c5_s = smask & (df["p_d1"] >= 0.50) & (df["p_h4"] < 0.50) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.52) & (df["p_sm3"] >= 0.45)

    # 3. P3 Dual M1 + SM1 Core Swing (4h Hold)
    p3_l = smask & (df["p_m1"] >= 0.55) & (df["p_h1"] >= 0.50) & m15_turn_l & (df["p_sm1_l"] >= 0.58) & (df["p_sm3"] >= 0.50)
    p3_s = smask & (df["p_m1"] <= 0.45) & (df["p_h1"] < 0.50) & m15_turn_s & (df["p_sm1_s"] >= 0.58) & (df["p_sm3"] >= 0.50)

    PIP_MULT = 100.0
    SPREAD_VAL = 1.2 / PIP_MULT

    setups = [
        ("C4_PULLBACK_SWING_8H", c4_l, c4_s, 2.0, 3.5, 32),
        ("C5_EXPANSION_SWING_6H", c5_l, c5_s, 2.2, 3.2, 24),
        ("P3_CORE_SWING_4H", p3_l, p3_s, 1.8, 2.8, 16)
    ]

    all_trades = []
    n = len(df)
    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    times = pd.to_datetime(df["time"], utc=True)

    for sname, l_mask, s_mask, sl_m, tp_m, mh in setups:
        sig = np.zeros(n, dtype=int)
        sig[l_mask.values] = 1
        sig[s_mask.values] = -1
        i = 0
        while i < n - mh - 2:
            if sig[i] == 0:
                i += 1
                continue
            side = sig[i]
            e = i + 1
            p_open = opens[e]
            cur_atr = atrs[e]
            sl_d = sl_m * cur_atr
            tp_d = tp_m * cur_atr

            if side == 1:
                entry_p = p_open + SPREAD_VAL
                sl_p = entry_p - sl_d
                tp_p = entry_p + tp_d
            else:
                entry_p = p_open
                sl_p = entry_p + sl_d + SPREAD_VAL
                tp_p = entry_p - tp_d + SPREAD_VAL

            hit_tp = False
            hit_sl = False
            exit_bar = e + mh

            for b in range(e, min(e + mh, n)):
                if side == 1:
                    if lows[b] <= sl_p:
                        exit_p = sl_p; exit_bar = b; hit_sl = True; break
                    elif highs[b] >= tp_p:
                        exit_p = tp_p; exit_bar = b; hit_tp = True; break
                else:
                    if (highs[b] + SPREAD_VAL) >= sl_p:
                        exit_p = sl_p; exit_bar = b; hit_sl = True; break
                    elif (lows[b] + SPREAD_VAL) <= tp_p:
                        exit_p = tp_p; exit_bar = b; hit_tp = True; break

            if not (hit_tp or hit_sl):
                exit_p = closes[exit_bar - 1]

            net_pips = (exit_p - entry_p) * PIP_MULT if side == 1 else (entry_p - (exit_p + SPREAD_VAL)) * PIP_MULT
            r_mult = net_pips / (sl_d * PIP_MULT)

            all_trades.append({
                "setup": sname,
                "entry_time": times.iloc[e],
                "exit_time": times.iloc[exit_bar],
                "side": "BUY" if side == 1 else "SELL",
                "net_pips": round(net_pips, 2),
                "r": round(r_mult, 3),
                "win": 1 if net_pips > 0 else 0,
                "exit_reason": "TAKE_PROFIT" if hit_tp else ("STOP_LOSS" if hit_sl else "EXPIRY")
            })
            i = exit_bar + 1

    tdf = pd.DataFrame(all_trades).sort_values(by="entry_time").reset_index(drop=True)
    tdf["is_oos"] = np.where(tdf["entry_time"] < IS_SPLIT_DATE, "IS", "OOS")

    print("\n" + "=" * 95)
    print("EUR/JPY COMBINED TRIPLE-SWING PORTFOLIO PERFORMANCE")
    print("=" * 95)

    for period in ["IS", "OOS", "FULL"]:
        sub = tdf if period == "FULL" else tdf[tdf["is_oos"] == period]
        gw = sub[sub["net_pips"] > 0]["net_pips"].sum()
        gl = abs(sub[sub["net_pips"] < 0]["net_pips"].sum())
        pf = round(gw / (gl + 1e-9), 2)
        wr = round(sub["win"].mean() * 100, 1)
        tot_pips = round(sub["net_pips"].sum(), 1)
        tot_r = round(sub["r"].sum(), 1)
        cum = sub["net_pips"].cumsum()
        dd = round(float((cum.cummax() - cum).max()), 1)
        print(f"{period:4s}: {len(sub):3d} trades | {wr:.1f}% WR | Profit Factor: {pf:.2f} | Net: {tot_pips:+8.1f}p | R: {tot_r:+6.1f}R | MaxDD: {dd:.1f}p")

    print("\nBreakdown by Setup:")
    for sname in ["C4_PULLBACK_SWING_8H", "C5_EXPANSION_SWING_6H", "P3_CORE_SWING_4H"]:
        sub_s = tdf[tdf["setup"] == sname]
        is_s = sub_s[sub_s["is_oos"] == "IS"]
        oos_s = sub_s[sub_s["is_oos"] == "OOS"]

        pf_is = round(is_s[is_s["net_pips"] > 0]["net_pips"].sum() / (abs(is_s[is_s["net_pips"] < 0]["net_pips"].sum()) + 1e-9), 2)
        pf_oos = round(oos_s[oos_s["net_pips"] > 0]["net_pips"].sum() / (abs(oos_s[oos_s["net_pips"] < 0]["net_pips"].sum()) + 1e-9), 2)
        pf_full = round(sub_s[sub_s["net_pips"] > 0]["net_pips"].sum() / (abs(sub_s[sub_s["net_pips"] < 0]["net_pips"].sum()) + 1e-9), 2)

        print(f"  * {sname}:")
        print(f"      IS:   {len(is_s):2d} tr | {is_s['win'].mean()*100:.1f}% WR | PF {pf_is:.2f} | Net: {is_s['net_pips'].sum():+7.1f}p")
        print(f"      OOS:  {len(oos_s):2d} tr | {oos_s['win'].mean()*100:.1f}% WR | PF {pf_oos:.2f} | Net: {oos_s['net_pips'].sum():+7.1f}p")
        print(f"      Full: {len(sub_s):2d} tr | {sub_s['win'].mean()*100:.1f}% WR | PF {pf_full:.2f} | Net: {sub_s['net_pips'].sum():+7.1f}p\n")

    tdf.to_csv(RESEARCH_DIR / "eurjpy_sm_triple_swing_portfolio_trades.csv", index=False)
    print(f"[OK] Saved portfolio trades to {RESEARCH_DIR / 'eurjpy_sm_triple_swing_portfolio_trades.csv'}")

if __name__ == "__main__":
    main()
