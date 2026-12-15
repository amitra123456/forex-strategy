"""
XAU/USD Geometry Sensitivity Laboratory (Under M1 >= 0.46 & M3 >= P50)
======================================================================
Tests various SL and TP combinations (and hold horizons) for the Champion
Gold model bundle to discover optimal risk-reward geometry.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10.0      # $0.10 per pip ($1.00 move = 10 pips)
SPREAD_VAL = 0.25    # Institutional spread on Gold ($0.25 = 2.5 pips)

def run_geometry_sweep():
    print("Loading bundle and dataset...")
    bundle = joblib.load(PROJECT_ROOT / "models" / "xauusd_champion_bundle.joblib")
    clf_m1 = bundle["m1_model"]
    clf_m3 = bundle["m3_model"]
    m1_fcols = bundle["m1_features"]
    m3_fcols = bundle["m3_features"]
    m3_thresh = bundle["m3_median_threshold"]
    elite_setups = set(bundle["elite_setups"])

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

    # MTF states
    df["d1_bull"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull"] = df["h1_norm_ema_spread_20_50"] > 0
    df["state_3tier"] = (
        np.where(df["d1_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h4_bull"], "BULL", "BEAR") + "_" +
        np.where(df["h1_bull"], "BULL", "BEAR")
    )
    df["prev_state_3tier"] = df["state_3tier"].shift(1)

    c_arr = df["close"].values
    o_arr = df["open"].values
    h_arr = df["high"].values
    l_arr = df["low"].values
    atr_arr = df["atr_15"].values
    hours = df["time"].dt.hour.values
    dows = df["time"].dt.dayofweek.values
    st_arr = df["state_3tier"].values
    pst_arr = df["prev_state_3tier"].values
    times = df["time"].values

    # Pre-calculate M1 and M3
    p_m1 = clf_m1.predict_proba(df[m1_fcols].values)[:, 1]
    m1_conv = np.abs(p_m1 - 0.50)
    df["p_m1"] = p_m1
    df["m1_conviction"] = m1_conv
    p_m3 = clf_m3.predict_proba(df[m3_fcols].values)[:, 1]

    elite_map = {
        "BEAR_BULL_BEAR -> BEAR_BULL_BULL": "SELL",
        "BEAR_BEAR_BULL -> BEAR_BULL_BULL": "SELL",
        "BEAR_BULL_BEAR -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BULL_BULL": "BUY",
        "BEAR_BEAR_BULL -> BEAR_BEAR_BEAR": "SELL",
        "BULL_BULL_BULL -> BULL_BULL_BEAR": "SELL",
        "BULL_BULL_BEAR -> BULL_BEAR_BEAR": "BUY",
        "BEAR_BEAR_BEAR -> BEAR_BEAR_BULL": "SELL"
    }

    # Extract valid gated signals
    gated_signals = []
    for i in range(100, N - 35):
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 19): continue

        p_st = pst_arr[i]; c_st = st_arr[i]
        t_key = f"{p_st} -> {c_st}"
        if t_key not in elite_map: continue

        sig = elite_map[t_key]
        raw_p = p_m1[i]
        dir_p = raw_p if sig == "BUY" else (1.0 - raw_p)

        # Gate check: M1 >= 0.46, M3 >= Median
        if dir_p < 0.46: continue
        if p_m3[i] < m3_thresh: continue

        size = float(np.clip(1.0 + 5.0 * (dir_p - 0.50), 0.3, 1.5))
        gated_signals.append((i, sig, t_key, dir_p, size))

    print(f"Total Gated Signals (M1 >= 0.46, M3 >= Median): {len(gated_signals)} ({sum(1 for idx, _, _, _, _ in gated_signals if test_mask[idx])} in OOS)")

    # Grid of geometries
    sl_options = [1.0, 1.2, 1.5, 1.8, 2.0]
    tp_options = [1.5, 2.0, 2.5, 3.0, 3.5]
    horizon_options = [16, 24, 32]

    results = []
    for h_bars in horizon_options:
        for sl_m in sl_options:
            for tp_m in tp_options:
                trades = []
                last_exit = -1

                for i, sig, t_key, dir_p, size in gated_signals:
                    if i <= last_exit: continue
                    e_bar = i + 1
                    cur_atr = atr_arr[i] if atr_arr[i] > 0.5 else 1.5
                    sl_dist = sl_m * cur_atr
                    tp_dist = tp_m * cur_atr
                    p_open = o_arr[e_bar]
                    entry_p = p_open + SPREAD_VAL if sig == "BUY" else p_open
                    sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
                    tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

                    exit_idx = None
                    unscaled_r = 0.0

                    for k in range(e_bar, min(e_bar + h_bars, N)):
                        cur_h = h_arr[k]; cur_l = l_arr[k]
                        if dows[k] == 4 and hours[k] >= 19:
                            diff = (c_arr[k] - entry_p) if sig == "BUY" else (entry_p - (c_arr[k] + SPREAD_VAL))
                            unscaled_r = diff / sl_dist; exit_idx = k; break
                        if sig == "BUY":
                            if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                            elif cur_h >= tp_p: unscaled_r = tp_m / sl_m; exit_idx = k; break
                        else:
                            if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                            elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_m / sl_m; exit_idx = k; break
                    else:
                        exit_idx = min(e_bar + h_bars - 1, N - 1)
                        diff = (c_arr[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c_arr[exit_idx] + SPREAD_VAL))
                        unscaled_r = diff / sl_dist

                    trades.append({
                        "net_r": unscaled_r * size,
                        "is_oos": test_mask[e_bar]
                    })
                    last_exit = exit_idx

                tdf = pd.DataFrame(trades)
                if len(tdf) > 0:
                    oos = tdf[tdf["is_oos"]]
                    wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
                    lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
                    wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
                    pfo = wo / lo if lo > 0 else 99.0
                    net_o = oos["net_r"].sum() if len(oos) > 0 else 0
                    co = oos["net_r"].cumsum() if len(oos) > 0 else pd.Series([0])
                    ddo = (co.cummax() - co).max() if len(oos) > 0 else 0

                    w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
                    l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
                    wr12 = (tdf["net_r"] > 0).mean() * 100.0
                    pf12 = w12 / l12 if l12 > 0 else 99.0
                    net_12 = tdf["net_r"].sum()
                    c12 = tdf["net_r"].cumsum()
                    dd12 = (c12.cummax() - c12).max()
                else:
                    pfo = net_o = wro = ddo = pf12 = net_12 = wr12 = dd12 = 0.0
                    oos = []

                results.append({
                    "Horizon_Bars": h_bars,
                    "SL_Mult": sl_m,
                    "TP_Mult": tp_m,
                    "RR_Ratio": round(tp_m / sl_m, 2),
                    "OOS_Trades": len(oos),
                    "OOS_Net_R": net_o,
                    "OOS_PF": pfo,
                    "OOS_WR": wro,
                    "OOS_DD": ddo,
                    "12Y_Net_R": net_12,
                    "12Y_PF": pf12,
                    "12Y_DD": dd12
                })

    res_df = pd.DataFrame(results)
    res_df.sort_values(by=["OOS_PF", "OOS_Net_R"], ascending=False, inplace=True)
    res_df.reset_index(drop=True, inplace=True)

    print("\n" + "=" * 120)
    print("TOP 15 RISK-REWARD GEOMETRIES (M1 >= 0.46 & M3 >= Median)")
    print("=" * 120)
    print(f"{'Horizon':<8} | {'SL':<5} | {'TP':<5} | {'R:R':<5} | {'OOS Trds':<9} | {'OOS Net R':<10} | {'OOS PF':<7} | {'OOS WR':<7} | {'12Y Net R':<10} | {'12Y PF':<7} | {'12Y DD'}")
    print("-" * 120)
    for _, r in res_df.head(15).iterrows():
        print(f"{int(r['Horizon_Bars']):<4} bars | {r['SL_Mult']:<4.1f}x | {r['TP_Mult']:<4.1f}x | {r['RR_Ratio']:<5.2f} | {int(r['OOS_Trades']):<9d} | {r['OOS_Net_R']:<+10.1f} | {r['OOS_PF']:<7.2f} | {r['OOS_WR']:<6.1f}% | {r['12Y_Net_R']:<+10.1f} | {r['12Y_PF']:<7.2f} | {r['12Y_DD']:.1f}R")

    # Specific rows of interest (e.g. 1.5x SL / 2.5x TP across horizons)
    print("\n" + "=" * 120)
    print("COMPARISON OF KEY GEOMETRIES (24-BAR HORIZON)")
    print("=" * 120)
    sub24 = res_df[res_df["Horizon_Bars"] == 24].sort_values(by="OOS_PF", ascending=False)
    for _, r in sub24.head(10).iterrows():
        print(f"{int(r['Horizon_Bars']):<4} bars | {r['SL_Mult']:<4.1f}x | {r['TP_Mult']:<4.1f}x | {r['RR_Ratio']:<5.2f} | {int(r['OOS_Trades']):<9d} | {r['OOS_Net_R']:<+10.1f} | {r['OOS_PF']:<7.2f} | {r['OOS_WR']:<6.1f}% | {r['12Y_Net_R']:<+10.1f} | {r['12Y_PF']:<7.2f} | {r['12Y_DD']:.1f}R")

if __name__ == "__main__":
    run_geometry_sweep()
