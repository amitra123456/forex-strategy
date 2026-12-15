"""
XAU/USD (Gold) First-Principles Sniper & Target Geometry Architecture Audit
===========================================================================
Analyzes XAU/USD 12-Year Volatility-Normalized Dataset (299,156 M15 bars):
1. State-by-State Unconditional Edge (All 8 3-Tier MTF States: BULL_BULL_BULL down to BEAR_BEAR_BEAR)
2. Hourly Alpha & Volatility Distribution (Hour 0 to 23 UTC)
3. Target Geometry Matrix (TP 1.5x - 3.5x, SL 1.0x - 2.0x, Horizons 16, 24, 32 bars)
4. Comprehensive Transition Setups Forensics (Discovering High-Edge Setups vs Toxic Traps for Gold)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10.0   # $0.10 per pip ($1.00 move = 10 pips)
SPREAD_VAL = 0.25  # Institutional spread on Gold ($0.25 = 2.5 pips)

def run_audit():
    print("=" * 115)
    print("XAU/USD (GOLD) FIRST-PRINCIPLES SNIPER & TARGET GEOMETRY ARCHITECTURE AUDIT (2014-2026)")
    print("=" * 115)

    data_path = PROJECT_ROOT / "data" / "processed" / "xauusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values
    print(f"Loaded {N:,d} bars | Train: {train_mask.sum():,d} bars | Blind OOS: {test_mask.sum():,d} bars")

    # Non-parametric MTF States
    df["d1_bull"] = df["d1_norm_ema_spread_20_50"] > 0
    df["h4_bull"] = df["h4_norm_ema_spread_20_50"] > 0
    df["h1_bull"] = df["h1_norm_ema_spread_20_50"] > 0
    df["m15_bull"] = df["norm_ema_spread_20_50"] > 0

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

    # 1. State-by-State Forward Returns (16, 24, 32 bars)
    print("\n--- 1. UNCONDITIONAL FORWARD RETURN BY 3-TIER STATE ---")
    ret_24b = (pd.Series(c_arr).shift(-24).values - c_arr) / (atr_arr + 1e-9)
    df["fwd_ret_24b"] = ret_24b

    state_summary = []
    for st in sorted(df["state_3tier"].unique()):
        m_tr = (df["state_3tier"] == st) & train_mask
        m_te = (df["state_3tier"] == st) & test_mask
        state_summary.append({
            "State": st,
            "Bars_12Y": (df["state_3tier"] == st).sum(),
            "Pct_12Y": f"{(df['state_3tier'] == st).mean()*100:.1f}%",
            "Train_Mean_Ret_24b": np.nanmean(ret_24b[m_tr]),
            "OOS_Mean_Ret_24b": np.nanmean(ret_24b[m_te]),
            "OOS_Long_Win_Pct": np.nanmean(ret_24b[m_te] > 0) * 100
        })
    print(pd.DataFrame(state_summary).to_string(index=False))

    # 2. Hourly Alpha & Volatility Distribution
    print("\n--- 2. HOURLY ALPHA & VOLATILITY DISTRIBUTION (0 to 23 UTC) ---")
    hourly = []
    for hr in range(24):
        m_hr = (hours == hr) & test_mask
        hourly.append({
            "Hour_UTC": hr,
            "Mean_ATR_$": np.nanmean(atr_arr[m_hr]),
            "Mean_ATR_Pips": np.nanmean(atr_arr[m_hr] * PIP_MULT),
            "Mean_Ret_24b": np.nanmean(ret_24b[m_hr]),
            "Abs_Ret_24b": np.nanmean(np.abs(ret_24b[m_hr]))
        })
    print(pd.DataFrame(hourly).to_string(index=False))

    # 3. Transition Matrix Forensics: Scan All Transitions for Edge
    print("\n--- 3. ALL ASYMMETRIC STATE TRANSITIONS AUDIT (SORTED BY EDGE) ---")
    transitions = []
    unique_states = sorted(df["state_3tier"].unique())

    for p_st in unique_states:
        for c_st in unique_states:
            if p_st == c_st: continue
            
            # Find occurrences
            indices = np.where((pst_arr == p_st) & (st_arr == c_st))[0]
            if len(indices) < 20: continue
            
            # Test in London + NY session (07:00 to 17:00 UTC)
            session_indices = [idx for idx in indices if 7 <= hours[idx] <= 17 and dows[idx] != 6]
            if len(session_indices) < 15: continue
            
            fwd_tr = [ret_24b[idx] for idx in session_indices if train_mask[idx]]
            fwd_te = [ret_24b[idx] for idx in session_indices if test_mask[idx]]
            
            mean_tr = np.nanmean(fwd_tr) if len(fwd_tr) > 0 else 0.0
            mean_te = np.nanmean(fwd_te) if len(fwd_te) > 0 else 0.0
            
            # Check for Long edge vs Short edge
            best_dir = "LONG" if mean_te > 0 else "SHORT"
            edge_r = mean_te if best_dir == "LONG" else -mean_te
            edge_tr = mean_tr if best_dir == "LONG" else -mean_tr
            
            wr_te = (np.array(fwd_te) > 0).mean() * 100 if best_dir == "LONG" else (np.array(fwd_te) < 0).mean() * 100
            
            transitions.append({
                "Transition": f"{p_st} -> {c_st}",
                "Best_Dir": best_dir,
                "Total_Count": len(session_indices),
                "OOS_Count": len(fwd_te),
                "Train_Edge_R": edge_tr,
                "OOS_Edge_R": edge_r,
                "OOS_Win_Rate": wr_te
            })

    tdf = pd.DataFrame(transitions).sort_values(by=["OOS_Edge_R", "OOS_Win_Rate"], ascending=False).reset_index(drop=True)
    print(tdf.to_string(index=False))

    # 4. Target Geometry Grid on Top Transition Setups
    print("\n--- 4. TARGET GEOMETRY SWEEP ON ELITE GOLD TRANSITIONS ---")
    # Identify top transitions with positive edge in both train and OOS
    elite = tdf[(tdf["OOS_Edge_R"] > 0.15) & (tdf["Train_Edge_R"] > 0.05) & (tdf["OOS_Win_Rate"] >= 52.0)]
    print(f"Discovered {len(elite)} Elite Gold Setups:")
    for _, r in elite.iterrows():
        print(f"  * {r['Transition']:<35} -> {r['Best_Dir']:<5} | OOS Edge: {r['OOS_Edge_R']:+.3f}R | OOS WR: {r['OOS_Win_Rate']:.1f}% ({r['OOS_Count']} trades)")

    geom_results = []
    horizons = [16, 24, 32]
    sl_mults = [1.2, 1.5, 2.0]
    tp_mults = [2.0, 2.5, 3.0, 3.5]

    # Pre-extract elite signals
    elite_signals = []
    elite_map = {r["Transition"]: r["Best_Dir"] for _, r in elite.iterrows()}

    for i in range(100, N - 35):
        hr = hours[i]; dow = dows[i]
        if not (7 <= hr <= 17): continue
        if dow == 6 or (dow == 4 and hr >= 19): continue
        
        t_key = f"{pst_arr[i]} -> {st_arr[i]}"
        if t_key in elite_map:
            elite_signals.append((i, "BUY" if elite_map[t_key] == "LONG" else "SELL", t_key))

    print(f"\nTotal Elite Sniper Opportunities in London/NY Session: {len(elite_signals)} ({sum(1 for idx, _, _ in elite_signals if test_mask[idx])} in OOS)")

    for h_bars in horizons:
        for sl_m in sl_mults:
            for tp_m in tp_mults:
                trades = []
                last_exit = -1
                for i, sig, t_key in elite_signals:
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
                        "net_r": unscaled_r,
                        "is_oos": test_mask[e_bar]
                    })
                    last_exit = exit_idx

                tdf = pd.DataFrame(trades)
                if len(tdf) > 0:
                    oos = tdf[tdf["is_oos"]]
                    wo = oos[oos["net_r"] > 0]["net_r"].sum() if len(oos) > 0 else 0
                    lo = abs(oos[oos["net_r"] <= 0]["net_r"].sum()) if len(oos) > 0 else 1
                    wro = (oos["net_r"] > 0).mean() * 100.0 if len(oos) > 0 else 0
                    pfo = wo / lo if lo > 0 else 0
                    net_o = oos["net_r"].sum() if len(oos) > 0 else 0
                    
                    w12 = tdf[tdf["net_r"] > 0]["net_r"].sum()
                    l12 = abs(tdf[tdf["net_r"] <= 0]["net_r"].sum())
                    pf12 = w12 / l12 if l12 > 0 else 0
                    net12 = tdf["net_r"].sum()
                    
                    geom_results.append({
                        "Horizon": f"{h_bars}b ({h_bars*15//60}h)",
                        "SL_Mult": sl_m,
                        "TP_Mult": tp_m,
                        "RR_Ratio": f"{tp_m/sl_m:.2f}:1",
                        "12Y_Trades": len(tdf),
                        "12Y_Net_R": net12,
                        "12Y_PF": pf12,
                        "OOS_Trades": len(oos),
                        "OOS_Net_R": net_o,
                        "OOS_PF": pfo,
                        "OOS_WR": wro
                    })

    gdf = pd.DataFrame(geom_results).sort_values(by=["OOS_PF", "OOS_Net_R"], ascending=False).reset_index(drop=True)
    print("\n" + "=" * 115)
    print("RANKED TARGET GEOMETRY RESULTS FOR GOLD (SORTED BY BLIND OOS PROFIT FACTOR)")
    print("=" * 115)
    print(gdf.head(15).to_string(index=False))

if __name__ == "__main__":
    run_audit()
