"""
EUR/USD First-Principles Sniper & Target Geometry Architecture Audit
=====================================================================
Analyzes EUR/USD 12-Year Dataset (314,412 M15 bars):
1. State-by-State Unconditional Edge (All 8 MTF States: BULL_BULL_BULL down to BEAR_BEAR_BEAR)
2. Transition Setups Forensics (Continuation vs Pullback Turn vs Exhaustion)
3. Target Geometry Matrix (TP 1.0x - 3.0x, SL 1.0x - 2.0x, Horizons 8 - 32 bars)
4. Hourly Session Alpha Heatmap (Hour 0 to 23 UTC)
5. Long (BUY) vs Short (SELL) Structural Asymmetry
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_VAL = 0.6 / PIP_MULT

def run_audit():
    print("=" * 110)
    print("EUR/USD FIRST-PRINCIPLES SNIPER & TARGET GEOMETRY ARCHITECTURE AUDIT (2014-2026)")
    print("=" * 110)

    data_path = PROJECT_ROOT / "data" / "processed" / "eurusd_5tier_normalized_12y.parquet"
    df = pd.read_parquet(data_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    N = len(df)
    train_mask = (df["year"] <= 2021).values
    test_mask = (df["year"] >= 2022).values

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

    # 1. State-by-state 16-bar Forward Returns
    print("\n--- 1. UNCONDITIONAL FORWARD RETURN BY 3-TIER STATE ---")
    ret_16b = (pd.Series(c_arr).shift(-16).values - c_arr) / (atr_arr + 1e-9)
    df["fwd_ret_16b"] = ret_16b

    state_summary = []
    for st in sorted(df["state_3tier"].unique()):
        m_tr = (df["state_3tier"] == st) & train_mask
        m_te = (df["state_3tier"] == st) & test_mask
        state_summary.append({
            "State": st,
            "Bars_12Y": (df["state_3tier"] == st).sum(),
            "Pct_12Y": f"{(df['state_3tier'] == st).mean()*100:.1f}%",
            "Train_Mean_Ret": np.nanmean(ret_16b[m_tr]),
            "OOS_Mean_Ret": np.nanmean(ret_16b[m_te]),
            "OOS_Win_Pct": np.nanmean(ret_16b[m_te] > 0) * 100
        })
    print(pd.DataFrame(state_summary).to_string(index=False))

    # 2. Hourly Alpha Distribution (0 to 23 UTC)
    print("\n--- 2. HOURLY ALPHA & VOLATILITY DISTRIBUTION ---")
    hourly = []
    for hr in range(24):
        m_hr = (hours == hr) & test_mask
        hourly.append({
            "Hour_UTC": hr,
            "Mean_ATR_Pips": np.nanmean(atr_arr[m_hr] * PIP_MULT),
            "Mean_Ret_16b": np.nanmean(ret_16b[m_hr]),
            "Abs_Ret_16b": np.nanmean(np.abs(ret_16b[m_hr]))
        })
    print(pd.DataFrame(hourly).to_string(index=False))

    # 3. Target Geometry Sweep (TP vs SL vs Horizon)
    print("\n--- 3. TARGET GEOMETRY SWEEP ON PRO-TREND PULLBACK TURNS ---")
    # Transitions: BULL_BULL_BEAR -> BULL_BULL_BULL (BUY) & BEAR_BEAR_BULL -> BEAR_BEAR_BEAR (SELL)
    turn_signals = []
    for i in range(100, N - 33):
        hr = hours[i]; dow = dows[i]
        if dow == 6 or (dow == 4 and hr >= 19): continue
        c_st = st_arr[i]; p_st = pst_arr[i]
        sig = None
        if p_st == "BULL_BULL_BEAR" and c_st == "BULL_BULL_BULL": sig = "BUY"
        elif p_st == "BEAR_BEAR_BULL" and c_st == "BEAR_BEAR_BEAR": sig = "SELL"
        if sig is not None: turn_signals.append((i, sig))

    print(f"Total Pro-Trend Pullback Turns: {len(turn_signals)} ({sum(1 for idx, s in turn_signals if test_mask[idx])} in OOS)")

    def eval_geometry(tp_mult, sl_mult, max_hold, session_filter=None):
        trades = []
        last_exit = -1
        for i, sig in turn_signals:
            if i <= last_exit: continue
            hr = hours[i]
            if session_filter and not (session_filter[0] <= hr <= session_filter[1]): continue

            e_bar = i + 1
            cur_atr = atr_arr[i] if atr_arr[i] > 0.0003 else 0.0008
            sl_dist = sl_mult * cur_atr
            tp_dist = tp_mult * cur_atr
            entry_p = o_arr[e_bar] + SPREAD_VAL if sig == "BUY" else o_arr[e_bar]
            sl_p = entry_p - sl_dist if sig == "BUY" else entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p + tp_dist if sig == "BUY" else entry_p - tp_dist + SPREAD_VAL

            exit_idx = None
            unscaled_r = 0.0
            for k in range(e_bar, min(e_bar + max_hold, N)):
                cur_h = h_arr[k]; cur_l = l_arr[k]
                if dows[k] == 4 and hours[k] >= 19:
                    diff = (c_arr[k] - entry_p) if sig == "BUY" else (entry_p - (c_arr[k] + SPREAD_VAL))
                    unscaled_r = diff / sl_dist; exit_idx = k; break
                if sig == "BUY":
                    if cur_l <= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif cur_h >= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
                else:
                    if (cur_h + SPREAD_VAL) >= sl_p: unscaled_r = -1.0; exit_idx = k; break
                    elif (cur_l + SPREAD_VAL) <= tp_p: unscaled_r = tp_mult / sl_mult; exit_idx = k; break
            else:
                exit_idx = min(e_bar + max_hold - 1, N - 1)
                diff = (c_arr[exit_idx] - entry_p) if sig == "BUY" else (entry_p - (c_arr[exit_idx] + SPREAD_VAL))
                unscaled_r = diff / sl_dist

            trades.append({
                "net_r": unscaled_r,
                "is_oos": test_mask[e_bar]
            })
            last_exit = exit_idx

        tdf = pd.DataFrame(trades)
        oos = tdf[tdf["is_oos"]]
        if len(oos) == 0: return (0, 0, 0, 0)
        w = oos[oos["net_r"] > 0]["net_r"].sum()
        l = abs(oos[oos["net_r"] <= 0]["net_r"].sum())
        pf = w / l if l > 0 else 99.0
        wr = (oos["net_r"] > 0).mean() * 100
        net = oos["net_r"].sum()
        return (len(oos), net, pf, wr)

    geo_results = []
    for max_h in [8, 16, 24, 32]:
        for sl_m in [1.0, 1.2, 1.5, 2.0]:
            for tp_m in [1.0, 1.5, 2.0, 2.5, 3.0]:
                for sess_name, sess_range in [("All_Day", (0, 23)), ("London_NY (07-16)", (7, 16)), ("NY_Core (12-17)", (12, 17))]:
                    trd, net, pf, wr = eval_geometry(tp_m, sl_m, max_h, sess_range)
                    if trd >= 15:
                        geo_results.append({
                            "Session": sess_name, "Hold_Bars": max_h, "SL": sl_m, "TP": tp_m,
                            "RR_Ratio": round(tp_m / sl_m, 2), "OOS_Trades": trd, "OOS_Net_R": round(net, 1),
                            "OOS_PF": round(pf, 2), "OOS_WR": round(wr, 1)
                        })

    geo_df = pd.DataFrame(geo_results)
    geo_df.sort_values(by=["OOS_PF", "OOS_Net_R"], ascending=False, inplace=True)
    print("\nTop 15 Target Geometries on EUR/USD (Sorted by Blind OOS Profit Factor):")
    print(geo_df.head(15).to_string(index=False))

    # 4. Check All Transitions (Continuation vs Reversal vs Breakout)
    print("\n--- 4. TRANSITION SETUPS SWEEP (ALL 12 STATE COMBOS) ---")
    all_transitions = []
    # Test all pairs of (prev_state, cur_state)
    states = sorted(df["state_3tier"].unique())
    for p_s in states:
        for c_s in states:
            if p_s == c_s: continue
            # Count occurrences in NY/London window
            sig_buy_trades = []
            sig_sell_trades = []
            for i in range(100, N - 17):
                if not (12 <= hours[i] <= 17): continue
                if dows[i] == 6 or (dows[i] == 4 and hours[i] >= 19): continue
                if pst_arr[i] == p_s and st_arr[i] == c_s:
                    # check 16b return
                    sig_buy_trades.append(ret_16b[i])
                    sig_sell_trades.append(-ret_16b[i])

            if len(sig_buy_trades) >= 15:
                tr_b = np.array(sig_buy_trades)
                tr_s = np.array(sig_sell_trades)
                all_transitions.append({
                    "Transition": f"{p_s}->{c_s}",
                    "Count": len(tr_b),
                    "BUY_Mean_Ret": round(tr_b.mean(), 3),
                    "BUY_Win_Rate": round((tr_b > 0).mean() * 100, 1),
                    "SELL_Mean_Ret": round(tr_s.mean(), 3),
                    "SELL_Win_Rate": round((tr_s > 0).mean() * 100, 1)
                })

    trans_df = pd.DataFrame(all_transitions)
    trans_df["Max_Edge"] = np.maximum(trans_df["BUY_Mean_Ret"], trans_df["SELL_Mean_Ret"])
    trans_df.sort_values(by="Max_Edge", ascending=False, inplace=True)
    print(trans_df.head(15).to_string(index=False))

if __name__ == "__main__":
    run_audit()
