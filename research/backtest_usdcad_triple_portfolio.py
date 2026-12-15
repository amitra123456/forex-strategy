import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import research.test_delay_entry_ideas as tde

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_VAL = 1.2 / PIP_MULT

def run_portfolio_backtest():
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "usdcad_model_ready_features.parquet")
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    opens = df["open"].values
    highs = df["high"].values
    lows = df["low"].values
    closes = df["close"].values
    atrs = df["atr_15"].values
    n = len(df)

    test_mask = (df["split_set"] == "TEST_30").values
    train_mask = (df["split_set"] == "TRAIN_70").values

    # Session filters
    utc_hours = df["time"].dt.hour.values
    is_session_m1m3 = ((utc_hours >= 12) & (utc_hours < 18) & (utc_hours != 14))
    is_session_sm1 = ((utc_hours >= 6) & (utc_hours < 18) & (utc_hours != 18))

    # -------------------------------------------------------------
    # 1. M1/M3 Core Signals
    # -------------------------------------------------------------
    p_m1 = df["p_m1"].values
    p_m3 = df["p_m3"].values
    p_d1 = df["p_d1"].values
    p_h4 = df["p_h4"].values
    p_h1 = df["p_h1"].values
    oil_tw = df["oil_tailwind"].values

    d1_bull = (p_d1 >= 0.50)
    h4_bull = (p_h4 >= 0.50)
    h1_bull = (p_h1 >= 0.50)

    cur_c = df["close"].values
    cur_o = df["open"].values
    m15_green = (cur_c > cur_o)
    m15_red = (cur_c < cur_o)

    m1_buy = (
        (p_m1 >= 0.54) & (p_m3 >= 0.48) &
        d1_bull & h4_bull & (~h1_bull) &
        (oil_tw >= 0.0) & m15_green & is_session_m1m3
    )
    m1_sell = (
        (p_m1 <= 0.46) & (p_m3 >= 0.48) &
        (~d1_bull) & (~h4_bull) & h1_bull &
        (oil_tw >= 0.001) & m15_red & is_session_m1m3
    )

    sig_m1m3 = np.zeros(n, dtype=int)
    sig_m1m3[m1_buy] = 1
    sig_m1m3[m1_sell] = -1

    # Simulate M1/M3 Core (Dynamic ATR: SL 2.0x, TP 2.8x, Max Hold 16 bars)
    # Entry at bar i+1 open
    m1_trades = []
    i = 0
    while i < n - 18:
        sig = sig_m1m3[i]
        if sig == 0:
            i += 1
            continue
        e_bar = i + 1
        side = sig
        atr_val = atrs[i]
        sl_dist = 2.0 * atr_val
        tp_dist = 2.8 * atr_val
        rr_ratio = 2.8 / 2.0

        p_open = opens[e_bar]
        if side == 1:
            entry_p = p_open + SPREAD_VAL
            sl_p = entry_p - sl_dist
            tp_p = entry_p + tp_dist
        else:
            entry_p = p_open
            sl_p = entry_p + sl_dist + SPREAD_VAL
            tp_p = entry_p - tp_dist + SPREAD_VAL

        pnl_r = 0.0
        exit_bar = e_bar + 16
        exit_reason = "MAX_HOLD"

        for b in range(e_bar, min(e_bar + 16, n)):
            ch = highs[b]
            cl = lows[b]
            if side == 1:
                if cl <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif ch >= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (ch + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (cl + SPREAD_VAL) <= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            fc = closes[exit_bar - 1]
            diff = (fc - entry_p) if side == 1 else (entry_p - (fc + SPREAD_VAL))
            pnl_r = diff / sl_dist

        m1_trades.append({
            "engine": "M1_M3_CORE",
            "time": df["time"].iloc[e_bar],
            "split": df["split_set"].iloc[e_bar],
            "year": df["time"].iloc[e_bar].year,
            "net_r": pnl_r,
            "win": 1 if pnl_r > 0 else 0,
            "exit_reason": exit_reason
        })
        i = exit_bar + 1

    # -------------------------------------------------------------
    # 2. SM1 Swing Signals (Idea 1 with 2 Candles Delay)
    # -------------------------------------------------------------
    l_sw = (df["is_long_sweep"] == 1).values
    s_sw = (df["is_short_sweep"] == 1).values
    p_sm1 = df["p_sm1"].values

    sm1_buy = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & is_session_sm1
    sm1_sell = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & is_session_sm1

    sig_sm1 = np.zeros(n, dtype=int)
    sig_sm1[sm1_buy] = 1
    sig_sm1[sm1_sell] = -1

    res_sm1 = tde.simulate_delayed_entry(opens, highs, lows, closes, atrs, sig_sm1, entry_delay=2, sl_pips=14.0, tp_pips=17.5, max_hold_bars=32)
    sm1_tdf = res_sm1["df"].copy()
    sm1_tdf["engine"] = "SM1_SWING"

    # Merge trades into single chronological timeline
    m1_df = pd.DataFrame(m1_trades)

    print("\n" + "=" * 105)
    print("USD/CAD INDEPENDENT ENGINE AUDIT ACROSS ALL 101,463 BARS (4.08 FULL YEARS: 2022-2026)")
    print("=" * 105)

    def stats_summary(name, tdf):
        cnt = len(tdf)
        if cnt == 0:
            return
        w = tdf[tdf["net_r"] > 0]["net_r"].sum()
        l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
        pf = round(w / l, 2) if l > 0 else 99.0
        wr = round(tdf["win"].mean() * 100, 1)
        net_r = round(tdf["net_r"].sum(), 2)
        cum = tdf["net_r"].cumsum()
        max_dd = round(abs((cum - cum.cummax()).min()), 2)
        tp_cnt = (tdf["exit_reason"] == "TP").sum()
        sl_cnt = (tdf["exit_reason"] == "SL").sum()
        mh_cnt = (tdf["exit_reason"] == "MAX_HOLD").sum()
        print(f"{name:<30} | {cnt:>4} tr | WR: {wr:>5}% | PF: {pf:>4} | Net R: {net_r:>+7.2f}R | Max DD: -{max_dd:>4.2f}R | Exits: TP={tp_cnt}, SL={sl_cnt}, MH={mh_cnt}")

    stats_summary("System 2: M1/M3 Core Engine", m1_df)
    stats_summary("System 3: SM1 Swing Engine", sm1_tdf)

    # Combined Portfolio
    comb_trades = pd.concat([m1_df[["net_r", "win", "exit_reason"]], sm1_tdf[["net_r", "win", "exit_reason"]]], ignore_index=True)
    stats_summary("🏆 DUAL-ENGINE PORTFOLIO", comb_trades)
    print("=" * 105)

if __name__ == "__main__":
    run_portfolio_backtest()
