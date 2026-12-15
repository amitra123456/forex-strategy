"""
USD/CAD SM1 System: Dynamic ATR vs Fixed Pips Simulation
========================================================
Idea 1: Pro-Trend Sweep + H4 Swing Tide + M15 Candle Direction Turn
Entry Delay: 2 Candles (Bar i+2 Open) with Runaway and Invalidation Guards
Testing Dynamic ATR vs Fixed Pips (14p / 17.5p)
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIP_MULT = 10000.0
SPREAD_VAL = 1.2 / PIP_MULT

def simulate_sm1_dynamic_atr(
    opens, highs, lows, closes, atrs, signals,
    entry_delay=2, sl_atr_mult=2.0, tp_atr_mult=2.5, max_hold_bars=32,
    use_fixed_pips=False, fixed_sl_pips=14.0, fixed_tp_pips=17.5
):
    n = len(opens)
    trades = []
    i = 0

    while i < n - max_hold_bars - entry_delay - 2:
        sig = signals[i]
        if sig == 0:
            i += 1
            continue

        side = sig
        e_bar = i + entry_delay

        # Reference price and ATR at signal bar i close
        ref_price = closes[i]
        sig_atr = atrs[i]
        if sig_atr <= 0 or np.isnan(sig_atr):
            sig_atr = 0.00078

        if use_fixed_pips:
            sl_dist = fixed_sl_pips / PIP_MULT
            tp_dist = fixed_tp_pips / PIP_MULT
            sl_pips_val = fixed_sl_pips
            tp_pips_val = fixed_tp_pips
            rr_ratio = fixed_tp_pips / fixed_sl_pips
        else:
            sl_dist = sl_atr_mult * sig_atr
            tp_dist = tp_atr_mult * sig_atr
            sl_pips_val = sl_dist * PIP_MULT
            tp_pips_val = tp_dist * PIP_MULT
            rr_ratio = tp_atr_mult / sl_atr_mult

        # Invalidation / runaway guard during delay bars [i+1 ... e_bar-1]
        invalidated = False
        runaway = False

        for b in range(i + 1, e_bar):
            bar_h = highs[b]
            bar_l = lows[b]
            if side == 1:
                # Violated SL boundary before entry?
                if bar_l <= (ref_price - sl_dist):
                    invalidated = True
                    break
                # Reached TP boundary before entry?
                if bar_h >= (ref_price + tp_dist):
                    runaway = True
                    break
            else:
                if bar_h >= (ref_price + sl_dist):
                    invalidated = True
                    break
                if bar_l <= (ref_price - tp_dist):
                    runaway = True
                    break

        if invalidated or runaway:
            i += 1
            continue

        # Enter at e_bar open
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
        exit_bar = e_bar + max_hold_bars
        exit_reason = "MAX_HOLD"

        for b in range(e_bar, min(e_bar + max_hold_bars, n)):
            b_h = highs[b]
            b_l = lows[b]

            if side == 1:
                if b_l <= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif b_h >= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
            else:
                if (b_h + SPREAD_VAL) >= sl_p:
                    pnl_r = -1.0
                    exit_bar = b
                    exit_reason = "SL"
                    break
                elif (b_l + SPREAD_VAL) <= tp_p:
                    pnl_r = rr_ratio
                    exit_bar = b
                    exit_reason = "TP"
                    break
        else:
            # Expiry
            c_exit = closes[exit_bar - 1]
            if side == 1:
                diff = c_exit - entry_p
            else:
                diff = entry_p - (c_exit + SPREAD_VAL)
            pnl_r = diff / sl_dist

        trades.append({
            "net_r": pnl_r,
            "pips": pnl_r * sl_pips_val,
            "win": 1 if pnl_r > 0 else 0,
            "side": side,
            "exit_reason": exit_reason,
            "bars_held": exit_bar - e_bar + 1,
            "sl_pips": sl_pips_val,
            "tp_pips": tp_pips_val,
            "atr_pips": sig_atr * PIP_MULT
        })

        i = exit_bar + 1

    if not trades:
        return {"trades": 0, "wr": 0.0, "pf": 0.0, "net_r": 0.0, "net_pips": 0.0, "max_dd_r": 0.0, "avg_sl": 0.0, "avg_tp": 0.0, "df": pd.DataFrame()}

    tdf = pd.DataFrame(trades)
    cnt = len(tdf)
    w = tdf[tdf["net_r"] > 0]["net_r"].sum()
    l = abs(tdf[tdf["net_r"] < 0]["net_r"].sum())
    pf = round(w / l, 2) if l > 0 else 99.0
    wr = round(tdf["win"].mean() * 100, 1)
    net_r = round(tdf["net_r"].sum(), 2)
    net_pips = round(tdf["pips"].sum(), 1)
    cum = tdf["net_r"].cumsum()
    max_dd = round(abs((cum - cum.cummax()).min()), 2)
    avg_sl = round(tdf["sl_pips"].mean(), 1)
    avg_tp = round(tdf["tp_pips"].mean(), 1)

    return {
        "trades": cnt,
        "wr": wr,
        "pf": pf,
        "net_r": net_r,
        "net_pips": net_pips,
        "max_dd_r": max_dd,
        "avg_sl": avg_sl,
        "avg_tp": avg_tp,
        "df": tdf
    }

def main():
    df = pd.read_parquet('data/processed/usdcad_model_ready_features.parquet')
    df['time'] = pd.to_datetime(df['time'], utc=True)
    df.sort_values('time', inplace=True)
    df.reset_index(drop=True, inplace=True)

    opens = df['open'].values
    highs = df['high'].values
    lows = df['low'].values
    closes = df['close'].values
    atrs = df['atr_15'].values

    l_sw = (df['is_long_sweep'] == 1).values
    s_sw = (df['is_short_sweep'] == 1).values
    p_sm1 = df['p_sm1'].values
    p_m3 = df['p_m3'].values
    p_h4 = df['p_h4'].values
    session = (~df['is_asia']) & (~df['is_blackout']) & (~df['is_ny_deadzone_18utc'])

    cur_c = df['close'].values
    cur_o = df['open'].values
    m15_green = (cur_c > cur_o)
    m15_red = (cur_c < cur_o)

    # Idea 1 signals
    idea1_b = l_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 >= 0.50) & m15_green & session
    idea1_s = s_sw & (p_sm1 >= 0.38) & (p_m3 >= 0.45) & (p_h4 <= 0.50) & m15_red & session

    sig = np.zeros(len(df), dtype=int)
    sig[idea1_b] = 1
    sig[idea1_s] = -1

    test_mask = (df['split_set'] == 'TEST_30').values
    train_mask = (df['split_set'] == 'TRAIN_70').values

    datasets = [
        ("OOS (1.22 Years)", test_mask),
        ("Full 4.5Y History", np.ones(len(df), dtype=bool))
    ]

    configs = [
        ("Fixed 14.0p / 17.5p (Baseline)", True, 14.0, 17.5, 0.0, 0.0),
        ("Dynamic ATR 2.0x / 2.5x (1:1.25)", False, 0.0, 0.0, 2.0, 2.5),
        ("Dynamic ATR 2.0x / 2.8x (1:1.40)", False, 0.0, 0.0, 2.0, 2.8),
        ("Dynamic ATR 2.0x / 3.0x (1:1.50)", False, 0.0, 0.0, 2.0, 3.0),
        ("Dynamic ATR 2.2x / 2.75x (1:1.25)", False, 0.0, 0.0, 2.2, 2.75),
        ("Dynamic ATR 2.5x / 3.125x (1:1.25)", False, 0.0, 0.0, 2.5, 3.125),
        ("Dynamic ATR 1.8x / 2.25x (1:1.25)", False, 0.0, 0.0, 1.8, 2.25),
    ]

    records = []

    for ds_label, mask in datasets:
        sub_opens = opens[mask]
        sub_highs = highs[mask]
        sub_lows = lows[mask]
        sub_closes = closes[mask]
        sub_atrs = atrs[mask]
        sub_sigs = sig[mask]

        for cfg_name, is_fixed, f_sl, f_tp, d_sl, d_tp in configs:
            res = simulate_sm1_dynamic_atr(
                sub_opens, sub_highs, sub_lows, sub_closes, sub_atrs, sub_sigs,
                entry_delay=2, sl_atr_mult=d_sl, tp_atr_mult=d_tp,
                use_fixed_pips=is_fixed, fixed_sl_pips=f_sl, fixed_tp_pips=f_tp,
                max_hold_bars=32
            )
            records.append({
                "Dataset": ds_label,
                "Geometry Mode": cfg_name,
                "Trades": res["trades"],
                "Win Rate": f"{res['wr']}%",
                "PF": res["pf"],
                "Net R": f"{res['net_r']:+.2f}R",
                "Net Pips": f"{res['net_pips']:+.1f}p",
                "Max DD": f"-{res['max_dd_r']}R",
                "Avg SL": f"{res['avg_sl']}p",
                "Avg TP": f"{res['avg_tp']}p"
            })

    res_df = pd.DataFrame(records)
    print("\n" + "=" * 115)
    print("USD/CAD SM1 SWING ALPHA: DYNAMIC ATR VS FIXED PIPS (2-CANDLE DELAY)")
    print("=" * 115)
    print(res_df.to_string(index=False))

if __name__ == "__main__":
    main()
